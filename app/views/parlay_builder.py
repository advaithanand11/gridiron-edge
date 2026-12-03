import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import data, ui
import parlays as P

t = data.stamp()
meta = data.meta(t)
preds = data.latest_predictions(t)
fmt = st.session_state.get("odds_fmt", "Percent")

SPORTSBOOKS = ["DraftKings", "FanDuel", "BetMGM", "Caesars", "theScore Bet", "Fanatics", "BetRivers"]
EXCHANGES = ["Kalshi", "Polymarket"]
CONSENSUS = "Vegas consensus"
MK_LABEL = P.MARKETS
MK_CODE = {v: k for k, v in MK_LABEL.items()}
NOTES = {
    CONSENSUS: "Market-average lines from nflverse (moneyline, main spread, main total). No single book posts exactly "
               "these prices, so treat this tab as a benchmark and shop the books for the same bets.",
    "Kalshi": "Prices are YES or NO asks plus Kalshi's taker fee. Kalshi has spread, total and team-total ladders. Its "
              "multi-game combos are priced by Kalshi, so check the combo price against the odds shown here.",
    "Polymarket": "Polymarket only lists moneylines for NFL games and doesn't offer parlays. The bets below are singles.",
}
SGP_NOTE = ("Same-game parlays: the chance comes from the joint score simulation, so correlation is included (a "
            "favorite covering and its team total going over tend to happen together). Books price these themselves "
            "and usually pay less than the legs multiply to, so only take one if your book's price is at least the "
            "\"take it at\" odds.")

if preds.empty or not meta:
    st.title("No forecasts yet")
    st.write("Run `python run_all.py` to download the data and make this week's forecasts.")
    st.stop()

season, week = int(meta["season"]), int(meta["week"])
wk = preds[(preds.season == season) & (preds.week == week) & (preds.source == "live")].copy()
done = data.graded(t)
wk = wk[~wk.game_id.isin(done[(done.season == season) & (done.week == week)].game_id)]

st.title(f"Week {week} bet builder")
st.html('<p class="ge-sub">Moneylines, spreads, game totals and team totals, including alternate lines, on every '
        'platform. The model prices every bet from 20,000 simulated final scores per game, then builds the singles, '
        'parlays and same-game parlays with the best long-run growth and tells you how much to stake.</p>')

# ---------- settings: bankroll up front, everything else tucked away
bankroll = st.number_input("Bankroll ($)", min_value=10.0, max_value=1_000_000.0, value=100.0, step=10.0,
                           help="The money you've set aside for betting. Stakes are sized from it.")
with st.expander("More settings"):
    c2, c3, c4 = st.columns(3)
    kf_lab = c2.selectbox("Bet size", ["1/8 Kelly", "1/4 Kelly", "1/2 Kelly", "Full Kelly"], index=1,
                          help="Kelly is the stake that grows a bankroll fastest if the probabilities are exactly right. "
                               "They aren't, so a fraction of it is safer.")
    exposure = c3.slider("Most to risk this week", 2, 25, 10, format="%d%%",
                         help="Total stake across every bet, as a share of bankroll. Stakes are scaled down to fit.") / 100
    n_bets = c4.slider("Bets per platform", 1, 12, 6)
    c5, c6, c7 = st.columns([1.6, 1.2, 1.2])
    mk_sel = c5.multiselect("Markets", list(MK_LABEL.values()), default=list(MK_LABEL.values()))
    kinds = c6.multiselect("Bet types", ["Singles", "Parlays"], default=["Singles", "Parlays"],
                           help="Parlays here are standard parlays: one leg per game. Same-game parlays are listed separately.")
    sizes = tuple(sorted(c7.multiselect("Legs per parlay", [2, 3, 4, 5], default=[2, 3]))) or (2,)
    c8, c10, c9 = st.columns([2, 1, 1])
    prob_lab = c8.radio("Win probabilities from", ["Model simulation", "No-vig market consensus"], horizontal=True,
                        help="Model = 20,000 simulated scores per game (centered on the final forecast). No-vig consensus = "
                             "every platform's price with the margin removed, which finds books out of line with the rest.")
    min_p = c10.slider("Skip bets less likely than", 0, 40, 10, format="%d%%",
                       help="Long shots carry the noisiest probabilities. Applies to singles and to each parlay leg.") / 100
    hide_started = c9.toggle("Hide games already started", value=True)
kelly_frac = {"1/8 Kelly": 0.125, "1/4 Kelly": 0.25, "1/2 Kelly": 0.5, "Full Kelly": 1.0}[kf_lab]
markets = tuple(MK_CODE[m] for m in mk_sel) or ("ml",)
prob = "market" if prob_lab.startswith("No-vig") else "model"

if hide_started:
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    started = pd.to_datetime(wk.kickoff) <= now
    if started.any():
        st.caption(f"{int(started.sum())} of {len(wk)} games have kicked off and are left out. Turn off "
                   "\"Hide games already started\" to see the full week.")
    wk = wk[~started]
if wk.empty:
    st.html('<div class="ge-status"><b>No games left to bet this week.</b> The next forecast appears after the weekly update.</div>')
    st.stop()

games = wk[["game_id", "home", "away", "kickoff"]].reset_index(drop=True)
gid_key = tuple(sorted(games.game_id))


# ---------- simulated scores: saved by the weekly run, or re-simulated from the saved forecast
@st.cache_data
def simulations(stamp, gids):
    path = os.path.join(data.DATA, "sims_current.npz")
    out = {}
    if os.path.exists(path):
        z = np.load(path)
        out = {g: z[g] for g in gids if g in z.files}
    missing = [g for g in gids if g not in out]
    if missing:
        from model import OutcomePool, simulate
        f = data.features(stamp)
        pool = OutcomePool(f[f.played == 1])
        p = data.latest_predictions(stamp).set_index("game_id")
        for g in missing:
            r = p.loc[g]
            line = float(r.spread_line) if pd.notna(r.spread_line) else None
            tl = float(r.total_line) if pd.notna(r.total_line) else None
            tc = float(r.final_total) if "final_total" in p and pd.notna(r.get("final_total")) else tl
            out[g] = simulate(float(r.final_margin), np.array([float(r.final_margin)]), 0.0, line, tl, pool, n=20000,
                              total_center=tc, return_samples=True)["samples"]
    return out


@st.cache_data
def platform_odds(mtime):
    p = os.path.join(data.DATA, "platform_odds.csv")
    return pd.read_csv(p) if mtime else pd.DataFrame()


def consensus_quotes(stamp, gids):
    f = data.features(stamp)
    f = f[f.game_id.isin(gids)]
    rows = []
    dec = lambda o, d=None: P.american_to_dec(o) if pd.notna(o) else (P.american_to_dec(d) if d is not None else np.nan)
    for r in f.itertuples():
        rows += [(r.game_id, "ml", r.home_team, r.home_team, np.nan, dec(r.home_moneyline)),
                 (r.game_id, "ml", r.away_team, r.away_team, np.nan, dec(r.away_moneyline))]
        if pd.notna(r.spread_line):
            rows += [(r.game_id, "spread", r.home_team, r.home_team, -r.spread_line, dec(r.home_spread_odds, -110)),
                     (r.game_id, "spread", r.away_team, r.away_team, r.spread_line, dec(r.away_spread_odds, -110))]
        if pd.notna(r.total_line):
            rows += [(r.game_id, "total", "", "Over", r.total_line, dec(r.over_odds, -110)),
                     (r.game_id, "total", "", "Under", r.total_line, dec(r.under_odds, -110))]
    q = pd.DataFrame(rows, columns=["game_id", "market", "team", "side", "line", "dec"])
    q["venue"] = CONSENSUS
    return q


po_path = os.path.join(data.DATA, "platform_odds.csv")
po = platform_odds(os.path.getmtime(po_path) if os.path.exists(po_path) else 0)
q = [consensus_quotes(t, list(games.game_id))]
checked = None
if len(po):
    checked = po.checked.iloc[0]
    key = {(a, h): g for g, a, h in zip(games.game_id, games.away, games.home)}
    po = po.assign(game_id=[key.get((a, h)) for a, h in zip(po.away, po.home)]).dropna(subset=["game_id"])
    q.append(po[["game_id", "venue", "market", "team", "side", "line", "dec"]])
quotes = pd.concat(q, ignore_index=True).dropna(subset=["dec"])
quotes["team"] = quotes.team.fillna("")
quotes = quotes[quotes.market.isin(markets)]

sims = simulations(t, gid_key)
gd = P.dists(games, sims)
fair = P.no_vig(quotes, games) if prob == "market" else None

found = set(quotes.venue)
extra = sorted(v for v in found - set(SPORTSBOOKS) - set(EXCHANGES) - {CONSENSUS})
venues = [CONSENSUS] + SPORTSBOOKS + extra + EXCHANGES

bl_path = os.path.join(data.DATA, "backtest_legs.parquet")
st.html('<div class="ge-status"><b>Read this first.</b> The final forecast is built to match Vegas: the model\'s '
        'disagreements with the spread and the total didn\'t predict results in testing, so its center sits on the '
        'market line. Bets show up here when one book\'s price, or an alternate line, pays more than the simulated '
        'chance says it should. That kind of edge is real but small and can\'t be fully tested, because past '
        'book-by-book prices weren\'t saved. Replayed at closing lines, this rule lost money (see the bottom of the page). '
        'Stakes are kept small on purpose, and "no bet" is often the right answer.</div>')
if checked:
    st.caption(f"Platform prices last checked {checked}. Prices move: confirm the odds on the slip before you bet.")


def money(x):
    return f"{'+' if x > 0 else '−' if x < 0 else ''}${abs(x):,.2f}"


@st.cache_data(show_spinner=False)
def venue_bets(stamp, venue, gids, markets, prob, sizes, kinds, kelly_frac, bankroll, n_bets, exposure, min_p, _quotes, _gd,
               _fair, qkey):
    lg = P.legs(games, _quotes, venue, _gd, prob, markets, _fair)
    cands = []
    if "Singles" in kinds:
        cands.append(P.singles(lg, kelly_frac, min_p))
    if "Parlays" in kinds and venue != "Polymarket":
        cands.append(P.parlays(lg, sizes, kelly_frac, min_p=min_p))
    cands = pd.concat([c for c in cands if len(c)], ignore_index=True) if any(len(c) for c in cands) else pd.DataFrame()
    pl = P.plan(cands, bankroll, n_bets, exposure)
    sg = P.same_game(lg, _gd, min_p=max(min_p, 0.15)) if venue not in ("Polymarket", CONSENSUS) and len(lg) else pd.DataFrame()
    return lg, cands, pl, sg


def bet_card(r, lg):
    li = lg.set_index("leg_id")
    items = "".join(
        f'<li><b>{li.label[l]}</b> <span class="ge-meta">{li.game[l]} · {P.fmt_american(li.dec[l])} · '
        f'{ui.fmt_prob(li.p[l], fmt)} chance</span></li>' for l in r.leg_ids)
    title = "Single bet" if r.legs == 1 else f"{r.legs}-leg parlay"
    return (f'<div style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap">'
            f'<div><div class="ge-pick">{title} · {P.fmt_american(r.D)}</div>'
            f'<ul style="margin:0.3rem 0 0;padding-left:1.1rem">{items}</ul></div>'
            f'<div class="ge-stat" style="text-align:right"><div class="l">Bet</div><div class="v">${r.stake:,.2f}</div>'
            f'<div class="n">returns ${r.payout:,.2f} if it wins</div></div></div>'
            f'<div style="margin-top:0.4rem">'
            f'<span class="ge-chip">Wins {ui.fmt_prob(r.P, fmt)}</span>'
            + (f'<span class="ge-chip off">Push {r.push:.0%}</span>' if r.push >= 0.005 else "")
            + f'<span class="ge-chip">Expected return {r.ev:+.1%}</span>'
            f'<span class="ge-chip">Expected profit {money(r.exp_profit)}</span></div>')


def leg_table(lg):
    t_ = pd.DataFrame({"Bet": lg.label, "Market": lg.market.map(MK_LABEL), "Game": lg.game, "Odds": lg.dec.map(P.fmt_american),
                       "Chance": lg.p * 100, "Push": lg.p_push * 100, "Value per $1": lg.value})
    st.dataframe(t_, hide_index=True, width="stretch", height=38 + 35 * min(len(t_), 15), column_config={
        "Chance": st.column_config.NumberColumn(format="%.1f%%"), "Push": st.column_config.NumberColumn(format="%.1f%%"),
        "Value per $1": st.column_config.NumberColumn(format="$%.3f", help="Chance x payout + push chance. Above $1.000 = +EV.")})


qkey = (len(quotes), float(quotes.dec.sum()))
results = {}
tabs = st.tabs(venues)
for tab, v in zip(tabs, venues):
    with tab:
        if v in NOTES:
            st.caption(NOTES[v])
        if v not in found:
            st.write(f"No {v} prices for these games and markets in the last update. Sportsbook prices come from "
                     "the-odds-api.com, which doesn't cover every book every week; Kalshi and Polymarket are read directly.")
            continue
        lg, cands, pl, sg = venue_bets(t, v, gid_key, markets, prob, sizes, tuple(kinds), kelly_frac, bankroll, n_bets,
                                       exposure, min_p, quotes, gd, fair, qkey)
        results[v] = lg
        c = st.columns(4)
        ui.stat(c[0], "+EV bets offered", int(((lg.ev > 0) & (lg.p >= min_p)).sum()), f"of {len(lg)} priced")
        ui.stat(c[1], "Bets in the plan", len(pl))
        ui.stat(c[2], "Total to bet", f"${pl.stake.sum():,.2f}" if len(pl) else "$0",
                f"{pl.stake.sum() / bankroll:.1%} of bankroll" if len(pl) else "")
        ui.stat(c[3], "Expected profit", money(pl.exp_profit.sum()) if len(pl) else "$0", "long-run average, not a promise")
        if len(pl):
            for r in pl.itertuples():
                with st.container(border=True):
                    st.html(bet_card(r, lg))
        else:
            st.html(f'<div class="ge-status"><b>No bet at {v} right now.</b> '
                    + ("Nothing here pays more than its chance says it should." if ((lg.ev > 0) & (lg.p >= min_p)).sum() == 0 else
                       "The +EV bets here would need a stake under 10 cents at this bankroll and bet size.") + '</div>')
        both = lg[(lg.market == "ml") & (lg.ev > 0)].groupby("game_id").size()
        if (both >= 2).any():
            st.caption("Both sides of a moneyline look +EV here: the two prices add up to less than $1, which usually means a "
                       "thin or stale order book. Check how much size is available before betting.")
        if len(sg):
            with st.expander(f"Same-game parlay ideas at {v} ({len(sg)})"):
                st.caption(SGP_NOTE)
                top = pd.concat([sg[sg.near_naive & (sg.ev_naive > 0)].groupby("game_id").head(5),
                                 sg[~sg.near_naive].groupby("game_id").head(3)])
                st.dataframe(pd.DataFrame({"Game": top.game, "Legs": top.labels.map(" + ".join), "Chance": top.P * 100,
                                           "Take it at": top.fair_D.map(P.fmt_american), "Legs multiply to": top.naive_D.map(P.fmt_american),
                                           "If paid as multiplied": np.where(top.near_naive, top.ev_naive * 100, np.nan),
                                           "Correlation boost": top.lift,
                                           "Book's price": np.where(top.near_naive, "close to multiplied", "well below multiplied")}),
                             hide_index=True, width="stretch", column_config={
                                 "Chance": st.column_config.NumberColumn(format="%.1f%%"),
                                 "Take it at": st.column_config.TextColumn(help="Break-even price. Better odds than this = +EV."),
                                 "If paid as multiplied": st.column_config.NumberColumn(format="%+.1f%%",
                                                                                        help="Expected return if the book pays the multiplied odds. Shown only for weakly correlated legs."),
                                 "Correlation boost": st.column_config.NumberColumn(format="×%.2f",
                                                                                    help="Joint chance ÷ legs' chances multiplied. Above 1 = legs help each other.")})
        with st.expander(f"Every bet at {v} ({len(lg)})"):
            leg_table(lg)
        if len(cands) > len(pl):
            with st.expander(f"All {int((cands.kelly_f > 0).sum())} +EV bets and parlays, ranked"):
                x = cands[cands.kelly_f > 0].head(300)
                st.dataframe(pd.DataFrame({"Bet": x.labels.map(" + ".join), "Type": x.kind, "Odds": x.D.map(P.fmt_american),
                                           "Wins": x.P * 100, "Expected return": x.ev * 100, "Kelly stake": x.kelly_f * bankroll}),
                             hide_index=True, width="stretch", column_config={
                                 "Wins": st.column_config.NumberColumn(format="%.1f%%"),
                                 "Expected return": st.column_config.NumberColumn(format="%+.1f%%"),
                                 "Kelly stake": st.column_config.NumberColumn(format="$%.2f", help="Before the weekly cap")})

# ---------- build your own
st.subheader("Build your own slip")
st.caption("Pick a platform and any bets. Legs from different games multiply like a normal parlay. Two or more legs from "
           "the same game become a same-game parlay, priced from the joint simulation.")
have = [v for v in venues if v in results and len(results[v])]
if have:
    b1, b2 = st.columns([1, 2])
    bv = b1.selectbox("Platform", have, key="byo_venue")
    lg = results[bv]
    gsel = b2.multiselect("Games", sorted(lg.game.unique()), default=sorted(lg.game.unique())[:1], key="byo_games")
    pool_ = lg[lg.game.isin(gsel)].sort_values(["game", "market", "label"])
    opts = {f"{r.label} · {P.fmt_american(r.dec)} · {r.game}": r.leg_id for r in pool_.itertuples()}
    picked = st.multiselect("Bets on the slip", list(opts), key="byo_legs", placeholder="Search, e.g. 'TB -3.5' or 'Over 44'")
    if picked:
        rows = lg.set_index("leg_id").loc[[opts[p] for p in picked]].reset_index().to_dict("records")
        res = P.custom(rows, gd)
        stake_f = kelly_frac * P.kelly(res["P"], res["fair_D"] if res["same_game"] else res["D"]) if res["P"] > 0 else 0
        c = st.columns(4)
        ui.stat(c[0], "Chance it wins", ui.fmt_prob(res["P"], fmt), f"fair odds {P.fmt_american(res['fair_D'])}" if res["fair_D"] else "")
        if res["same_game"]:
            ui.stat(c[1], "Legs multiply to", P.fmt_american(res["D"]), "your book will quote its own SGP price")
            ui.stat(c[2], "Take it at", P.fmt_american(res["fair_D"]), "or better")
            ui.stat(c[3], "If paid as multiplied", f"{res['ev']:+.1%}", "expected return")
        else:
            ui.stat(c[1], "Parlay odds", P.fmt_american(res["D"]), f"returns ${res['D'] * 10:,.2f} on $10")
            ui.stat(c[2], "Expected return", f"{res['ev']:+.1%}")
            kel = kelly_frac * P.kelly(res["P"], res["D"])
            ui.stat(c[3], "Suggested stake", f"${kel * bankroll:,.2f}" if kel > 0 else "Don't bet",
                    kf_lab if kel > 0 else "the price is too low for the chance")
else:
    st.write("No priced bets for the games left this week.")

# ---------- has this rule made money?
st.subheader("How this rule did in past weeks")
st.caption("The same plan, settings and markets replayed on 2020–2026 at closing moneylines, spreads and totals, with "
           "forecasts made before each week. Team totals and alternate lines can't be replayed because their past prices "
           "aren't available. The bankroll resets each week.")


@st.cache_data
def replay(mtime, markets, sizes, kinds, kelly_frac, n_bets, exposure, bankroll, min_p):
    bl = pd.read_parquet(bl_path)
    return P.backtest(bl, markets, sizes, kelly_frac, n_bets, exposure, bankroll,
                      include_singles="Singles" in kinds, include_parlays="Parlays" in kinds, min_p=min_p)


bt_markets = tuple(m for m in markets if m != "team_total")
if not os.path.exists(bl_path):
    st.write("Run `python pipeline/parlays.py` to build the replay.")
elif not bt_markets:
    st.write("Team totals can't be replayed. Add moneyline, spread or game total above to see a replay.")
else:
    hist = replay(os.path.getmtime(bl_path), bt_markets, sizes, tuple(kinds), kelly_frac, n_bets, exposure, bankroll, min_p)
    if len(hist):
        c = st.columns(4)
        ui.stat(c[0], "Weeks with a bet", f"{int((hist.bets > 0).sum())} of {len(hist)}")
        ui.stat(c[1], "Total staked", f"${hist.staked.sum():,.0f}")
        ui.stat(c[2], "Profit", money(hist.profit.sum()), f"model expected {money(hist.exp_profit.sum())}")
        ui.stat(c[3], "Return on money staked", f"{hist.profit.sum() / hist.staked.sum():+.1%}" if hist.staked.sum() else "—",
                "markets: " + ", ".join(MK_LABEL[m] for m in bt_markets))
        h = hist.copy()
        h["n"] = range(len(h))
        h["label"] = h.season.astype(str) + " wk " + h.week.astype(str)
        h["Actual"] = h.profit.cumsum()
        h["Model expected"] = h.exp_profit.cumsum()
        d = h.melt(["n", "label"], ["Actual", "Model expected"], var_name="Series", value_name="Profit")
        ch = alt.Chart(d).mark_line().encode(
            x=alt.X("n:Q", title="Week (2020 to now)", axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("Profit:Q", title="Cumulative profit ($)"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Model expected"], range=[ui.TURF, ui.GOAL]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["label", "Series", alt.Tooltip("Profit:Q", format="$+.2f")])
        zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=ui.MUTED).encode(y="z:Q")
        st.altair_chart((zero + ch).properties(height=260), width="stretch")
        if hist.profit.sum() < 0 < hist.exp_profit.sum():
            st.caption("The gap between the two lines is the point: against closing prices the bets the model calls +EV are "
                       "mostly noise. Any real edge this week has to come from a price that's better than the close.")

st.caption("Betting can lose money. Only bet what you can afford to lose, and only where it's legal.")

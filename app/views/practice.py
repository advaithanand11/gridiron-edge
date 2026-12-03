import random
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import data, ui
import play_money as PM

t = data.stamp()
meta = data.meta(t)
f = data.features(t)
preds = data.latest_predictions(t)
graded = data.graded(t)

if "player" not in st.session_state:
    st.session_state.player = f"Guest-{random.randint(1000, 9999)}"
if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"), icon=":material/check_circle:")


def money(x, sign=True):
    s = "+" if x > 0 and sign else "−" if x < 0 else ""
    return f"{s}${abs(x):,.2f}"


def opt_text(o):
    return f"{o['label']}   ({ui.american(o['odds'])})"


ui.header("Play money only · nothing here is real", "Practice bets",
          f"Start with ${PM.START:,.0f} of play money and see what your profit or loss would be, without risking anything. "
          "Odds are the Vegas consensus lines.")

PM.settle_open(f)

# ---------- wallet
with st.container(key="tour-wallet"):
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    name = c1.text_input("Player name", value=st.session_state.player, max_chars=24,
                         help="Your wallet is saved under this name. Type the same name next time to pick up where you left off.")
    if name.strip() and name.strip() != st.session_state.player:
        st.session_state.player = name.strip()
        st.rerun()
    player = st.session_state.player
    hist = PM.history(player)
    w = PM.wallet(hist)
    rec = f"{w['won']}–{w['lost']}" + (f"–{w['push']}" if w["push"] else "")
    c2.html(ui.tiles([
        ("Balance", f"${w['balance']:,.0f}", f"started with ${PM.START:,.0f}",
         "good" if w["balance"] > PM.START else "bad" if w["balance"] < PM.START else ""),
        ("Profit so far", money(w["profit"]), "settled bets only", "good" if w["profit"] > 0 else "bad" if w["profit"] < 0 else ""),
        ("Open bets", f"{w['open']}", f"${w['at_risk']:,.0f} waiting on games", ""),
        ("Record", rec if w["won"] + w["lost"] + w["push"] else "—",
         f"return {w['roi']:+.1%} on money bet" if not np.isnan(w["roi"]) else "no settled bets yet", ""),
    ]))
balance = w["balance"]

with st.container(key="tour-tabs"):
    tab_live, tab_past, tab_follow, tab_mine = st.tabs(["Bet this week", "Try a past week", "Follow the model", "My bets"])


def model_hint(gid, home, away, src):
    """Chips with the model's pick, win chance and predicted spread for one game, if a forecast exists."""
    r = src[src.game_id == gid]
    if r.empty:
        return '<span class="ge-chip off">No model forecast for this game</span>'
    r = r.iloc[-1]
    return (f'<span class="ge-chip">Model pick: {r["pick"]} {r["pick_prob"]:.0%}</span>'
            f'<span class="ge-chip warn">Model spread: {ui.line_text(r["model_margin"], home, away)}</span>')


def game_head(r, extra=""):
    home, away = r["home_team"], r["away_team"]
    return (f'<div class="ge-match" style="font-size:1.45rem">{ui.swatch(away)}{away}<span class="at">at</span>{ui.swatch(home)}{home}</div>'
            f'<div class="ge-names">{ui.TEAM_NAMES[away]} at {ui.TEAM_NAMES[home]} · {pd.Timestamp(r["kickoff"]):%a %b %-d, %-I:%M %p} ET · '
            f'Vegas {ui.line_text(r["spread_line"], home, away) if pd.notna(r["spread_line"]) else "n/a"}</div>'
            f'<div style="margin-top:6px">{extra}</div>')


# ============================================================ 1. bet this week
with tab_live:
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    cur = int(meta.get("season", f.season.max()))
    open_games = f[(f.season == cur) & (f.played == 0) & (pd.to_datetime(f.kickoff) > now) & f.spread_line.notna()]
    if len(open_games):
        bet_week = int(meta["week"]) if (open_games.week == int(meta.get("week", 0))).any() else int(open_games.week.min())
        games = open_games[open_games.week == bet_week].sort_values("kickoff")
    else:
        games = open_games
    if games.empty:
        st.html('<div class="ge-status"><b>No upcoming games are open for betting right now.</b> New games appear after the '
                'weekly update. Try <b>Try a past week</b> to play a week that already happened and see results instantly.</div>')
    else:
        st.caption(f"Week {bet_week}: {len(games)} games open. Bets settle automatically when the final score comes in "
                   "(after the next update). Games disappear from this list at kickoff.")
        for i, (_, r) in enumerate(games.iterrows()):
            r = r.to_dict()
            opts = PM.options(r)
            if not opts:
                continue
            with st.container(key=f"tour-bet-{i}"):
                st.html(game_head(r, model_hint(r["game_id"], r["home_team"], r["away_team"], preds)))
                a, b, c, d = st.columns([2.2, 1, 1.3, 1], vertical_alignment="bottom")
                labels = [opt_text(o) for o in opts]
                pick = a.selectbox("Your bet", labels, key=f"live-sel-{r['game_id']}",
                                   help="Moneyline = who wins. Spread = win by more than the points (or lose by less). "
                                        "Over/Under = total points scored by both teams.")
                o = opts[labels.index(pick)]
                stake = b.number_input("Stake ($)", min_value=1.0, max_value=max(1.0, float(balance)),
                                       value=float(min(25.0, max(1.0, balance))), step=5.0, key=f"live-stake-{r['game_id']}",
                                       disabled=balance < 1)
                c.html(f'<div class="ge-mini"><div class="k">Pays if it wins</div><div class="v accent">${PM.payout(stake, o["odds"]):,.2f}</div>'
                       f'<div class="s">profit {money(PM.payout(stake, o["odds"]) - stake)}</div></div>')
                if d.button("Place bet", key=f"live-btn-{r['game_id']}", type="primary", width="stretch",
                            disabled=balance < 1, icon=":material/add_circle:"):
                    if stake > balance + 1e-9:
                        st.error("That's more than your balance.")
                    else:
                        PM.place(player, [dict(mode="live", season=r["season"], week=r["week"], game_id=r["game_id"],
                                               game=f"{r['away_team']} at {r['home_team']}", kickoff=r["kickoff"], **o,
                                               stake=stake)])
                        st.session_state.flash = f"Bet placed: {o['label']} for ${stake:,.0f}"
                        st.rerun()
    mine_open = hist[hist.status == "open"] if len(hist) else hist
    if len(mine_open):
        st.subheader("Your open bets")
        st.dataframe(pd.DataFrame({"Game": mine_open.game, "Bet": mine_open.label, "Odds": mine_open.odds.map(ui.american),
                                   "Stake": mine_open.stake, "Pays": [PM.payout(s, o) for s, o in zip(mine_open.stake, mine_open.odds)]}),
                     hide_index=True, width="stretch", column_config={
                         "Stake": st.column_config.NumberColumn(format="$%.2f"), "Pays": st.column_config.NumberColumn(format="$%.2f")})

# ============================================================ 2. try a past week
with tab_past:
    if graded.empty:
        st.write("No finished weeks yet.")
    else:
        st.caption("Pick a week that already happened. You see only what was known before kickoff: the Vegas odds and the "
                   "model's saved forecast. Place your bets, then reveal the real results.")
        seasons = sorted(graded.season.unique(), reverse=True)
        s1, s2, s3 = st.columns([1, 1, 2], vertical_alignment="bottom")
        ps = s1.selectbox("Season", seasons, key="past-season")
        weeks = sorted(graded[graded.season == ps].week.unique(), reverse=True)
        pw = s2.selectbox("Week", weeks, key="past-week")
        pgames = f[(f.season == ps) & (f.week == pw) & (f.played == 1)].sort_values("kickoff")
        gw = graded[(graded.season == ps) & (graded.week == pw)]
        default_stake = s3.slider("Default stake per bet", 5, 100, 20, step=5, format="$%d", key="past-default")

        reveal = st.session_state.get("reveal")
        if reveal and (reveal["season"], reveal["week"]) != (ps, pw):
            reveal = None
            st.session_state.pop("reveal", None)

        def fill_model_picks():
            for _, rr in pgames.iterrows():
                g_ = gw[gw.game_id == rr.game_id]
                if g_.empty:
                    continue
                opts_ = PM.options(rr.to_dict())
                lab = [opt_text(o_) for o_ in opts_ if o_["market"] == "ml" and o_["selection"] == g_.iloc[0]["pick"]]
                if lab:
                    st.session_state[f"past-sel-{rr.game_id}"] = lab[0]
                    st.session_state[f"past-stake-{rr.game_id}"] = float(st.session_state.get("past-default", 20))

        def clear_slip():
            for gid_ in pgames.game_id:
                st.session_state[f"past-sel-{gid_}"] = "No bet"
            st.session_state.pop("reveal", None)

        if reveal is None:
            b1, b2, _ = st.columns([1.4, 1, 2])
            b1.button("Fill with the model's picks", on_click=fill_model_picks, icon=":material/smart_toy:", width="stretch",
                      help="Puts the default stake on every team the model picked to win (moneyline).")
            b2.button("Clear slip", on_click=clear_slip, icon=":material/delete_sweep:", width="stretch")
            chosen = []
            for i, (_, r) in enumerate(pgames.iterrows()):
                r = r.to_dict()
                opts = PM.options(r)
                if not opts:
                    continue
                with st.container(key=f"card-past-{i}"):
                    st.html(game_head(r, model_hint(r["game_id"], r["home_team"], r["away_team"], gw)))
                    a, b, c = st.columns([2.2, 1, 1.3], vertical_alignment="bottom")
                    labels = ["No bet"] + [opt_text(o) for o in opts]
                    sel = a.selectbox("Your bet", labels, key=f"past-sel-{r['game_id']}")
                    st.session_state.setdefault(f"past-stake-{r['game_id']}", float(default_stake))
                    stake = b.number_input("Stake ($)", min_value=1.0, max_value=10000.0, step=5.0, key=f"past-stake-{r['game_id']}")
                    if sel != "No bet":
                        o = opts[labels.index(sel) - 1]
                        c.html(f'<div class="ge-mini"><div class="k">Pays if it wins</div><div class="v accent">'
                               f'${PM.payout(stake, o["odds"]):,.2f}</div><div class="s">profit {money(PM.payout(stake, o["odds"]) - stake)}</div></div>')
                        chosen.append((r, o, stake))
            total = sum(s for _, _, s in chosen)
            st.html(f'<div class="ge-status"><b>Your slip:</b> {len(chosen)} bet{"s" if len(chosen) != 1 else ""}, '
                    f'${total:,.2f} total. Balance available: ${balance:,.2f}.</div>')
            if st.button("Reveal the results", type="primary", icon=":material/visibility:", disabled=not chosen, key="past-reveal"):
                if total > balance + 1e-9:
                    st.error(f"Your slip (${total:,.2f}) is more than your balance (${balance:,.2f}). Lower some stakes.")
                else:
                    rows = []
                    for r, o, stake in chosen:
                        status = PM.outcome(o["market"], o["selection"], o["line"], r["home_team"], r["home_score"], r["away_score"])
                        rows.append(dict(mode="replay", season=r["season"], week=r["week"], game_id=r["game_id"],
                                         game=f"{r['away_team']} at {r['home_team']}", kickoff=r["kickoff"], **o, stake=stake,
                                         status=status, profit=PM.profit(status, stake, o["odds"]),
                                         final=f"{r['away_team']} {int(r['away_score'])} – {r['home_team']} {int(r['home_score'])}"))
                    PM.place(player, rows)
                    st.session_state.reveal = {"season": ps, "week": pw, "rows": rows, "fresh": True}
                    st.rerun()
        else:
            rows = reveal["rows"]
            tot = sum(r["profit"] for r in rows)
            staked = sum(r["stake"] for r in rows)
            won = sum(r["status"] == "won" for r in rows); lost = sum(r["status"] == "lost" for r in rows)
            top = st.container(key="reveal-top")
            top.html(ui.tiles([
                (f"Week {pw} result", money(tot), f"on ${staked:,.0f} bet", "good" if tot > 0 else "bad" if tot < 0 else ""),
                ("Bets won", f"{won} of {len(rows)}", f"{lost} lost", ""),
                ("Return", f"{tot / staked:+.1%}" if staked else "—", "profit ÷ money bet", ""),
                ("New balance", f"${balance:,.0f}", "includes this week", ""),
            ]))
            html = ""
            for k, r in enumerate(rows):
                verb = {"won": "WON", "lost": "LOST", "push": "PUSH"}[r["status"]]
                html += (f'<div class="ge-reveal {r["status"]}" style="animation-delay:{k * 120}ms"><div>'
                         f'<b>{r["label"]}</b> <span class="ge-meta">({ui.american(r["odds"])}) · ${r["stake"]:,.0f} · {r["game"]}</span><br>'
                         f'<span class="ge-meta">Final: {r["final"]}</span></div>'
                         f'<div class="amt">{verb} {money(r["profit"])}</div></div>')
            st.html(html)
            if reveal.get("fresh"):
                reveal["fresh"] = False
                st.html("<script>setTimeout(function(){var e=document.querySelector('.st-key-reveal-top');"
                        "if(e)e.scrollIntoView({behavior:'smooth',block:'center'});},300);</script>", unsafe_allow_javascript=True)
                if tot > 0:
                    st.balloons()
            st.button("Play another week", type="primary", on_click=clear_slip, icon=":material/replay:")

# ============================================================ 3. follow the model
with tab_follow:
    if graded.empty:
        st.write("No finished games yet.")
    else:
        st.caption("What if you had bet the same amount on every model pick? Uses the saved pregame forecasts and the "
                   "Vegas closing odds. Each pick counts once, before kickoff.")
        f1, f2, f3 = st.columns([1, 1.2, 2])
        fs = f1.selectbox("Season", sorted(graded.season.unique(), reverse=True), key="follow-season")
        fstake = f2.slider("Stake per game", 5, 100, 10, step=5, format="$%d", key="follow-stake")
        strat = f3.radio("Strategy", ["Model's pick to win", "Model's side of the spread", "Only picks at 65%+"],
                         horizontal=True, key="follow-strat")
        x = graded[graded.season == fs].sort_values(["week", "kickoff"]).copy()
        res = []
        for r in x.itertuples():
            if strat == "Model's side of the spread":
                if pd.isna(r.spread_line) or not isinstance(r.ats_lean, str):
                    continue
                odds = PM.DEFAULT_JUICE
                st_ = PM.outcome("spread", r.ats_lean, float(r.spread_line), r.home, r.home_score, r.away_score)
            else:
                if strat == "Only picks at 65%+" and r.pick_prob < 0.65:
                    continue
                odds = r.home_ml if r.pick == r.home else r.away_ml
                if odds is None or pd.isna(odds):
                    continue
                st_ = PM.outcome("ml", r.pick, None, r.home, r.home_score, r.away_score)
            res.append({"week": r.week, "status": st_, "profit": PM.profit(st_, fstake, float(odds))})
        res = pd.DataFrame(res)
        if res.empty:
            st.write("No games match this strategy.")
        else:
            won, lost = int((res.status == "won").sum()), int((res.status == "lost").sum())
            tot, staked = res.profit.sum(), fstake * len(res)
            st.html(ui.tiles([
                ("Profit", money(tot), f"${staked:,.0f} bet in total", "good" if tot > 0 else "bad" if tot < 0 else ""),
                ("Bets", f"{len(res)}", f"{won} won · {lost} lost", ""),
                ("Win rate", f"{won / max(1, won + lost):.0%}", "pushes not counted", ""),
                ("Return", f"{tot / staked:+.1%}", "profit ÷ money bet", "good" if tot > 0 else "bad" if tot < 0 else ""),
            ]))
            wk = res.groupby("week").profit.sum().cumsum().reset_index()
            wk["profit_label"] = wk.profit.map(lambda v: money(v))
            area = alt.Chart(wk).mark_area(line={"color": ui.TURF}, color=alt.Gradient(
                gradient="linear", stops=[alt.GradientStop(color="rgba(52,211,153,0.35)", offset=1),
                                          alt.GradientStop(color="rgba(52,211,153,0)", offset=0)], x1=1, x2=1, y1=1, y2=0)
            ).encode(x=alt.X("week:O", title="Week", axis=alt.Axis(labelAngle=0)), y=alt.Y("profit:Q", title="Running profit ($)"),
                     tooltip=["week", alt.Tooltip("profit_label:N", title="Profit")])
            zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=ui.MUTED, strokeDash=[4, 3]).encode(y="z:Q")
            st.altair_chart((zero + area).properties(height=280), width="stretch")
            st.caption("Why picking 66% of winners can still lose money: favorites pay less than even money, and the sportsbook "
                       "builds in a cut. Against the spread you need to win about 52.4% just to break even at −110.")

# ============================================================ 4. my bets
with tab_mine:
    if hist.empty:
        st.write("No bets yet. Place one in **Bet this week** or **Try a past week**.")
    else:
        h = hist.sort_values("id", ascending=False)
        result = h.status.map({"won": "✅ Won", "lost": "❌ Lost", "push": "↔ Push", "open": "⏳ Open"})
        st.dataframe(pd.DataFrame({"Placed": h.placed.str.slice(0, 16), "Type": h["mode"].map({"live": "Live", "replay": "Past week"}),
                                   "Week": h.season.astype(str) + " W" + h.week.astype(str), "Game": h.game, "Bet": h.label,
                                   "Odds": h.odds.map(ui.american), "Stake": h.stake, "Result": result,
                                   "Profit": np.where(h.status == "open", np.nan, h.profit)}),
                     hide_index=True, width="stretch", height=min(38 + 35 * len(h), 460), column_config={
                         "Stake": st.column_config.NumberColumn(format="$%.2f"),
                         "Profit": st.column_config.NumberColumn(format="$%+.2f")})
        s = hist[hist.status != "open"].sort_values("id")
        if len(s) >= 2:
            s = s.assign(n=range(1, len(s) + 1), balance=PM.START + s.profit.cumsum())
            line = alt.Chart(s).mark_line(point=True, color=ui.TURF).encode(
                x=alt.X("n:Q", title="Settled bet #", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("balance:Q", title="Balance ($)", scale=alt.Scale(zero=False)),
                tooltip=["label", "game", alt.Tooltip("profit:Q", format="$+.2f"), alt.Tooltip("balance:Q", format="$,.2f")])
            start = alt.Chart(pd.DataFrame({"z": [PM.START]})).mark_rule(color=ui.MUTED, strokeDash=[4, 3]).encode(y="z:Q")
            st.altair_chart((start + line).properties(height=260), width="stretch")
    with st.expander("Reset my wallet"):
        st.write(f"Deletes every bet for **{player}** and starts again at ${PM.START:,.0f}.")
        sure = st.checkbox("Yes, delete my bets", key="reset-sure")
        if st.button("Reset wallet", disabled=not sure, key="reset-btn"):
            PM.reset(player)
            st.session_state.pop("reveal", None)
            st.session_state.flash = "Wallet reset to $1,000"
            st.rerun()

st.caption("Practice bets use play money only. No real money is involved, and nothing here is betting advice.")

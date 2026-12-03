import json, os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import data, ui

t = data.stamp()
meta = data.meta(t)
preds = data.latest_predictions(t)
status = json.load(open(os.path.join(data.DATA, "markets_status.json"))) if os.path.exists(os.path.join(data.DATA, "markets_status.json")) else {}

st.title("Markets")
st.html('<p class="ge-sub">The same games priced by Vegas, Kalshi and Polymarket, a scan for arbitrage between them, and what '
        'history says about betting favorites.</p>')

st.subheader("This week, side by side")
if status:
    st.caption("Last market check " + status.get("checked", "never") + ". " +
               "; ".join(f"{k.capitalize()}: {v}" for k, v in status.items() if k != "checked"))
wk = preds[(preds.season == meta.get("season")) & (preds.week == meta.get("week")) & (preds.source == "live")]
if len(wk):
    tb = pd.DataFrame({"Game": wk.away + " at " + wk.home, "Home team": wk.home,
                       "Vegas": pd.to_numeric(wk.mkt_p_home), "Kalshi": pd.to_numeric(wk.kalshi_p_home),
                       "Polymarket": pd.to_numeric(wk.poly_p_home), "Football model": wk.model_p_home, "Final forecast": wk.p_home_win})
    cols = ["Vegas", "Kalshi", "Polymarket", "Football model", "Final forecast"]
    st.dataframe(ui.pct(tb, cols), hide_index=True, width="stretch", height=38 + 35 * len(tb), column_config={
        c: st.column_config.NumberColumn(format="%.0f%%", help="Home team's chance to win") for c in cols})
    if tb.Kalshi.isna().all():
        st.caption("Kalshi and Polymarket columns fill in when the weekly update runs on a normal internet connection.")

st.subheader("Arbitrage scan")
arb = data.optional_csv("arb_scan.csv", t)
if arb is not None and len(arb):
    live = arb[arb.edge > 0]
    st.write(f"**{len(live)} arbitrage{'s' if len(live) != 1 else ''}** across {len(arb)} games compared. "
             "A total cost under $1.00 to win $1 on both sides locks in the difference.")
    st.dataframe(arb[["game", "total_cost", "edge", "leg1", "stake1", "leg2", "stake2", "guaranteed_payout"]], hide_index=True,
                 width="stretch", column_config={"edge": st.column_config.NumberColumn("Locked-in edge", format="%.3f"),
                                                          "total_cost": st.column_config.NumberColumn("Cost to win $1 both sides", format="$%.3f")})
else:
    st.write("No scan yet. The scan runs with every update when Kalshi and Polymarket are reachable, or on its own with "
             "`python pipeline/arb_scanner.py`. Add a free key from the-odds-api.com as `ODDS_API_KEY` to include about 40 sportsbooks.")

th = data.thresholds(t)
if th:
    st.subheader("Does betting only big favorites pay?")
    st.caption("Total profit from $10 on every favorite priced above each threshold, at real closing moneylines.")
    rows = []
    for lab in ["2016-2026", "2025-2026"]:
        for r in th.get(lab, []):
            rows.append({"Threshold": r["threshold"], "Profit": r["profit"], "Seasons": lab.replace("-", "–")})
    d = pd.DataFrame(rows)
    d = d[d.Threshold <= 0.94]
    chart = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=18)).encode(
        x=alt.X("Threshold:Q", title="Only bet favorites priced above", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.5, 0.94])),
        y=alt.Y("Profit:Q", title="Total profit ($)"),
        color=alt.Color("Seasons:N", scale=alt.Scale(range=[ui.TURF, ui.GOAL]), legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Threshold:Q", format=".0%"), alt.Tooltip("Profit:Q", format="$+.0f"), "Seasons"])
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=ui.MUTED).encode(y="z:Q")
    st.altair_chart((zero + chart).properties(height=300), width="stretch")
    wf = th.get("walk_forward", [])
    if wf:
        tot_b = sum(x["bets"] for x in wf); tot_p = sum(x["profit"] for x in wf)
        st.write(f"Picking the best threshold from earlier seasons and betting the next season with it lost **${-tot_p:,.0f} "
                 f"over {tot_b} bets** ({tot_p / (10 * tot_b):+.1%}). Favorites win about as often as their price says.")
    wr = data.win_rate_by_price(t)
    if len(wr):
        x = wr[wr.period == "2016-2026"]
        band = x.band.str.strip("[)").str.split(", ").map(lambda v: f"{float(v[0]):.0%} to {float(v[1]):.0%}")
        tw = pd.DataFrame({"Favorite priced at": band, "Games": x.games, "Market said": x.market_said,
                           "Actually won": x.won, "Return on $10 bets": x.roi})
        tw = ui.pct(tw, ["Market said", "Actually won", "Return on $10 bets"])
        st.dataframe(tw, hide_index=True, width="stretch", height=38 + 35 * len(tw), column_config={
            "Market said": st.column_config.NumberColumn(format="%.1f%%"), "Actually won": st.column_config.NumberColumn(format="%.1f%%"),
            "Return on $10 bets": st.column_config.NumberColumn(format="%+.1f%%")})

st.subheader("Kalshi history")
kb = data.optional_csv("kalshi_bets.csv", t)
if kb is not None and len(kb):
    c = st.columns(3)
    ui.stat(c[0], "Kalshi games priced", len(kb), "since the 2025 season")
    ui.stat(c[1], "Kalshi favorite won", f"{kb.won.mean():.1%}", f"priced at {kb.kalshi_prob.mean():.1%} on average")
    ui.stat(c[2], "$10 on every favorite", f"${kb.profit.sum():+,.0f}", "after Kalshi fees")
else:
    st.write("Run `python pipeline/kalshi_threshold.py` once on your computer to pull Kalshi's pregame prices for every game since "
             "2025. The results show up here.")

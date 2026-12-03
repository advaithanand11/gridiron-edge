import altair as alt
import pandas as pd
import streamlit as st
import data, ui

t = data.stamp()
ex = data.experiments(t)
bt = data.backtest(t)
meta = data.meta(t)

st.title("Model lab")
st.html('<p class="ge-sub">How the model was built and tested. Every number here comes from games the model never trained on: '
        'each season is predicted by a model trained only on earlier seasons.</p>')

if ex.get("rows"):
    s0, s1 = ex["select_seasons"]; h0, h1 = ex["holdout_seasons"]
    st.subheader("What each upgrade did")
    st.caption(f"Settings were chosen using {s0}–{s1} and checked on {h0}–{h1}, which the choice never saw.")
    rows = []
    for r in ex["rows"]:
        h = r["holdout"]
        rows.append({"Step": r["experiment"].strip().replace("half-life", "Rating half-life"), "What it is": r.get("note", ""), "Winners picked": h["acc"],
                     "Brier score": h["brier"], "Avg miss (points)": h["mae"]})
    v = ex["rows"][0]["holdout"]
    rows.append({"Step": "Vegas closing line", "What it is": "the market benchmark", "Winners picked": v["vegas_acc"],
                 "Brier score": v["vegas_brier"], "Avg miss (points)": v["vegas_mae"]})
    st.dataframe(ui.pct(pd.DataFrame(rows), ["Winners picked"]), hide_index=True, width="stretch", column_config={
        "Winners picked": st.column_config.NumberColumn(format="%.1f%%"),
        "Brier score": st.column_config.NumberColumn(format="%.4f", help="Lower is better; 0.25 is a coin flip"),
        "Avg miss (points)": st.column_config.NumberColumn(format="%.2f")})
    st.markdown(
        "The football-only model improved with each validated step, but it still trails Vegas. The final forecast starts "
        "from the Vegas line and adds the model's opinion only as far as testing says it helps. That weight has come out at "
        "zero, so the final forecast matches the market's accuracy.")

if bt.get("accuracy"):
    a = bt["accuracy"]
    st.subheader("Full backtest, 2020 to now")
    c = st.columns(4)
    ui.stat(c[0], "Games tested", f"{a['n_games']:,}", "all out of sample")
    ui.stat(c[1], "Final forecast accuracy", f"{a['blended_acc']:.1%}", f"Vegas {a['market_acc']:.1%}")
    ui.stat(c[2], "Final Brier score", f"{a['blended_brier']:.4f}", f"Vegas {a['market_brier']:.4f}")
    ui.stat(c[3], "Football model alone", f"{a['model_only_acc']:.1%}", f"Brier {a['model_only_brier']:.4f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Does the model know something Vegas doesn't?")
        st.caption("Each season, how much of the model's disagreement with the line showed up in results (1 = all of it, 0 = none). "
                   "Bars show the measured value; whiskers show its uncertainty.")
        b = pd.DataFrame([{"Season": str(k), "beta": v["beta_raw"], "lo": v["beta_raw"] - v["beta_se"], "hi": v["beta_raw"] + v["beta_se"]}
                          for k, v in bt["blends"].items()])
        bars = alt.Chart(b).mark_bar(color=ui.TURF).encode(x=alt.X("Season:N"), y=alt.Y("beta:Q", title="Weight on the model"))
        err = alt.Chart(b).mark_rule(color=ui.INK).encode(x="Season:N", y="lo:Q", y2="hi:Q")
        zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=ui.MUTED).encode(y="z:Q")
        st.altair_chart((bars + err + zero).properties(height=280), width="stretch")
    with right:
        st.subheader("Betting rules tested")
        pol = bt["policy"]
        st.caption("A rule goes live only if it made money in the seasons used to pick it AND in later seasons it never saw.")
        g = []
        for r in bt["grid"]:
            f = lambda d: f"{d['n']} bets, {d['roi']:+.1%}" if d["n"] else "no bets"
            g.append({"Bet type": "Moneyline" if r["kind"] == "ML" else "Spread", "Only bets with EV above": f"{r['ev_min']:.0%}",
                      f"{bt['select_seasons'][0]}–{bt['select_seasons'][-1]}": f(r["select"]),
                      f"{bt['holdout_seasons'][0]}–{bt['holdout_seasons'][-1]}": f(r["holdout"])})
        st.dataframe(pd.DataFrame(g), hide_index=True, width="stretch", height=300)
        st.write(f"Moneyline rule: **{'live' if pol['ML']['live'] else 'not live'}**. "
                 f"Spread rule: **{'live' if pol['Spread']['live'] else 'not live'}**.")

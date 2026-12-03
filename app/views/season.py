import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import data, ui

t = data.stamp()
g = data.graded(t)
ui.header("Graded after every game", "Track record",
          "Every pick is saved before kickoff and checked after the game. Nothing is deleted or redone.")
if g.empty:
    st.info("No finished games yet. Results appear here after the first games end.")
    st.stop()

seasons = sorted(g.season.unique(), reverse=True)
season = st.segmented_control("Season", seasons, default=seasons[0], format_func=str) or seasons[0]
s = g[g.season == season]

ours, vegas, model = int(s.pick_correct.sum()), int(s.vegas_correct.sum()), int(s.model_correct.sum())
with st.container(key="tour-record-stats"):
    st.html(ui.tiles([("Our picks", f"{s.pick_correct.mean():.0%}", f"{ours} right out of {len(s)}", "good"),
                      ("Vegas favorites", f"{s.vegas_correct.mean():.0%}", f"{vegas} right out of {len(s)}", ""),
                      ("Stats-only model", f"{s.model_correct.mean():.0%}", "uses no betting lines at all", ""),
                      ("Brier score (lower = better)", f"{s.brier_final.mean():.3f}", f"Vegas {s.brier_vegas.mean():.3f}", "")]))

diff = ours - vegas
verdict = ("**We matched Vegas exactly.**" if diff == 0 else
           f"**We picked {abs(diff)} {'more' if diff > 0 else 'fewer'} winner{'s' if abs(diff) != 1 else ''} than Vegas.**")
st.markdown(verdict + " Matching Vegas is hard: its lines reflect millions of dollars of bets and late news.")

chart_box = st.container(key="tour-record-chart")
chart_box.subheader("Winners picked, week by week")
long = []
for col, name in [("pick_correct", "Our picks"), ("vegas_correct", "Vegas"), ("model_correct", "Stats-only model")]:
    cum = s.sort_values(["week", "kickoff"]).groupby("week")[col].agg(["sum", "count"]).cumsum()
    long.append(pd.DataFrame({"week": cum.index, "accuracy": cum["sum"] / cum["count"], "who": name}))
chart_box.altair_chart(alt.Chart(pd.concat(long)).mark_line(point=True).encode(
    x=alt.X("week:O", title="Week", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("accuracy:Q", title="Season so far", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.5, 0.85])),
    color=alt.Color("who:N", title=None, legend=alt.Legend(orient="top"),
                    scale=alt.Scale(domain=["Our picks", "Vegas", "Stats-only model"], range=[ui.TURF, "#60A5FA", ui.GOAL])),
    tooltip=["week", "who", alt.Tooltip("accuracy:Q", format=".0%")]).properties(height=300), width="stretch")

st.subheader("Look back at any week")
weeks = sorted(s.week.unique())
w = st.select_slider("Week", options=weeks, value=weeks[-1])
x = s[s.week == w].sort_values("kickoff")
st.write(f"Week {w}: **{int(x.pick_correct.sum())} right, {int((x.pick_correct == 0).sum())} wrong.**")
st.dataframe(pd.DataFrame({
    "Game": x.away + " at " + x.home,
    "Our pick": x.pick.map(ui.TEAM_NAMES),
    "Chance": (x.pick_prob * 100).round(),
    "Final score": x.away + " " + x.away_score.astype(int).astype(str) + ", " + x.home + " " + x.home_score.astype(int).astype(str),
    "Result": np.where(x.pick_correct == 1, "✅ Right", np.where(x.pick_correct == 0, "❌ Wrong", "Tie")),
}), hide_index=True, width="stretch", height=38 + 35 * len(x),
    column_config={"Chance": st.column_config.NumberColumn(format="%.0f%%")})

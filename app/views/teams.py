import altair as alt
import pandas as pd
import streamlit as st
import data, ui

t = data.stamp()
f = data.features(t)
rw = data.ratings_weekly(t)
meta = data.meta(t)
season, week = int(meta.get("season", f.season.max())), int(meta.get("week", 1))

ui.header(f"{season} season · entering week {week}", "Team rankings",
          "How good each team is. The rating is how many points a team would beat an average team by on a neutral field.")

# each team's rating entering its latest game this season
g = f[f.season == season].sort_values("kickoff")
rows = []
for tm in sorted(ui.TEAM_NAMES):
    x = g[((g.home_team == tm) | (g.away_team == tm)) & (g.week <= week)]
    if x.empty:
        continue
    r = x.iloc[-1]
    side = "home" if r.home_team == tm else "away"
    rows.append({"Team": tm, "Name": ui.TEAM_NAMES[tm], "Rating": r[f"{side}_kal"], "QB": r[f"{side}_qb_name"]})
cur = pd.DataFrame(rows)
rr = rw[(rw.season == season) & (rw.week == rw[rw.season == season].week.max())]
cur = cur.merge(rr[["team", "o_epa", "d_epa"]].rename(columns={"team": "Team"}), on="Team", how="left")
cur["Offense rank"] = cur.o_epa.rank(ascending=False, method="min").astype("Int64")
cur["Defense rank"] = cur.d_epa.rank(ascending=True, method="min").astype("Int64")   # fewer points allowed = better
cur = cur.sort_values("Rating", ascending=False).reset_index(drop=True)
cur.insert(0, "Rank", range(1, len(cur) + 1))

left, right = st.container(key="tour-rankings").columns([1, 1.25])
with left:
    st.dataframe(cur[["Rank", "Name", "Rating", "Offense rank", "Defense rank", "QB"]], hide_index=True,
                 width="stretch", height=38 + 35 * len(cur), column_config={
                     "Name": "Team",
                     "Rating": st.column_config.NumberColumn("Points vs average", format="%+.1f")})
with right:
    st.subheader("Offense vs defense")
    st.caption("Top right is best: good at scoring and good at stopping the other team.")
    ax = dict(labels=False, ticks=False, grid=False)
    pts = alt.Chart(cur).mark_circle(size=160, opacity=0.9).encode(
        x=alt.X("o_epa:Q", title="Better offense →", axis=alt.Axis(**ax)),
        y=alt.Y("d_epa:Q", title="Better defense →", scale=alt.Scale(reverse=True), axis=alt.Axis(**ax)),
        color=alt.Color("Team:N", scale=alt.Scale(domain=list(ui.TEAM_COLORS), range=list(ui.TEAM_COLORS.values())), legend=None),
        tooltip=["Name", "Offense rank", "Defense rank"])
    labels = alt.Chart(cur).mark_text(dy=-12, fontSize=11, color=ui.INK).encode(
        x="o_epa:Q", y=alt.Y("d_epa:Q", scale=alt.Scale(reverse=True)), text="Team:N")
    rules = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=ui.LINE).encode(x="z:Q") + \
        alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=ui.LINE).encode(y="z:Q")
    st.altair_chart((rules + pts + labels).properties(height=440), width="stretch")

    st.subheader("How teams have risen and fallen")
    pick = st.multiselect("Teams", list(cur.Team), default=list(cur.Team[:3]) + list(cur.Team[-1:]))
    hist = [{"Team": tm, "week": r.week, "rating": getattr(r, f"{'home' if r.home_team == tm else 'away'}_kal")}
            for tm in pick for r in g[(g.home_team == tm) | (g.away_team == tm)].itertuples()]
    if hist:
        st.altair_chart(alt.Chart(pd.DataFrame(hist)).mark_line(point=True).encode(
            x=alt.X("week:O", title="Week", axis=alt.Axis(labelAngle=0)), y=alt.Y("rating:Q", title="Points vs average"),
            color=alt.Color("Team:N", scale=alt.Scale(domain=list(ui.TEAM_COLORS), range=list(ui.TEAM_COLORS.values()))),
            tooltip=["Team", "week", alt.Tooltip("rating:Q", format="+.1f")]).properties(height=260), width="stretch")

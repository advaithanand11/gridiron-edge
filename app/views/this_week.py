import json
import numpy as np
import pandas as pd
import streamlit as st
import data, ui

t = data.stamp()
meta = data.meta(t)
preds = data.latest_predictions(t)
fav = st.session_state.get("fav_team", "None")

if preds.empty or not meta:
    st.title("No forecasts yet")
    st.write("Run `python run_all.py` to download the data and make this week's forecasts.")
    st.stop()

season, week = int(meta["season"]), int(meta["week"])
wk = preds[(preds.season == season) & (preds.week == week)]
upcoming = wk[wk.source == "live"].copy()
graded = data.graded(t)
done = graded[(graded.season == season) & (graded.week == week)]
upcoming = upcoming[~upcoming.game_id.isin(done.game_id)].sort_values("kickoff")
if fav != "None":
    upcoming = pd.concat([upcoming[(upcoming.home == fav) | (upcoming.away == fav)],
                          upcoming[(upcoming.home != fav) & (upcoming.away != fav)]])

ui.header(f"{season} season · Week {week}", "This week's picks",
          "Who we think wins each game, how sure we are, and the spread our model predicts next to the Vegas line.")

# ---------- scoreboard
s = graded[graded.season == season]
with st.container(key="tour-scoreboard"):
    if len(s):
        right, wrong = int(s.pick_correct.sum()), int((s.pick_correct == 0).sum())
        ours, vegas = s.pick_correct.mean(), s.vegas_correct.mean()
        gap = int(s.pick_correct.sum() - s.vegas_correct.sum())
        st.html(ui.tiles([
            (f"Our record in {season}", f"{right}–{wrong}", f"{ours:.0%} of winners picked", "good"),
            ("Vegas favorites", f"{vegas:.0%}", "the benchmark to beat", ""),
            ("Us vs Vegas", f"{gap:+d}" if gap else "Even", "more winners than Vegas" if gap > 0 else
             "fewer winners than Vegas" if gap < 0 else "same number of winners", "good" if gap > 0 else "bad" if gap < 0 else ""),
            ("Games left this week", f"{len(upcoming)}", f"week {week}", ""),
        ]))

if upcoming.empty:
    st.html('<div class="ge-status"><b>All of this week\'s games have been played.</b> The next week\'s picks appear after '
            'the next update (<code>python3 run_all.py</code>). Meanwhile, try <b>Practice bets → Try a past week</b>.</div>')


def mini(k, v, s="", accent=False):
    return f'<div class="ge-mini"><div class="k">{k}</div><div class="v{" accent" if accent else ""}">{v}</div><div class="s">{s}</div></div>'


# ---------- one card per game
for i, (_, g) in enumerate(upcoming.iterrows()):
    g = g.to_dict()
    home, away, pick, p = g["home"], g["away"], g["pick"], g["pick_prob"]
    line = g["spread_line"] if g["spread_line"] is not None and not pd.isna(g["spread_line"]) else None
    vegas_pick = None if pd.isna(g["mkt_p_home"]) else (home if g["mkt_p_home"] >= 0.5 else away)
    with st.container(key=f"tour-game-{i}"):
        a, b = st.columns([1.6, 1], vertical_alignment="center")
        a.html(f'<div class="ge-match">{ui.swatch(away)}{away}<span class="at">at</span>{ui.swatch(home)}{home}</div>'
               f'<div class="ge-names">{ui.TEAM_NAMES[away]} at {ui.TEAM_NAMES[home]} · '
               f'{pd.Timestamp(g["kickoff"]):%a %b %-d, %-I:%M %p} ET</div>')
        conf = ui.confidence(p)
        b.html(f'<div class="ge-pickbox"><div class="lab">Our pick</div>'
               f'<div><span class="team">{ui.TEAM_NAMES[pick]}</span><span class="pct">{p:.0%}</span></div>'
               f'<span class="ge-conf{" toss" if conf == "Toss-up" else ""}">{conf}</span></div>')
        st.html(ui.labeled_bar(g["p_home_win"], home, away))

        model_sp = ui.line_text(g["model_margin"], home, away)
        vegas_sp = ui.line_text(line, home, away) if line is not None else "n/a"
        if line is not None:
            diff = g["model_margin"] - line
            fav_side = home if diff > 0 else away
            edge_note = "agrees with Vegas" if abs(diff) < 0.5 else f"{abs(diff):.1f} pts more on {fav_side}"
        else:
            edge_note = ""
        lo, hi = g.get("model_lo"), g.get("model_hi")
        rng = f"range {ui.line_text(lo, home, away)} to {ui.line_text(hi, home, away)}" if lo is not None and not pd.isna(lo) else ""
        hp, ap = g.get("home_pts_proj"), g.get("away_pts_proj")
        score = (f"{away} {ap:.0f} – {home} {hp:.0f}" if hp is not None and not pd.isna(hp) else g["sim_score"])
        tot = g.get("total_line")
        tot_txt = f"{tot:g}" if tot is not None and not pd.isna(tot) else "n/a"
        tm = g.get("total_model")
        st.html('<div class="ge-minis">'
                + mini("Model spread", model_sp, rng, accent=True)
                + mini("Vegas spread", vegas_sp, edge_note)
                + mini("Projected score", score, "median of 20,000 sims")
                + mini("Over/under", tot_txt, f"model {tm:.1f}" if tm is not None and not pd.isna(tm) else "")
                + '</div>')

        with st.container(key=f"tour-details-{i}"):
            with st.expander("Details: reasons, injuries, quarterbacks"):
                l, r = st.columns([1, 1])
                drv = json.loads(g["drivers"]) if g.get("drivers") else []
                reasons = [(home if x["pts"] > 0 else away, ui.plain_factor(x["factor"]), abs(x["pts"]))
                           for x in drv[:5] if abs(x["pts"]) >= 0.05]
                with l:
                    st.markdown("**Biggest reasons in the stats**")
                    if reasons:
                        st.html('<ul class="ge-why">' + "".join(
                            f'<li>{ui.swatch(tm_)}<b>{ui.TEAM_NAMES[tm_]}</b>: {why} <span class="ge-meta">(+{pts:.2f} pts)</span></li>'
                            for tm_, why, pts in reasons) + "</ul>")
                    else:
                        st.caption("No single factor stands out.")
                    st.markdown(f"**Quarterbacks:** {g['away_qb']} ({away}) vs {g['home_qb']} ({home})")
                    agree = ("Vegas favors the same team." if vegas_pick == pick else
                             f"Vegas favors {ui.TEAM_NAMES[vegas_pick]}.") if vegas_pick else ""
                    st.caption(f"Stats-only model: {ui.TEAM_NAMES[g['model_pick']]} {max(g['model_p_home'], 1 - g['model_p_home']):.0%}. {agree}")
                with r:
                    st.markdown("**Spread ruler**")
                    st.html(ui.ruler_svg(g))
                    st.caption("Gold dot = model spread (bar = its range). White diamond = Vegas. Green lines mark 3 and 7, the most common winning margins.")
                inj = json.loads(g["injuries"]) if g.get("injuries") else {}
                out = [f'<span class="ge-{x["status"].lower() if x["status"] != "Questionable" else "q"}">{x["name"]}</span> '
                       f'({tm_} {x["pos"]}, {x["status"]})' for tm_ in (away, home) for x in inj.get(tm_, [])
                       if x["status"] in ("Out", "Doubtful")][:8]
                if out:
                    st.html('<div><b>Key players out:</b> ' + ", ".join(out) + "</div>")
                if g.get("margin_hist"):
                    st.altair_chart(ui.margin_chart(g), width="stretch")

if len(done):
    st.subheader("Already played this week")
    st.dataframe(pd.DataFrame({
        "Game": done.away + " at " + done.home,
        "Our pick": done.pick.map(ui.TEAM_NAMES),
        "Chance": (done.pick_prob * 100).round(),
        "Final score": done.away + " " + done.away_score.astype(int).astype(str) + ", " + done.home + " " + done.home_score.astype(int).astype(str),
        "Result": np.where(done.pick_correct == 1, "✅ Right", np.where(done.pick_correct == 0, "❌ Wrong", "Tie"))}),
        hide_index=True, width="stretch", column_config={"Chance": st.column_config.NumberColumn(format="%.0f%%")})

st.caption("These are forecasts, not betting tips. In testing, no betting strategy based on them made money. "
           "Want to try anyway? Use play money on the Practice bets page.")

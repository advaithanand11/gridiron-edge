"""ui.py - shared look (dark theme) and reusable pieces: styles, team colors, cards, the spread ruler, charts."""
import json
import altair as alt
import numpy as np
import streamlit as st

# dark palette
TURF, TURF_SOFT, INK, MUTED, LINE, PAPER, CARD, GOAL, LOSS = (
    "#34D399", "#123528", "#E6EDF3", "#8B98A8", "#263241", "#0B0F14", "#121922", "#FBBF24", "#F87171")

_RAW_COLORS = {"ARI": "#97233F", "ATL": "#A71930", "BAL": "#241773", "BUF": "#00338D", "CAR": "#0085CA", "CHI": "#0B162A",
               "CIN": "#FB4F14", "CLE": "#311D00", "DAL": "#003594", "DEN": "#FB4F14", "DET": "#0076B6", "GB": "#203731",
               "HOU": "#03202F", "IND": "#002C5F", "JAX": "#006778", "KC": "#E31837", "LV": "#A5ACAF", "LAC": "#0080C6",
               "LA": "#003594", "MIA": "#008E97", "MIN": "#4F2683", "NE": "#002244", "NO": "#D3BC8D", "NYG": "#0B2265",
               "NYJ": "#125740", "PHI": "#004C54", "PIT": "#FFB612", "SF": "#AA0000", "SEA": "#002244", "TB": "#D50A0A",
               "TEN": "#4B92DB", "WAS": "#5A1414"}


def _lift(hex_color, floor=0.30):
    """Lighten very dark team colors so they stay visible on a dark background."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    for _ in range(12):
        if (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 >= floor:
            break
        r, g, b = (int(c + (255 - c) * 0.14) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


TEAM_COLORS = {t: _lift(c) for t, c in _RAW_COLORS.items()}
TEAM_NAMES = {"ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers", "CHI": "Bears",
              "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers",
              "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs", "LV": "Raiders", "LAC": "Chargers",
              "LA": "Rams", "MIA": "Dolphins", "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants",
              "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SF": "49ers", "SEA": "Seahawks", "TB": "Buccaneers",
              "TEN": "Titans", "WAS": "Commanders"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&family=Inter:wght@400;500;600;700&display=swap');
html, body, .stMarkdown, .stText, p, li, label, input, textarea, button {{ font-family: 'Inter', system-ui, sans-serif; }}
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(1200px 500px at 10% -10%, rgba(52,211,153,0.08), transparent 60%),
              radial-gradient(900px 500px at 110% 0%, rgba(59,130,246,0.07), transparent 60%), {PAPER}; }}
[data-testid="stSidebar"] {{ background: #0E141B; border-right: 1px solid {LINE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ font-family: 'Archivo', system-ui, sans-serif !important; font-stretch: 78%; font-weight: 760 !important;
  letter-spacing: 0; color: {INK}; text-wrap: balance; }}
h1 {{ font-size: 2.7rem !important; line-height: 1.02 !important; }}
h2 {{ font-size: 1.7rem !important; }}
h3 {{ font-size: 1.25rem !important; }}
.ge-eyebrow {{ color: {TURF}; font-weight: 700; font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: -0.6rem; }}
.ge-sub {{ color: {MUTED}; font-size: 1.02rem; margin-top: -0.3rem; max-width: 72ch; }}
.ge-note {{ color: {MUTED}; font-size: 0.86rem; max-width: 78ch; }}
.ge-meta {{ color: {MUTED}; font-size: 0.85rem; margin-top: 0.25rem; }}

/* stat tiles */
.ge-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 0.4rem 0 0.6rem; }}
.ge-tile {{ background: linear-gradient(180deg, #151D27, {CARD}); border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px;
  animation: ge-rise .5s cubic-bezier(.2,.8,.2,1) both; }}
.ge-tile .l {{ color: {MUTED}; font-size: 0.8rem; font-weight: 600; letter-spacing: .02em; }}
.ge-tile .v {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 780; font-size: 2.1rem; line-height: 1.15;
  color: {INK}; font-variant-numeric: tabular-nums; }}
.ge-tile .v.good {{ color: {TURF}; }} .ge-tile .v.bad {{ color: {LOSS}; }}
.ge-tile .n {{ color: {MUTED}; font-size: 0.8rem; min-height: 1rem; }}
.ge-stat .l {{ color: {MUTED}; font-size: 0.85rem; }}
.ge-stat .v {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 760; font-size: 2rem; line-height: 1.1; color: {INK};
  font-variant-numeric: tabular-nums; }}
.ge-stat .n {{ color: {MUTED}; font-size: 0.8rem; min-height: 1rem; }}

/* cards: any container keyed card-*, tour-game-*, tour-bet-* */
[class*="st-key-tour-game-"], [class*="st-key-tour-bet-"], [class*="st-key-card-"] {{
  background: linear-gradient(180deg, #141C26, {CARD}); border: 1px solid {LINE}; border-radius: 18px; padding: 18px 20px 12px;
  animation: ge-rise .55s cubic-bezier(.2,.8,.2,1) both; transition: border-color .2s, transform .2s; }}
[class*="st-key-tour-game-"]:hover, [class*="st-key-tour-bet-"]:hover, [class*="st-key-card-"]:hover {{ border-color: #3A4A5E; }}
@keyframes ge-rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}

.ge-match {{ font-family: 'Archivo', sans-serif; font-stretch: 75%; font-weight: 800; font-size: 1.75rem; line-height: 1.05; color: {INK}; }}
.ge-match .at {{ color: {MUTED}; font-weight: 500; font-size: 1.1rem; margin: 0 0.35rem; }}
.ge-names {{ color: {MUTED}; font-size: 0.85rem; }}
.ge-sw {{ display: inline-block; width: 0.5rem; height: 1.3rem; border-radius: 3px; margin-right: 0.35rem; vertical-align: -0.18rem; }}
.ge-pickbox {{ text-align: right; }}
.ge-pickbox .lab {{ color: {MUTED}; font-size: 0.75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }}
.ge-pickbox .team {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 780; font-size: 1.35rem; color: {INK}; }}
.ge-pickbox .pct {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 800; font-size: 2.3rem; line-height: 1; color: {TURF};
  font-variant-numeric: tabular-nums; margin-left: 0.4rem; }}
.ge-conf {{ display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 0.15rem 0.55rem; border-radius: 999px;
  background: {TURF_SOFT}; color: {TURF}; margin-top: 0.3rem; }}
.ge-conf.toss {{ background: #2A2F38; color: {MUTED}; }}

.ge-bar {{ display: flex; height: 10px; border-radius: 6px; overflow: hidden; background: {LINE}; margin-top: 0.9rem; gap: 2px; }}
.ge-bar span {{ display: block; height: 100%; transition: width .8s cubic-bezier(.2,.8,.2,1); animation: ge-grow 1s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes ge-grow {{ from {{ width: 50%; }} }}
.ge-barlab {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: 0.82rem; margin-top: 0.3rem; font-variant-numeric: tabular-nums; }}
.ge-barlab b {{ color: {INK}; }}

.ge-minis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 0.9rem 0 0.4rem; }}
.ge-mini {{ background: #0F151D; border: 1px solid {LINE}; border-radius: 12px; padding: 9px 12px; }}
.ge-mini .k {{ color: {MUTED}; font-size: 0.72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }}
.ge-mini .v {{ font-family: 'Archivo', sans-serif; font-stretch: 82%; font-weight: 740; font-size: 1.2rem; color: {INK};
  font-variant-numeric: tabular-nums; }}
.ge-mini .v.accent {{ color: {GOAL}; }}
.ge-mini .s {{ color: {MUTED}; font-size: 0.74rem; }}
@media (max-width: 760px) {{ .ge-minis {{ grid-template-columns: repeat(2, 1fr); }} h1 {{ font-size: 2rem !important; }}
  .ge-match {{ font-size: 1.4rem; }} .ge-pickbox {{ text-align: left; }} }}

.ge-chip {{ display: inline-block; font-size: 0.78rem; padding: 0.14rem 0.55rem; border-radius: 999px; background: {TURF_SOFT};
  color: {TURF}; font-weight: 600; margin: 0.15rem 0.25rem 0 0; font-variant-numeric: tabular-nums; }}
.ge-chip.off {{ background: #1C2430; color: {MUTED}; font-weight: 500; }}
.ge-chip.warn {{ background: #3A2E0E; color: {GOAL}; }}
.ge-chip.bad {{ background: #3A1717; color: {LOSS}; }}
.ge-status {{ border-left: 4px solid {TURF}; background: {CARD}; border-radius: 10px; padding: 0.85rem 1.1rem; margin: 0.4rem 0 1rem;
  max-width: 82ch; color: {INK}; }}
.ge-status.bet {{ border-left-color: {GOAL}; }}
.ge-pick {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 750; font-size: 1.25rem; }}
.ge-big {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 800; font-size: 2.3rem; line-height: 1; color: {INK}; }}
.ge-lede {{ font-size: 1.08rem; max-width: 72ch; }}
.ge-why li {{ margin: 0.1rem 0; }}
.ge-up {{ color: {TURF}; font-weight: 700; }} .ge-down {{ color: {LOSS}; font-weight: 700; }}
.ge-out {{ color: {LOSS}; font-weight: 650; }} .ge-doubtful {{ color: {GOAL}; font-weight: 650; }} .ge-q {{ color: {MUTED}; }}

/* result reveal (practice page) */
.ge-reveal {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; background: {CARD}; border: 1px solid {LINE};
  border-left: 4px solid {MUTED}; border-radius: 12px; padding: 10px 14px; margin: 6px 0; animation: ge-rise .5s both; }}
.ge-reveal.won {{ border-left-color: {TURF}; }} .ge-reveal.lost {{ border-left-color: {LOSS}; }}
.ge-reveal .amt {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 800; font-size: 1.3rem; font-variant-numeric: tabular-nums; }}
.ge-reveal.won .amt {{ color: {TURF}; }} .ge-reveal.lost .amt {{ color: {LOSS}; }}

/* brand */
.ge-brand {{ display: flex; align-items: center; gap: 10px; margin: 0.2rem 0 0.2rem; }}
.ge-brand .logo {{ width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-size: 18px;
  background: linear-gradient(135deg, {TURF}, #059669); color: #04130D; font-weight: 900; }}
.ge-brand .name {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 800; font-size: 1.35rem; color: {INK}; }}

/* guide tab (fixed on the right edge) */
.st-key-ge-guide-btn {{ position: fixed !important; right: 0; top: 42%; z-index: 99990; width: auto !important; }}
.st-key-ge-guide-btn button {{ writing-mode: vertical-rl; transform: rotate(180deg); border-radius: 0 12px 12px 0 !important;
  background: linear-gradient(180deg, {TURF}, #059669) !important; color: #04130D !important; border: none !important;
  padding: 16px 9px !important; font-weight: 800 !important; letter-spacing: .08em; box-shadow: -6px 0 24px rgba(52,211,153,.25);
  animation: ge-nudge 3.5s ease-in-out infinite; }}
.st-key-ge-guide-btn button p {{ font-weight: 800 !important; }}
.st-key-ge-guide-btn button:hover {{ filter: brightness(1.1); }}
@keyframes ge-nudge {{ 0%, 88%, 100% {{ transform: rotate(180deg) translateX(0); }} 92% {{ transform: rotate(180deg) translateX(5px); }}
  96% {{ transform: rotate(180deg) translateX(0); }} }}

/* tour card */
[class*="st-key-ge-tour-card"] {{ position: fixed !important; right: 64px; bottom: 28px; width: min(400px, calc(100vw - 90px)) !important;
  z-index: 100000; background: linear-gradient(180deg, #17212C, #111821); border: 1px solid {TURF}; border-radius: 18px;
  padding: 18px 20px 14px; box-shadow: 0 24px 70px rgba(0,0,0,.65), 0 0 0 1px rgba(52,211,153,.15);
  animation: ge-cardin .5s cubic-bezier(.2,.9,.25,1.15) both; }}
[class*="st-key-ge-tour-card-center"] {{ left: 0; right: 0; top: 0; bottom: 0; margin: auto;
  height: fit-content; width: min(480px, calc(100vw - 40px)) !important;
  box-shadow: 0 0 0 9999px rgba(3,6,10,.74), 0 24px 70px rgba(0,0,0,.65) !important; }}
@keyframes ge-cardin {{ from {{ opacity: 0; transform: translateY(24px) scale(.96); }} to {{ opacity: 1; transform: none; }} }}
.ge-tour-step {{ color: {TURF}; font-size: 0.72rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }}
.ge-tour-title {{ font-family: 'Archivo', sans-serif; font-stretch: 80%; font-weight: 800; font-size: 1.45rem; color: {INK}; margin: 2px 0 6px; }}
.ge-tour-body {{ color: #C9D3DE; font-size: 0.93rem; line-height: 1.5; animation: ge-rise .45s .08s both; }}
.ge-dots {{ display: flex; gap: 5px; margin: 12px 0 4px; }}
.ge-dots i {{ width: 7px; height: 7px; border-radius: 99px; background: {LINE}; transition: all .3s; }}
.ge-dots i.on {{ width: 22px; background: {TURF}; }}
.ge-dots i.done {{ background: #2F7A5F; }}
.ge-backdrop {{ position: fixed; inset: 0; background: rgba(3,6,10,.72); z-index: 99995; animation: ge-fade .4s both; backdrop-filter: blur(2px); }}
@keyframes ge-fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
</style>
"""


def style():
    st.html(CSS)


def header(eyebrow, title, sub=None):
    st.html(f'<div class="ge-eyebrow">{eyebrow}</div>')
    st.title(title)
    if sub:
        st.html(f'<p class="ge-sub">{sub}</p>')


def tiles(items):
    """items: list of (label, value, note, tone) with tone in {'', 'good', 'bad'}."""
    html = "".join(f'<div class="ge-tile" style="animation-delay:{i * 70}ms"><div class="l">{l}</div>'
                   f'<div class="v {tone}">{v}</div><div class="n">{n}</div></div>'
                   for i, (l, v, n, tone) in enumerate(items))
    return f'<div class="ge-tiles">{html}</div>'


def stat(container, label, value, note=""):
    """A number with a label and an optional plain note underneath (no arrows)."""
    container.html(f'<div class="ge-stat"><div class="l">{label}</div><div class="v">{value}</div><div class="n">{note}</div></div>')


def svg_img(svg, max_width=440):
    import base64
    b = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{b}" style="width:100%;max-width:{max_width}px;display:block" alt="">'


def pct(df, cols):
    """Scale probability columns to 0-100 so tables can show whole percents."""
    df = df.copy()
    for c in cols:
        df[c] = df[c] * 100
    return df


PCT = {"format": "%.0f%%"}


def swatch(team):
    return f'<span class="ge-sw" style="background:{TEAM_COLORS.get(team, MUTED)}"></span>'


def line_text(margin, home, away):
    """A home-margin number as a spread: 'TB −3.5' (favorite minus points)."""
    if margin is None or (isinstance(margin, float) and np.isnan(margin)):
        return "n/a"
    if abs(margin) < 0.05:
        return "Pick'em"
    return f"{home if margin > 0 else away} −{abs(margin):.1f}"


def fmt_prob(p, fmt="Percent"):
    """Show a probability as a percent, American odds, or decimal odds."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    if fmt == "Percent":
        return f"{p:.0%}"
    if fmt == "Decimal odds":
        return f"{1 / p:.2f}"
    return f"{-100 * p / (1 - p):+.0f}" if p >= 0.5 else f"+{100 * (1 - p) / p:.0f}"


def american(o):
    if o is None or (isinstance(o, float) and np.isnan(o)):
        return "—"
    return f"{o:+.0f}"


PLAIN_FACTORS = {
    "Success rate": "Gains more yards per play", "Success rate (close games)": "Better in close games",
    "EPA per play": "More efficient offense and defense", "Early-down efficiency": "Better on 1st and 2nd down",
    "Explosive plays": "More big plays", "Rushing efficiency": "Better running game", "Sack rate": "Better at avoiding sacks",
    "Scores per drive": "Scores on more drives", "TDs per drive": "More touchdowns per drive", "Red-zone TD rate": "Better near the goal line",
    "Elo rating": "Better win/loss record", "State-space rating": "Stronger team overall", "Recent point-margin rating": "Winning by more lately",
    "Starting QB quality": "Better quarterback", "QB change": "Quarterback change", "Home QB experience": "More experienced QB",
    "Away QB experience": "More experienced QB", "Home field": "Home field", "Rest advantage": "More rest", "Dome": "Dome game",
    "Thursday game": "Short week", "Starters out": "Fewer starters injured", "Home starters out": "Fewer starters injured",
    "Away starters out": "Fewer starters injured", "Injuries: O-line": "Healthier offensive line", "Injuries: D-line": "Healthier defensive line",
    "Injuries: linebackers": "Healthier linebackers", "Injuries: skill players": "Healthier receivers and backs",
    "Injuries: secondary": "Healthier secondary", "Passing efficiency": "Better passing game",
}


def plain_factor(f):
    return PLAIN_FACTORS.get(f, f)


def confidence(p):
    """Turn a win chance into a word people understand at a glance."""
    return "Toss-up" if p < 0.55 else "Slight favorite" if p < 0.65 else "Favorite" if p < 0.75 else "Strong favorite"


def prob_bar(p_home, home, away):
    return (f'<div class="ge-bar" title="{away} {1 - p_home:.0%} / {home} {p_home:.0%}">'
            f'<span style="width:{(1 - p_home) * 100:.1f}%;background:{TEAM_COLORS.get(away, MUTED)}"></span>'
            f'<span style="width:{p_home * 100:.1f}%;background:{TEAM_COLORS.get(home, TURF)}"></span></div>')


def labeled_bar(p_home, home, away):
    """Win-chance bar with each team's percent written underneath."""
    return (prob_bar(p_home, home, away) +
            f'<div class="ge-barlab"><span><b>{away}</b> {1 - p_home:.0%}</span><span>{p_home:.0%} <b>{home}</b></span></div>')


def ruler_svg(g):
    """Spread ruler drawn as a strip of yard lines. Diamond = Vegas, gold dot = model, gold bar = model range."""
    W, H, R = 340, 70, 21
    x = lambda v: 14 + (max(-R, min(R, v)) + R) / (2 * R) * (W - 28)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Vegas {line_text(g["spread_line"], g["home"], g["away"])}, '
         f'model {line_text(g["model_margin"], g["home"], g["away"])}" style="display:block;width:100%;max-width:460px">',
         f'<rect x="{x(-R)}" y="20" width="{x(R) - x(-R)}" height="26" rx="4" fill="{TURF_SOFT}"/>']
    for k in range(-20, 21, 1):
        key = abs(k) in (3, 7)
        if k % 5 == 0 or key:
            s.append(f'<line x1="{x(k)}" x2="{x(k)}" y1="{20 if k % 5 == 0 else 24}" y2="{46 if k % 5 == 0 else 42}" '
                     f'stroke="{TURF if key else "rgba(255,255,255,0.35)"}" stroke-width="{2 if key or k == 0 else 1.2}"/>')
    for k in (-14, -7, -3, 0, 3, 7, 14):
        s.append(f'<text x="{x(k)}" y="62" font-size="12" text-anchor="middle" fill="{MUTED}" font-family="Inter,sans-serif">{abs(k)}</text>')
    s.append(f'<text x="{x(-R)}" y="13" font-size="12" fill="{MUTED}" font-family="Inter,sans-serif">{g["away"]} favored</text>')
    s.append(f'<text x="{x(R)}" y="13" font-size="12" text-anchor="end" fill="{MUTED}" font-family="Inter,sans-serif">{g["home"]} favored</text>')
    lo, hi = g.get("model_lo", g["model_margin"]), g.get("model_hi", g["model_margin"])
    s.append(f'<rect x="{x(lo)}" y="30" width="{max(3, x(hi) - x(lo))}" height="6" rx="3" fill="{GOAL}" opacity="0.55"/>')
    s.append(f'<circle cx="{x(g["model_margin"])}" cy="33" r="7" fill="{GOAL}" stroke="{PAPER}" stroke-width="1.5"/>')
    if g.get("spread_line") is not None and not np.isnan(g["spread_line"]):
        vx = x(g["spread_line"])
        s.append(f'<path d="M{vx} 21 l8 12 l-8 12 l-8 -12z" fill="{INK}"/>')
    s.append("</svg>")
    return "".join(s)


def margin_chart(g):
    h = json.loads(g["margin_hist"]) if isinstance(g["margin_hist"], str) else g["margin_hist"]
    import pandas as pd
    d = pd.DataFrame({"margin": np.arange(-35, 36), "share": h})
    d["result"] = np.where(d.margin > 0, f"{g['home']} wins", np.where(d.margin < 0, f"{g['away']} wins", "Tie"))
    base = alt.Chart(d).mark_bar(width=5).encode(
        x=alt.X("margin:Q", title=f"Final margin ({g['home']} points minus {g['away']} points)", scale=alt.Scale(domain=[-35, 35])),
        y=alt.Y("share:Q", title="Share of simulations", axis=alt.Axis(format="%")),
        color=alt.Color("result:N", scale=alt.Scale(domain=[f"{g['away']} wins", "Tie", f"{g['home']} wins"],
                                                     range=[TEAM_COLORS.get(g["away"], LOSS), MUTED, TEAM_COLORS.get(g["home"], TURF)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("margin:Q", title="Margin"), alt.Tooltip("share:Q", title="Share", format=".1%")])
    rules = []
    if g.get("spread_line") is not None and not np.isnan(g["spread_line"]):
        rules.append(alt.Chart(pd.DataFrame({"v": [g["spread_line"]]})).mark_rule(strokeDash=[4, 3], color=INK).encode(x="v:Q"))
    return alt.layer(base, *rules).properties(height=220)

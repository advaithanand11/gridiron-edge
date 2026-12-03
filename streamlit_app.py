"""Gridiron Edge - the app. Start it with:  streamlit run streamlit_app.py"""
import os, sys
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
import ui, tour  # noqa: E402

st.set_page_config(page_title="Gridiron Edge", page_icon=":material/sports_football:", layout="wide")
ui.style()

PAGES = {
    "week": st.Page("app/views/this_week.py", title="This week", icon=":material/sports_football:", default=True),
    "practice": st.Page("app/views/practice.py", title="Practice bets", icon=":material/casino:"),
    "record": st.Page("app/views/season.py", title="Track record", icon=":material/timeline:"),
    "teams": st.Page("app/views/teams.py", title="Team rankings", icon=":material/leaderboard:"),
    "how": st.Page("app/views/method.py", title="How it works", icon=":material/menu_book:"),
}

with st.sidebar:
    st.html('<div class="ge-brand"><div class="logo">GE</div><div class="name">Gridiron Edge</div></div>')
    st.caption("Weekly NFL picks, checked against Vegas.")
    st.selectbox("Your team (shown first)", ["None"] + sorted(ui.TEAM_NAMES), key="fav_team",
                 format_func=lambda t: t if t == "None" else f"{ui.TEAM_NAMES[t]} ({t})")
    with st.container(key="tour-research"):
        research = st.toggle("Show research pages", value=False, key="research",
                             help="Model lab, betting markets and the bet builder: the detailed numbers behind the picks.")
    if research:
        st.radio("Show chances as", ["Percent", "American odds", "Decimal odds"], key="odds_fmt")

nav = {"": list(PAGES.values())}
if research:
    nav["Research"] = [st.Page("app/views/model_lab.py", title="Model lab", icon=":material/science:"),
                       st.Page("app/views/markets.py", title="Markets", icon=":material/compare_arrows:"),
                       st.Page("app/views/parlay_builder.py", title="Bet builder", icon=":material/receipt_long:")]
page = st.navigation(nav)

with st.sidebar:
    st.caption("Forecasts are estimates, not guarantees. Practice bets use play money only.")

tour.guide_button()
tour.ensure_page(PAGES, page)
page.run()
tour.render()

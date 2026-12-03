"""tour.py - the animated guided tour.

A floating "Guide" tab sits on the right edge of every page. Clicking it starts a step-by-step tour: each step
switches to the right page, scrolls to one part of it, spotlights it (everything else dims) and explains it in a
card that slides in. Targets are Streamlit containers created with key="tour-..." (they get the CSS class
st-key-tour-...), so the pages only need to wrap the important parts in keyed containers.
"""
import time
import streamlit as st
import ui

STEPS = [
    {"page": "week", "target": None, "title": "Welcome to Gridiron Edge",
     "body": "Gridiron Edge predicts every NFL game: who wins, how likely it is, and by how many points. "
             "This quick tour shows you the important parts. Use <b>Next</b> and <b>Back</b>, or <b>Skip</b> any time. "
             "You can restart it from the <b>Guide</b> tab on the right edge."},
    {"page": "week", "target": "tour-scoreboard", "title": "The scoreboard",
     "body": "Our record this season, side by side with the Vegas favorites. Every pick is saved before kickoff and graded "
             "after the game, so this record can't be edited after the fact."},
    {"page": "week", "target": "tour-game-0", "title": "Every game at a glance",
     "body": "Each card shows <b>our pick and its win chance</b>, the <b>model's predicted spread</b> next to the "
             "<b>Vegas spread</b>, and the projected score. The bar shows each team's chance to win."},
    {"page": "week", "target": "tour-details-0", "title": "Why the model thinks so",
     "body": "Open <b>Details</b> to see the biggest reasons behind the pick, key injuries, the starting quarterbacks, and "
             "the spread ruler, where the gold dot is the model and the white diamond is Vegas."},
    {"page": "practice", "target": "tour-wallet", "title": "Practice betting with play money",
     "body": "Everyone starts with <b>$1,000 of play money</b>. Nothing here is real. It's a safe way to see what your "
             "profit or loss would have been. Type a name to keep your wallet between visits."},
    {"page": "practice", "target": "tour-tabs", "selector": ".st-key-tour-tabs [role='tablist']", "title": "Four ways to play",
     "body": "<b>Bet this week</b>: bet on upcoming games and they settle after the final whistle. "
             "<b>Try a past week</b>: bet on a past week and see the results instantly. "
             "<b>Follow the model</b>: see what betting every model pick would have made. "
             "<b>My bets</b>: your full history."},
    {"page": "practice", "target": "tour-bet-0", "title": "Placing a bet",
     "body": "Choose a moneyline, spread or total, enter a stake, and the card shows exactly what it pays. The model's "
             "pick and predicted spread are shown on every game, so you can follow it or fade it."},
    {"page": "record", "target": "tour-record-stats", "title": "Track record",
     "body": "How our picks compare with Vegas and with the stats-only model (which never sees betting lines), season by season."},
    {"page": "record", "target": "tour-record-chart", "title": "Week by week",
     "body": "Accuracy through the season for all three. Below it, you can open any past week and see every pick and final score."},
    {"page": "teams", "target": "tour-rankings", "title": "Team rankings",
     "body": "Every team's rating in points versus an average team, plus offense and defense ranks. The chart on the right "
             "puts the best teams in the top-right corner."},
    {"page": "how", "target": "tour-how", "title": "How it works",
     "body": "The method in four steps: collect every play since 2016, rate each team, simulate each game 20,000 times, "
             "and grade every pick. Tested only on games the model had never seen."},
    {"page": "week", "target": "tour-research", "title": "Want the details?",
     "body": "Turn on <b>Show research pages</b> in the sidebar for the Model lab, live Kalshi and Polymarket prices, and the "
             "full bet builder. That's the end of the tour. Enjoy!"},
]


def active():
    return st.session_state.get("tour") is not None


def _start():
    st.session_state.tour = 0


def _move(d):
    i = st.session_state.get("tour") or 0
    st.session_state.tour = max(0, min(len(STEPS) - 1, i + d))


def _end():
    st.session_state.tour = None


def guide_button():
    """The floating Guide tab on the right edge."""
    st.button("GUIDE", key="ge-guide-btn", icon=":material/explore:", on_click=_start, help="Take a guided tour of the app")


def ensure_page(pages, current):
    """If the tour's current step lives on another page, go there first."""
    if not active():
        return
    want = pages.get(STEPS[st.session_state.tour]["page"])
    if want is not None and want.title != current.title:
        st.switch_page(want)


def render():
    """Draw the tour card, the spotlight on the step's target, and scroll it into view."""
    if not active():
        return
    i = st.session_state.tour
    step = STEPS[i]
    n = len(STEPS)
    target = step["target"]
    sel = step.get("selector", f".st-key-{target}")
    if target:
        st.html(f"""<style>
{sel} {{ position: relative; z-index: 99996; border-radius: 16px;
  box-shadow: 0 0 0 3px {ui.TURF}, 0 0 0 9999px rgba(3,6,10,0.72) !important;
  animation: ge-spot-{i} 1.7s ease-in-out infinite !important; }}
@keyframes ge-spot-{i} {{ 50% {{ box-shadow: 0 0 0 9px rgba(52,211,153,0.30), 0 0 0 9999px rgba(3,6,10,0.72); }} }}
</style>""")
        st.html(f"""<script>/* tour step {i} {time.time()} */
(function() {{
  let tries = 0;
  const timer = setInterval(function() {{
    const el = document.querySelector("{sel}");
    if (el) {{ el.scrollIntoView({{behavior: 'smooth', block: 'center'}}); clearInterval(timer); }}
    if (++tries > 50) clearInterval(timer);
  }}, 100);
}})();
</script>""", unsafe_allow_javascript=True)

    key = f"ge-tour-card-center-{i}" if target is None else f"ge-tour-card-{i}"
    with st.container(key=key):
        dots = "".join(f'<i class="{"on" if k == i else "done" if k < i else ""}"></i>' for k in range(n))
        st.html(f'<div class="ge-tour-step">Step {i + 1} of {n}</div>'
                f'<div class="ge-tour-title">{step["title"]}</div>'
                f'<div class="ge-tour-body">{step["body"]}</div><div class="ge-dots">{dots}</div>')
        c1, c2, c3 = st.columns([1, 1, 1.2])
        c1.button("Skip", key=f"tour-skip-{i}", on_click=_end, type="tertiary", width="stretch")
        c2.button("Back", key=f"tour-back-{i}", on_click=_move, args=(-1,), disabled=i == 0, width="stretch")
        if i < n - 1:
            c3.button("Next", key=f"tour-next-{i}", on_click=_move, args=(1,), type="primary", width="stretch",
                      icon=":material/arrow_forward:")
        else:
            c3.button("Finish", key=f"tour-done-{i}", on_click=_end, type="primary", width="stretch", icon=":material/check:")

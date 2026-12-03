import streamlit as st
import data, ui

bt = data.backtest(data.stamp()).get("accuracy", {})

ui.header("The method", "How it works", "The whole idea in four steps, and what we learned.")

steps = [
    ("1", "Collect", "Every NFL play since 2016, plus injury reports, starting quarterbacks, snap counts and the Vegas odds."),
    ("2", "Rate teams", "Score every offense and defense by points added per play, adjusted for how tough the opponents were. "
                        "Elo and a Kalman-filter rating track overall strength."),
    ("3", "Predict", "A mix of two models (70% ridge regression, 30% small decision trees) predicts the margin from 39 clues. "
                     "Then each game is played 20,000 times in a simulation."),
    ("4", "Check", "Every pick is saved before kickoff and graded afterward. All testing uses games the model had never seen."),
]
with st.container(key="tour-how"):
    cols = st.columns(4)
    for col, (n, head, body) in zip(cols, steps):
        with col.container(key=f"card-how-{n}"):
            st.html(f'<div class="ge-eyebrow" style="margin:0">Step {n}</div><div class="ge-pick">{head}</div>'
                    f'<p class="ge-note" style="margin-top:6px">{body}</p>')

if bt:
    st.subheader("Tested on unseen games, 2020 to now")
    st.html(ui.tiles([
        ("Games tested", f"{bt['n_games']:,}", "none used to build the model", ""),
        ("Final forecast", f"{bt['blended_acc']:.1%}", f"Vegas {bt['market_acc']:.1%}", "good"),
        ("Stats-only model", f"{bt['model_only_acc']:.1%}", "never sees betting lines", ""),
        ("Avg miss on the margin", f"{bt['blended_mae']:.1f} pts", f"stats-only {bt['model_only_mae']:.1f} pts", ""),
    ]))

st.subheader("What we found")
acc = f" ({bt['blended_acc']:.0%} of winners over {bt['n_games']:,} games)" if bt else ""
st.markdown(f"""
- **Our picks are as accurate as Vegas{acc}.** We start from the Vegas line and only change it where testing shows it helps.
- **Stats alone get close.** A model that never sees betting odds picks about 65% of winners, about 2 points behind Vegas.
- **You can't beat Vegas with public stats.** When our model disagreed with Vegas, Vegas was usually right. That's why the app
  makes picks but doesn't give betting tips, and why the betting page uses play money.
""")

st.subheader("Why is Vegas so hard to beat?")
st.write("Betting lines combine late injury news, weather, and the opinions of thousands of people betting real money. "
         "A model built from public stats sees less than that, so getting close to Vegas is already a good result.")

st.subheader("Words you might see")
st.markdown("""
- **Win chance:** how often a team would win if the game were played many times. 70% means about 7 wins out of 10.
- **Spread:** how many points the favorite is expected to win by. "TB −3.5" means Tampa Bay is expected to win by 3.5.
- **Model spread:** the spread our stats-only model predicts. **Vegas spread:** the betting market's line.
- **Rating:** how many points a team would beat an average team by on a neutral field.
- **Moneyline / Over-under:** a bet on who wins / on whether both teams together score more or less than a number.
- **Tested on unseen games:** every result here comes from games the model hadn't seen when it was built.
""")

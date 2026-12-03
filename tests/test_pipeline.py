"""
Run:  python tests/test_pipeline.py
Checks the things that would silently ruin the results if they broke: look-ahead leakage,
betting math, simulator fairness, and grading.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import kalman, model, forecast, history, build_data

F = pd.read_parquet(os.path.join(ROOT, "data", "features.parquet"))
passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAILED: {name}"
    passed += 1
    print(f"  ok  {name}")


# 1) Kalman ratings: changing FUTURE results must not change today's pregame ratings
g = F.sort_values("kickoff").reset_index(drop=True)
cut = g.index[(g.season == 2025) & (g.week == 10)][0]
p = {**kalman.DEFAULT}
a = kalman.run(g, **p)
g2 = g.copy(); g2.loc[cut:, "home_margin"] = -g2.loc[cut:, "home_margin"]
b = kalman.run(g2, **p)
check("Kalman ratings ignore future results", np.allclose(a[:cut + 1], b[:cut + 1]))

# 2) Elo: same test
e1 = build_data.elo_ratings(g.copy())[["home_elo", "away_elo"]].values
g3 = g.copy(); g3.loc[cut:, "home_margin"] = -g3.loc[cut:, "home_margin"]
g3.loc[cut:, "home_win"] = 1 - g3.loc[cut:, "home_win"]
e2 = build_data.elo_ratings(g3)[["home_elo", "away_elo"]].values
check("Elo ratings ignore future results", np.allclose(e1[:cut + 1], e2[:cut + 1]))

# 3) Opponent-adjusted ratings for a week use only earlier weeks
tg = pd.read_parquet(os.path.join(ROOT, "data", "team_game_metrics.parquet"))
games = build_data.load_games()
sub = games[games.season.isin([2024, 2025])]
tg_sub = tg[tg.game_id.isin(sub.game_id)]
r1 = build_data.opponent_adjusted_ratings(sub, tg_sub)
wk_games = sub[(sub.season == 2025) & (sub.week >= 8)].game_id
tg_mod = tg_sub.copy(); tg_mod.loc[tg_mod.game_id.isin(wk_games), "epa"] += 5.0
r2 = build_data.opponent_adjusted_ratings(sub, tg_mod)
k = (r1.season == 2025) & (r1.week == 8)
check("Weekly team ratings ignore the week being predicted and later", np.allclose(r1[k].o_epa.values, r2[k].o_epa.values))

# 4) Forecasts train only on games before the week starts
seen = {}
orig = model.Fundamental.fit
def spy(self, df):
    seen["max_kickoff"] = df.kickoff.max(); seen["weeks"] = set(zip(df.season, df.week))
    return orig(self, df)
forecast.Fundamental.fit = spy
rows = forecast.forecast_week(F, 2026, 9, source="backfill", n_boot=0, n_sims=500, include_played=True)
start = F[(F.season == 2026) & (F.week == 9)].kickoff.min()
check("Week-9 forecast trained only on games before week 9", seen["max_kickoff"] < start and (2026, 9) not in seen["weeks"])
forecast.Fundamental.fit = orig

# 5) Betting math
check("EV is zero at break-even (-110 needs 52.38%)", abs(model.bet_ev(110 / 210, 0, -110)) < 1e-9)
check("EV of a fair coin at +100 is zero", abs(model.bet_ev(0.5, 0, 100)) < 1e-9)
check("No Kelly stake on a negative-EV bet", float(model.kelly_fraction(0.5, 0, -110)) == 0)
check("Kelly stake on a 60% coin at +100 is 20%", abs(float(model.kelly_fraction(0.6, 0, 100)) - 0.2) < 1e-9)

# 6) Simulator: at the market line, both sides cover equally; pushes happen at key numbers
pool = model.OutcomePool(F[F.played == 1])
s3 = model.simulate(3.0, np.full(10, 3.0), 0, 3.0, 44, pool, n=60000)
check("At a fair line both sides cover about equally", abs(s3["p_home_cover"] - s3["p_away_cover"]) < 0.015)
check("A 3-point line pushes 8-12% of the time", 0.08 < s3["p_push"] < 0.12)
s7 = model.simulate(7.0, np.full(10, 7.0), 0, 7.0, 44, pool, n=60000)
check("Bigger favorites win more often", s7["p_home_win"] > s3["p_home_win"] > 0.5)

# 7) Grading
gr = history.graded()
x = gr.iloc[0]
winner = x.home if x.home_margin > 0 else x.away
check("Grading marks the pick right or wrong correctly", (x.pick == winner) == bool(x.pick_correct))
check("Brier score is (probability - result) squared", abs(x.brier_final - (x.p_home_win - x.home_win) ** 2) < 1e-9)
check("Every graded game has a final score", gr.home_score.notna().all())

# 8) Bet builder: leg pricing from simulated scores, parlays, same-game correlation, sizing
import parlays, totals
h = np.array([24, 24, 17, 10, 31, 20, 27, 13, 24, 21]); a = np.array([17, 21, 17, 13, 10, 23, 20, 20, 14, 21])
gdist = parlays.GameDist("H", "A", np.stack([h, a]))
check("Moneyline chance counts wins and ties separately", gdist.prob("ml", "H", "H", None) == (0.5, 0.2))
check("Spread -3.5 = margin above 3.5", abs(gdist.prob("spread", "H", "H", -3.5)[0] - np.mean(h - a > 3.5)) < 1e-12)
check("Spread +3 pushes on a 3-point loss", gdist.prob("spread", "A", "A", 3.0) == (np.mean(a - h + 3 > 0), np.mean(a - h + 3 == 0)))
check("Game total over/under add up with pushes", abs(sum(gdist.prob("total", "", sd, 41.0)[0] for sd in ("Over", "Under"))
                                                     + gdist.prob("total", "", "Over", 41.0)[1] - 1) < 1e-12)
check("Team total uses that team's points", gdist.prob("team_total", "A", "Over", 19.5)[0] == np.mean(a > 19.5))
w, _ = gdist.mask("spread", "H", "H", -3.5); w2, _ = gdist.mask("team_total", "H", "Over", 22.5)
check("Same-game joint chance comes from the same simulations", abs(np.mean(w & w2) - np.mean((h - a > 3.5) & (h > 22.5))) < 1e-12)
games = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "home": ["A", "C", "E"], "away": ["B", "D", "F"], "kickoff": ""})
sims = {"g1": np.stack([np.r_[np.full(60, 24), np.full(40, 10)], np.full(100, 17)]),        # A wins 60%
        "g2": np.stack([np.r_[np.full(55, 24), np.full(45, 10)], np.full(100, 17)]),        # C wins 55%
        "g3": np.stack([np.r_[np.full(50, 24), np.full(50, 10)], np.full(100, 17)])}        # E wins 50%
gd = parlays.dists(games, sims)
q = pd.DataFrame({"game_id": ["g1", "g1", "g2", "g2", "g3", "g3"], "venue": "X", "market": "ml", "team": list("ABCDEF"),
                  "side": list("ABCDEF"), "line": np.nan, "dec": [1.8, 2.1, 2.0, 1.7, 1.9, 1.9]})
lg = parlays.legs(games, q, "X", gd)
check("Leg value is chance x payout", abs(lg.set_index("team").value["A"] - 0.6 * 1.8) < 1e-9)
pp = parlays.parlays(lg, sizes=(2,), kelly_frac=1.0)
check("Parlays use only +EV legs from different games", len(pp) == 1 and set(pp.labels[0]) == {"A moneyline", "C moneyline"})
check("Parlay odds and chance multiply", abs(pp.D[0] - 3.6) < 1e-9 and abs(pp.P[0] - 0.33) < 1e-9)
check("Parlay Kelly matches (PD-1)/(D-1)", abs(pp.kelly_f[0] - (0.33 * 3.6 - 1) / 2.6) < 1e-9)
check("Kelly with pushes: 50/50 at even money with pushes is zero", parlays.kelly(0.45, 2.0, 0.10) == 0)
sl = parlays.plan(pd.concat([parlays.singles(lg, 1.0), pp]), bankroll=1000, max_exposure=0.01)
check("Bet plan respects the weekly risk cap", sl.stake.sum() <= 10 + 1e-9)
check("American odds round-trip", parlays.dec_to_american(parlays.american_to_dec(-150)) == -150
      and parlays.dec_to_american(parlays.american_to_dec(250)) == 250)
qq = pd.DataFrame({"game_id": "g1", "venue": ["V1", "V1", "V2", "V2", "V3", "V3"], "market": "ml", "team": list("ABABAB"),
                   "side": list("ABABAB"), "line": np.nan, "dec": [1.91, 1.91, 1.80, 2.00, 2.00, 1.80]})
fv = parlays.no_vig(qq, games)
check("No-vig consensus removes the margin (median of venues)", abs(fv[("g1", "ml|A|A|")] - 0.5) < 1e-9)
check("No-vig needs 3 venues", parlays.no_vig(qq[qq.venue != "V3"], games) == {})

# 9) Points model and joint simulator
tp_rows = totals.team_rows(F[F.season == 2025].head(5))
check("Points model has one row per team per game", len(tp_rows) == 10)
hp, ap = model.scores_from(np.array([3, -7, 0, 10]), np.array([44.2, 37.0, 40.6, 9.0]))
check("Simulated scores keep the margin exactly", np.array_equal(hp - ap, [3, -7, 0, 10]))
check("Simulated scores are whole and never negative", np.all(hp >= 0) and np.all(ap >= 0) and np.all(hp % 1 == 0))
sm = model.simulate(3.0, np.full(10, 3.0), 0, 3.0, 44.5, pool, n=40000, return_samples=True)
check("At the market total, over and under are close to 50/50", abs(sm["p_over"] - sm["p_under"]) < 0.06)
check("Simulated scores give the same win chance as the margins", abs(np.mean(sm["samples"][0] > sm["samples"][1])
                                                                       + 0.5 * np.mean(sm["samples"][0] == sm["samples"][1]) - sm["p_home_win"]) < 1e-9)

print(f"\nAll {passed} checks passed.")

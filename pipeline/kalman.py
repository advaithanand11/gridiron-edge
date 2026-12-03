"""
kalman.py - state-space team ratings (Glickman & Stern, 1998 style), fit with a Kalman filter.

Idea: every team has a hidden "true strength" in points. We never see it directly; we only see
game margins, which are noisy. The Kalman filter keeps, for every team, a best guess (mean) and
how unsure we are (variance):
  * between weeks, strength can drift            -> variance grows by Q_WEEK
  * between seasons, strength regresses to 0     -> mean *= RHO, variance grows by Q_SEASON
  * after each game, both teams' guesses move toward the result, more when we were unsure
Every number recorded for a game is computed BEFORE that game is played (no look-ahead).
"""
import numpy as np, pandas as pd

DEFAULT = {"q_week": 1.0, "q_season": 12.0, "rho": 0.65, "hfa": 1.6, "sigma": 13.0, "prior_var": 30.0}


def run(games, q_week, q_season, rho, hfa, sigma, prior_var, cap=28):
    """games: sorted by kickoff. Returns arrays of pregame (home_mean, away_mean, home_var, away_var)."""
    mean, var, last_wk, season = {}, {}, {}, None
    out = np.zeros((len(games), 4))
    for i, r in enumerate(games.itertuples()):
        if r.season != season:                                   # offseason: regress + add uncertainty
            for t in mean:
                mean[t] *= rho
                var[t] = min(var[t] + q_season, prior_var)
            season = r.season
        for t in (r.home_team, r.away_team):
            if t not in mean:
                mean[t], var[t], last_wk[t] = 0.0, prior_var, r.wk_idx
            gap = max(0, r.wk_idx - last_wk[t])                  # weeks since this team last played
            var[t] = min(var[t] + q_week * min(gap, 3), prior_var)
            last_wk[t] = r.wk_idx
        h, a = r.home_team, r.away_team
        out[i] = mean[h], mean[a], var[h], var[a]
        if r.played == 1 and np.isfinite(r.home_margin):
            pred = mean[h] - mean[a] + (0 if r.neutral else hfa)
            y = float(np.clip(r.home_margin, -cap, cap))
            s = var[h] + var[a] + sigma ** 2                     # total uncertainty of this game's margin
            inn = y - pred                                       # surprise
            mean[h] += var[h] / s * inn
            mean[a] -= var[a] / s * inn
            var[h] -= var[h] ** 2 / s
            var[a] -= var[a] ** 2 / s
    return out


def add_features(games, params=None):
    p = {**DEFAULT, **(params or {})}
    g = games.sort_values("kickoff")
    o = run(g, **p)
    k = pd.DataFrame(o, index=g.index, columns=["home_kal", "away_kal", "home_kal_var", "away_kal_var"])
    games = games.join(k)
    games["diff_kalman"] = games.home_kal - games.away_kal
    games["kalman_unc"] = np.sqrt(games.home_kal_var + games.away_kal_var)
    return games


def one_step_error(games, params, seasons):
    """Mean absolute error of the pregame Kalman prediction vs the actual margin (lower = better)."""
    g = games.sort_values("kickoff")
    o = run(g, **params)
    pred = o[:, 0] - o[:, 1] + np.where(g.neutral == 1, 0, params["hfa"])
    m = (g.played == 1).values & g.season.isin(seasons).values & np.isfinite(g.home_margin.values)
    return float(np.mean(np.abs(pred[m] - g.home_margin.values[m])))


def tune(games, seasons=range(2017, 2023)):
    """Grid search on early seasons only. Returns best params and the full grid."""
    grid = []
    for q_week in [0.1, 0.25, 0.5, 1.0, 2.0]:
        for q_season in [2.0, 4.0, 6.0, 12.0]:
            for rho in [0.35, 0.5, 0.65, 0.8]:
                for hfa in [0.6, 1.2, 1.8, 2.4]:
                    p = {**DEFAULT, "q_week": q_week, "q_season": q_season, "rho": rho, "hfa": hfa}
                    grid.append({**p, "mae": one_step_error(games, p, seasons)})
    grid = pd.DataFrame(grid).sort_values("mae")
    best = grid.iloc[0].drop("mae").to_dict()
    return best, grid

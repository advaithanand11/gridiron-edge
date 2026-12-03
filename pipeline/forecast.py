"""
forecast.py - make the full forecast for one week, using only what was known before that week.

Used two ways:
  * live:     predict the upcoming week (40 bootstrap refits, 20,000 simulations per game)
  * backfill: re-create what the model WOULD have said for every past week of 2025-2026,
              training only on games played before that week, so the season tracker is honest.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import (Fundamental, load_config, fit_blend, blended_mean, OutcomePool, simulate,
                   evaluate_bets, margin_to_prob)
from totals import TeamPoints, blended_total

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LABELS = {"diff_power": "Recent point-margin rating", "elo_diff": "Elo rating", "diff_kalman": "State-space rating",
          "kalman_unc": "Rating uncertainty", "diff_qb": "Starting QB quality", "diff_qb_change": "QB change",
          "home_qb_exp": "Home QB experience", "away_qb_exp": "Away QB experience", "diff_epa": "EPA per play",
          "diff_n_epa": "EPA in close games", "diff_sr": "Success rate", "diff_n_sr": "Success rate (close games)",
          "diff_pass_epa": "Passing efficiency", "diff_rush_epa": "Rushing efficiency", "diff_early_epa": "Early-down efficiency",
          "diff_explosive": "Explosive plays", "diff_sack_rate": "Sack rate", "diff_proe": "Pass rate over expected",
          "diff_td_drive": "TDs per drive", "diff_score_drive": "Scores per drive", "diff_third_conv": "3rd-down conversion",
          "diff_rz_td_rate": "Red-zone TD rate", "diff_inj_skill": "Injuries: skill players", "diff_inj_ol": "Injuries: O-line",
          "diff_inj_dl": "Injuries: D-line", "diff_inj_lb": "Injuries: linebackers", "diff_inj_db": "Injuries: secondary",
          "diff_inj_starters_out": "Starters out", "home_inj_starters_out": "Home starters out",
          "away_inj_starters_out": "Away starters out", "home_field": "Home field", "rest_diff": "Rest advantage",
          "div_game": "Division game", "thursday": "Thursday game", "primetime": "Prime time", "dome": "Dome",
          "is_post": "Playoffs", "week": "Week of season"}
SKIP_DRIVERS = {"inj_report_available"}


def injuries(season, week, team):
    path = os.path.join(ROOT, "raw", "inj", f"inj_{season}.csv")
    if not os.path.exists(path):
        return [], None
    inj = pd.read_csv(path, low_memory=False, usecols=["season", "week", "team", "full_name", "position", "report_status"])
    inj["team"] = inj.team.replace({"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"})
    wk = week if (inj.week == week).any() else int(inj.week.max())
    x = inj[(inj.team == team) & (inj.week == wk) & inj.report_status.isin(["Out", "Doubtful", "Questionable"])]
    x = x.assign(o=x.report_status.map({"Out": 0, "Doubtful": 1, "Questionable": 2})).sort_values(["o", "position"])
    return [{"name": r.full_name, "pos": r.position, "status": r.report_status} for r in x.itertuples()][:14], int(wk)


def week_games(df, season, week, include_played):
    g = df[(df.season == season) & (df.week == week)]
    return g if include_played else g[g.played == 0]


def forecast_week(df, season, week, source="live", n_boot=40, n_sims=20000, blend=None, include_played=False,
                  markets=None, cfg=None, total_blend=None, keep_samples=False):
    """Return one dict per game with every number the app shows. keep_samples adds each game's simulated scores
    under "_samples" (a 2 x n array: home points, away points) for the parlay builder; drop it before saving."""
    cfg = cfg or load_config()
    games = week_games(df, season, week, include_played).copy()
    if games.empty:
        return []
    start = games.kickoff.min()
    past = df[(df.played == 1) & df.home_margin.notna() & (df.kickoff < start)]
    past = past[~((past.season == season) & (past.week == week))]          # nothing from this week
    model = Fundamental(cfg, n_boot=n_boot).fit(past)
    games["mu_f"], boot = model.predict(games)
    games["home_pts_model"], games["away_pts_model"] = TeamPoints().fit(past).predict(games)
    total_blend = total_blend or {"beta": 0.0}
    blend = blend or {"beta": 0.0, "beta_raw": float("nan"), "beta_se": 0.0}
    pool = OutcomePool(past)
    policy = {}
    pfile = os.path.join(ROOT, "data", "backtest_summary.json")
    if os.path.exists(pfile):
        policy = json.load(open(pfile)).get("policy", {})
    rows = []
    for i, r in enumerate(games.itertuples()):
        line = r.spread_line if np.isfinite(r.spread_line) else None
        mu = blended_mean(r.mu_f, line, blend)
        bmu = np.array([blended_mean(b, line, blend) for b in boot[:, i]])
        tline = float(r.total_line) if np.isfinite(r.total_line) else None
        total_model = float(r.home_pts_model + r.away_pts_model)
        total_final = float(blended_total(total_model, tline, total_blend))
        sims = simulate(mu, bmu, 0.0, line, r.total_line, pool, n=n_sims, total_center=total_final,
                        return_samples=keep_samples)
        lo, hi = np.percentile(boot[:, i], [10, 90]) if boot.shape[0] > 1 else (r.mu_f, r.mu_f)
        bets = evaluate_bets(r, sims) if line is not None else []
        best = max(bets, key=lambda b: b["ev"]) if bets else None
        live_types = [k for k, v in policy.items() if v.get("live")]
        signal = "BET" if best and best["kind"] in live_types and best["ev"] >= (policy[best["kind"]].get("ev_min") or 0) else "NO BET"
        pick = r.home_team if sims["p_home_win"] >= 0.5 else r.away_team
        contrib = model.ridge_contributions(games.iloc[i])
        drv = sorted(((k, v) for k, v in contrib.items() if k not in SKIP_DRIVERS), key=lambda kv: -abs(kv[1]))[:5]
        mk = (markets or {}).get((r.away_team, r.home_team), {})
        inj_a, wk_a = injuries(season, week, r.away_team) if source == "live" else ([], None)
        inj_h, _ = injuries(season, week, r.home_team) if source == "live" else ([], None)
        rows.append({
            "season": int(season), "week": int(week), "game_id": r.game_id, "source": source,
            "kickoff": str(r.kickoff), "gameday": r.gameday, "home": r.home_team, "away": r.away_team,
            "home_qb": r.home_qb_name, "away_qb": r.away_qb_name,
            "spread_line": line, "total_line": float(r.total_line) if np.isfinite(r.total_line) else None,
            "home_ml": float(r.home_moneyline) if np.isfinite(r.home_moneyline) else None,
            "away_ml": float(r.away_moneyline) if np.isfinite(r.away_moneyline) else None,
            "mkt_p_home": float(r.mkt_p_home) if np.isfinite(r.mkt_p_home) else None,
            "kalshi_p_home": mk.get("kalshi"), "poly_p_home": mk.get("polymarket"),
            "model_margin": float(r.mu_f), "model_lo": float(lo), "model_hi": float(hi),
            "model_p_home": float(margin_to_prob(r.mu_f, cfg["sigma"])),
            "final_margin": float(mu), "p_home_win": sims["p_home_win"],
            "p_home_win_lo": sims["p_home_win_lo"], "p_home_win_hi": sims["p_home_win_hi"],
            "p_home_cover": sims["p_home_cover"], "p_away_cover": sims["p_away_cover"], "p_push": sims["p_push"],
            "pick": pick, "pick_prob": float(max(sims["p_home_win"], 1 - sims["p_home_win"])),
            "model_pick": r.home_team if r.mu_f > 0 else r.away_team,
            "ats_lean": (r.home_team if r.mu_f > line else r.away_team) if line is not None else None,
            "edge_pts": float(r.mu_f - line) if line is not None else None,
            "best_bet": json.dumps(best) if best else None, "signal": signal, "beta": blend["beta"],
            "sim_score": f"{r.away_team} {sims['sim_away_pts']:.0f} - {r.home_team} {sims['sim_home_pts']:.0f}",
            "margin_p10": sims["sim_margin_p10"], "margin_p90": sims["sim_margin_p90"],
            "margin_hist": json.dumps(sims["margin_hist"]),
            "drivers": json.dumps([{"factor": LABELS.get(k, k), "pts": round(float(v), 2)} for k, v in drv]),
            "injuries": json.dumps({r.away_team: inj_a, r.home_team: inj_h, "report_week": wk_a}),
            "elo_home": float(r.home_elo), "elo_away": float(r.away_elo),
            "kal_home": float(r.home_kal), "kal_away": float(r.away_kal),
            "power_home": float(r.home_power) if np.isfinite(r.home_power) else None,
            "power_away": float(r.away_power) if np.isfinite(r.away_power) else None,
            "home_pts_model": float(r.home_pts_model), "away_pts_model": float(r.away_pts_model),
            "total_model": total_model, "final_total": total_final, "beta_total": float(total_blend["beta"]),
            "home_pts_proj": (total_final + float(mu)) / 2, "away_pts_proj": (total_final - float(mu)) / 2,
            "p_over": sims["p_over"], "p_under": sims["p_under"], "p_total_push": sims["p_total_push"],
        })
        if keep_samples:
            rows[-1]["_samples"] = sims["samples"]
    return rows

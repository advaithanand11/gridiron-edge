"""
totals.py - the points model: how many points each team scores.

The margin model (model.py) predicts home minus away. This one predicts each team's own points from its
offense against the opponent's defense, plus QB, injuries, rest, weather and venue. Two predictions per game
(home points, away points) give the game total and the team totals.

Same market-anchored idea as the margin model:
    final total = Vegas total + beta_total x (model total - Vegas total)
beta_total is learned only from earlier seasons' out-of-sample predictions, so if the model's disagreements
with the total don't show up in results, beta_total = 0 and the forecast simply uses the market total.

    python pipeline/totals.py        # walk-forward test 2018-now -> data/totals_games.parquet + totals_summary.json
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import RATED

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TOTALS_GAMES = os.path.join(ROOT, "data", "totals_games.parquet")
TOTALS_SUMMARY = os.path.join(ROOT, "data", "totals_summary.json")
SIDE_FEATURES = ([f"x_{s}" for s in RATED]
                 + ["qb_val", "qb_exp", "qb_change", "power", "opp_power", "inj_skill", "inj_ol", "inj_qb",
                    "opp_inj_dl", "opp_inj_lb", "opp_inj_db", "inj_report_available", "is_home", "rest", "opp_rest",
                    "dome", "wind", "cold", "div_game", "primetime", "thursday", "is_post", "week", "season_ppg"])
# Chosen on 2018-22 (this ridge + boosted-tree mix beat ridge alone: total MAE 10.99 vs 11.09); checked on 2023-now.
CFG = {"alpha": 300.0, "w_ridge": 0.7,
       "gbm": {"max_depth": 2, "learning_rate": 0.03, "max_iter": 150, "min_samples_leaf": 80, "l2_regularization": 1.0}}


def _num(s, default=np.nan):
    return pd.to_numeric(s, errors="coerce").fillna(default) if default is not None else pd.to_numeric(s, errors="coerce")


def team_rows(df):
    """Two rows per game: one for each team's offense. Target = that team's points (NaN if unplayed)."""
    out = []
    ppg = _season_ppg(df)
    for o, d in (("home", "away"), ("away", "home")):
        x = pd.DataFrame({"game_id": df.game_id.values, "side": o})
        for s in RATED:
            x[f"x_{s}"] = df[f"x_{s}_{o}_off_vs_{d}_def"].values
        x["qb_val"] = df[f"{o}_qb_val"].values
        x["qb_exp"] = df[f"{o}_qb_exp"].values
        x["qb_change"] = df[f"{o}_qb_change"].values
        x["power"] = df[f"{o}_power"].values
        x["opp_power"] = df[f"{d}_power"].values
        for c in ("skill", "ol", "qb"):
            x[f"inj_{c}"] = df[f"{o}_inj_{c}"].values
        for c in ("dl", "lb", "db"):
            x[f"opp_inj_{c}"] = df[f"{d}_inj_{c}"].values
        x["inj_report_available"] = df.inj_report_available.values
        x["is_home"] = (1.0 if o == "home" else 0.0) * (1 - df.neutral.fillna(0).values)
        x["rest"] = df[f"{o}_rest"].values
        x["opp_rest"] = df[f"{d}_rest"].values
        x["dome"] = df.dome.values
        x["wind"] = np.where(df.dome.values == 1, 0.0, _num(df.wind, 8.0).values)
        x["cold"] = np.where(df.dome.values == 1, 0.0, np.clip(40 - _num(df.temp, 60.0).values, 0, None))
        for c in ("div_game", "primetime", "thursday", "is_post", "week"):
            x[c] = df[c].values
        x["season_ppg"] = df.season.map(ppg).values
        x["points"] = df[f"{o}_score"].values if f"{o}_score" in df else np.nan
        out.append(x)
    return pd.concat(out, ignore_index=True)


def _season_ppg(df):
    """League scoring level known before each season: the previous season's points per team-game."""
    p = df[df.played == 1].groupby("season").game_total.mean() / 2
    return {s: float(p.get(s - 1, p.mean() if len(p) else 22.0)) for s in df.season.unique()}


class TeamPoints:
    def __init__(self, cfg=None):
        self.c = cfg or CFG

    def fit(self, df):
        r = team_rows(df[(df.played == 1)])
        r = r.dropna(subset=["points"])
        X, y = r[SIDE_FEATURES], r.points.clip(0, 55)
        self.ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=self.c["alpha"])).fit(X, y)
        self.gbm = HistGradientBoostingRegressor(random_state=0, **self.c["gbm"]).fit(X, y) if self.c["w_ridge"] < 1 else None
        return self

    def predict(self, df):
        """Returns (home_pts, away_pts) arrays aligned with df."""
        r = team_rows(df)
        X = r[SIDE_FEATURES]
        p = self.c["w_ridge"] * self.ridge.predict(X) + ((1 - self.c["w_ridge"]) * self.gbm.predict(X) if self.gbm else 0)
        n = len(df)
        return p[:n], p[n:]


def fit_total_blend(oos):
    """Regress (actual total - line) on (model total - line) over past out-of-sample games."""
    d = oos.dropna(subset=["total_model", "total_line", "game_total"])
    if len(d) < 50:
        return {"beta": 0.0, "beta_raw": float("nan"), "beta_se": float("nan"), "n": int(len(d))}
    x = (d.total_model - d.total_line).values
    y = (d.game_total - d.total_line).values
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    se = np.sqrt(np.diag(resid.var(ddof=2) * np.linalg.inv(X.T @ X)))
    return {"beta": float(np.clip(coef[1], 0, 1)), "beta_raw": float(coef[1]), "beta_se": float(se[1]), "n": int(len(d))}


def blended_total(total_model, line, blend):
    if line is None or not np.isfinite(line):
        return total_model
    return line + (blend or {"beta": 0.0})["beta"] * (total_model - line)


def load_blend():
    if not os.path.exists(TOTALS_GAMES):
        return {"beta": 0.0, "beta_raw": float("nan"), "beta_se": float("nan"), "n": 0}
    return fit_total_blend(pd.read_parquet(TOTALS_GAMES))


# --------------------------------------------------------------------- walk-forward test
def walk_forward(df, first_season=2018):
    """Refit before every week on games played before it, predict that week. No look-ahead."""
    rows = []
    for s in sorted(df[df.season >= first_season].season.unique()):
        for w in sorted(df[(df.season == s) & (df.played == 1)].week.unique()):
            g = df[(df.season == s) & (df.week == w) & (df.played == 1)]
            past = df[(df.played == 1) & (df.kickoff < g.kickoff.min())]
            m = TeamPoints().fit(past)
            hp, ap = m.predict(g)
            rows.append(pd.DataFrame({"game_id": g.game_id.values, "season": s, "week": w,
                                      "home_pts_model": hp, "away_pts_model": ap, "total_model": hp + ap,
                                      "total_line": g.total_line.values, "spread_line": g.spread_line.values,
                                      "game_total": g.game_total.values, "home_score": g.home_score.values,
                                      "away_score": g.away_score.values, "over_odds": g.over_odds.values,
                                      "under_odds": g.under_odds.values}))
        print(f"  totals walk-forward {s} done", flush=True)
    return pd.concat(rows, ignore_index=True)


def _dec(o):
    o = np.asarray(o, dtype=float)
    o = np.where(np.isfinite(o), o, -110.0)
    return np.where(o > 0, 1 + o / 100, 1 + 100 / np.abs(o))


def ou_rule(d, k, col="total_model"):
    """Bet over when the model is >= k points above the line, under when >= k below; -110 if odds missing."""
    x = d.dropna(subset=[col, "total_line", "game_total"])
    diff = x[col] - x.total_line
    over, under = diff >= k, diff <= -k
    res = []
    for mask, side in ((over, 1), (under, -1)):
        y = x[mask]
        win = (y.game_total - y.total_line) * side > 0
        push = y.game_total == y.total_line
        dec = _dec(y.over_odds if side == 1 else y.under_odds)
        res.append(pd.DataFrame({"win": win, "push": push, "profit": np.where(push, 0, np.where(win, dec - 1, -1.0))}))
    r = pd.concat(res)
    n = int(len(r))
    return {"k": k, "bets": n, "won": int(r.win.sum()), "lost": int((~r.win & ~r.push).sum()), "push": int(r.push.sum()),
            "roi": float(r.profit.sum() / n) if n else None}


def summarize(tg):
    out = {"periods": {}, "seasons": [], "rules": {}}
    for lab, (a, b) in {"2018-2022": (2018, 2022), "2023-now": (2023, 2100)}.items():
        x = tg[(tg.season >= a) & (tg.season <= b)].dropna(subset=["total_line", "game_total"])
        out["periods"][lab] = {"games": int(len(x)),
                               "mae_model": float((x.total_model - x.game_total).abs().mean()),
                               "mae_market": float((x.total_line - x.game_total).abs().mean()),
                               "team_mae_model": float(pd.concat([(x.home_pts_model - x.home_score).abs(),
                                                                  (x.away_pts_model - x.away_score).abs()]).mean()),
                               "team_mae_market": float(pd.concat([((x.total_line + x.spread_line) / 2 - x.home_score).abs(),
                                                                   ((x.total_line - x.spread_line) / 2 - x.away_score).abs()]).mean())}
        out["rules"][lab] = [ou_rule(x, k) for k in (1, 2, 3, 4, 5)]
    # walk-forward blend: each season's beta learned only from earlier seasons, then the blended O/U result
    finals = []
    for s in sorted(tg.season.unique()):
        prev = tg[tg.season < s]
        b = fit_total_blend(prev)
        x = tg[tg.season == s].copy()
        x["total_final"] = [blended_total(m, l, b) for m, l in zip(x.total_model, x.total_line)]
        finals.append(x)
        out["seasons"].append({"season": int(s), "beta": b["beta"], "beta_raw": b["beta_raw"], "n_prior": b["n"]})
    fin = pd.concat(finals)
    out["final_rule"] = [ou_rule(fin[fin.season >= 2020], k, "total_final") for k in (0.5, 1, 2)]
    out["blend_now"] = fit_total_blend(tg)
    return out


if __name__ == "__main__":
    f = pd.read_parquet(os.path.join(ROOT, "data", "features.parquet"))
    tg = walk_forward(f)
    tg.to_parquet(TOTALS_GAMES, index=False)
    s = summarize(tg)
    json.dump(s, open(TOTALS_SUMMARY, "w"), indent=1, default=float)
    print(json.dumps(s["periods"], indent=1))
    print("blend now:", s["blend_now"])
    for lab, rr in s["rules"].items():
        print(lab, [(r["k"], r["bets"], round(r["roi"] or 0, 3)) for r in rr])
    print("final (blended) O/U:", [(r["k"], r["bets"], round(r["roi"] or 0, 3)) for r in s["final_rule"]])

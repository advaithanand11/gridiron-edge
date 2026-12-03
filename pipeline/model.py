"""
model.py - the prediction engine.

 1. FUNDAMENTAL MODEL  - predicts the home team's margin from football data only (betting lines
    are never inputs): a weighted ensemble of Ridge regression + Gradient-Boosted trees, trained on
    opponent-adjusted EPA ratings, a state-space (Kalman) rating, power rating, Elo, QB value,
    injuries, rest and situational flags. Refit on bootstrap resamples -> a range, not just a number.

 2. MARKET BLEND - final margin = Vegas line + beta x (model - line). Beta is learned only from
    past seasons' out-of-sample predictions: how much of the model's disagreement with the line
    actually showed up in results. beta = 0 means "trust the market".

 3. MONTE CARLO - every game simulated 20,000 times from a key-number-weighted bell curve
    (Stern 1991): 3- and 7-point finishes happen as often as they really do. The curve is anchored
    so that, with no edge, each side covers 50% -> win %, cover %, push %, score ranges.

 4. BET MATH - expected value and Kelly stake for every moneyline and spread at the posted odds.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RATED = ["epa", "n_epa", "sr", "n_sr", "pass_epa", "rush_epa", "early_epa", "explosive",
         "sack_rate", "proe", "td_drive", "score_drive", "third_conv", "rz_td_rate"]
BASE_FEATURES = (["diff_power", "elo_diff", "diff_qb", "diff_qb_change", "home_qb_exp", "away_qb_exp"]
                 + [f"diff_{s}" for s in RATED]
                 + ["diff_inj_skill", "diff_inj_ol", "diff_inj_dl", "diff_inj_lb", "diff_inj_db",
                    "diff_inj_starters_out", "home_inj_starters_out", "away_inj_starters_out", "inj_report_available"]
                 + ["home_field", "rest_diff", "div_game", "thursday", "primetime", "dome", "is_post", "week"])
KALMAN_FEATURES = ["diff_kalman", "kalman_unc"]

DEFAULT_CONFIG = {"features": BASE_FEATURES + KALMAN_FEATURES, "ridge_alpha": 30.0, "w_ridge": 0.5,
                  "gbm": {"max_depth": 3, "learning_rate": 0.04, "max_iter": 250, "min_samples_leaf": 40,
                          "l2_regularization": 1.0},
                  "target_cap": 30, "sigma": 13.2, "rating_halflife": 10.0}
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "model_config.json")
N_SIMS = 20000
RNG = np.random.default_rng(7)


def load_config():
    """The settings chosen by experiments.py (falls back to defaults before the first run)."""
    if os.path.exists(CONFIG_PATH):
        return {**DEFAULT_CONFIG, **json.load(open(CONFIG_PATH))}
    return dict(DEFAULT_CONFIG)


# ------------------------------------------------------------------ layer 1: fundamentals
class Fundamental:
    """Weighted Ridge + GBM ensemble with optional bootstrap uncertainty."""

    def __init__(self, config=None, n_boot=25):
        self.c = config or load_config()
        self.n_boot = n_boot

    def _ridge(self):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=self.c["ridge_alpha"]))

    def _gbm(self, seed=0):
        return HistGradientBoostingRegressor(random_state=seed, **self.c["gbm"])

    def _fit_pair(self, X, y, seed=0):
        pair = []
        if self.c["w_ridge"] > 0: pair.append(self._ridge().fit(X, y))
        else: pair.append(None)
        if self.c["w_ridge"] < 1: pair.append(self._gbm(seed).fit(X, y))
        else: pair.append(None)
        return pair

    def _pred_pair(self, pair, X):
        w = self.c["w_ridge"]
        r = pair[0].predict(X) if pair[0] is not None else 0
        g = pair[1].predict(X) if pair[1] is not None else 0
        return w * r + (1 - w) * g

    def fit(self, df):
        X, y = df[self.c["features"]], df.home_margin.clip(-self.c["target_cap"], self.c["target_cap"])
        self.main = self._fit_pair(X, y)
        self.boot = []
        for b in range(self.n_boot):
            idx = RNG.integers(0, len(df), len(df))
            self.boot.append(self._fit_pair(X.iloc[idx], y.iloc[idx], seed=b + 1))
        return self

    def predict(self, df):
        X = df[self.c["features"]]
        mu = self._pred_pair(self.main, X)
        boot = np.array([self._pred_pair(p, X) for p in self.boot]) if self.boot else mu[None, :]
        return mu, boot

    def ridge_contributions(self, row):
        """Points each feature adds to the ridge part of the prediction (for 'why' explanations)."""
        rp = self.main[0]
        if rp is None:
            return {}
        imp, sc, rg = rp.named_steps["simpleimputer"], rp.named_steps["standardscaler"], rp.named_steps["ridge"]
        x = sc.transform(imp.transform(row[self.c["features"]].to_frame().T.astype(float)))[0]
        return dict(zip(self.c["features"], x * rg.coef_ * self.c["w_ridge"]))


def margin_to_prob(mu, sigma=13.2):
    """Quick win probability from an expected margin (normal approximation)."""
    return norm.cdf(np.asarray(mu) / sigma)


# ------------------------------------------------------------------ layer 2: market blend
def fit_blend(oos):
    """Regress (actual margin - line) on (model - line) over past out-of-sample games."""
    d = oos.dropna(subset=["mu_f", "spread_line", "home_margin"])
    x = (d.mu_f - d.spread_line).values
    y = (d.home_margin - d.spread_line).values
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    se = np.sqrt(np.diag(resid.var(ddof=2) * np.linalg.inv(X.T @ X)))
    return {"beta": float(np.clip(coef[1], 0, 1)), "beta_raw": float(coef[1]), "beta_se": float(se[1]),
            "n": int(len(d)), "intercept": float(coef[0])}


def blended_mean(mu_f, line, blend):
    if line is None or not np.isfinite(line):
        return mu_f
    return line + blend["beta"] * (mu_f - line)


# ------------------------------------------------------------------ layer 3: Monte Carlo
class OutcomePool:
    """Key-number-weighted margin distribution, anchored so a fair line splits covers 50/50."""
    K = np.arange(-80, 81)

    def __init__(self, hist):
        h = hist.dropna(subset=["spread_line", "home_margin", "total_line", "game_total"])
        self.sigma = float(np.clip((h.home_margin - h.spread_line).std(), 12, 15))
        absm = np.abs(h.home_margin.values).astype(int)
        emp = np.bincount(np.clip(absm, 0, 80), minlength=81).astype(float)
        emp /= emp.sum()
        pad = np.pad(emp, 3, mode="edge")
        smooth = np.array([(pad[i:i + 7].sum() - pad[i + 3]) / 6 for i in range(81)])
        w = np.where(smooth > 0, emp / np.maximum(smooth, 1e-9), 1.0)
        w[20:] = np.clip(w[20:], 0.5, 2.0); w[40:] = 1.0
        self.w = np.clip(w, 0.05, 4.0)
        self.wk = self.w[np.abs(self.K)]
        self.tres = (h.game_total - h.total_line).values
        self._anchor = {}

    def pmf(self, center):
        p = np.exp(-0.5 * ((self.K - center) / self.sigma) ** 2) * self.wk
        return p / p.sum()

    def anchor(self, line):
        key = round(float(line), 2)
        if key not in self._anchor:
            lo, hi = line - 6, line + 6
            for _ in range(40):
                mid = (lo + hi) / 2
                p = self.pmf(mid)
                if p[self.K > line].sum() > p[self.K < line].sum(): hi = mid
                else: lo = mid
            self._anchor[key] = (lo + hi) / 2
        return self._anchor[key]

    def sample(self, centers, line):
        eff = self.anchor(line) + (centers - line)
        grid = np.round(eff * 4) / 4
        out = np.empty(len(centers))
        for g in np.unique(grid):
            idx = np.where(grid == g)[0]
            cdf = np.cumsum(self.pmf(g))
            out[idx] = self.K[np.searchsorted(cdf, RNG.random(len(idx)) * cdf[-1])]
        return out, RNG.choice(self.tres, len(centers))


def scores_from(margins, totals):
    """Whole-number team scores with exactly the simulated margin and the nearest total of matching parity."""
    m = np.asarray(margins, dtype=float)
    t = m + 2 * np.round((np.asarray(totals, dtype=float) - m) / 2)
    t = np.maximum(t, np.abs(m))                     # nobody scores below zero
    return (t + m) / 2, (t - m) / 2


def simulate(mu, boot, sigma_extra, line, total_line, pool, n=N_SIMS, anchor_line=None, total_center=None,
             return_samples=False):
    """
    mu: expected home margin; boot: bootstrap expected margins (same scale as mu);
    line: Vegas home spread (scores covers); anchor_line: the spread treated as a 50/50 cover
    (defaults to the market line, else mu). total_center: expected game total (defaults to the Vegas total).
    Margins come from the key-number distribution; the total from historical misses around the Vegas total
    (margin and total misses are nearly uncorrelated, r = 0.02 since 2016), recentred on total_center.
    """
    has_line = line is not None and np.isfinite(line)
    has_total = total_line is not None and np.isfinite(total_line)
    a_line = anchor_line if anchor_line is not None else (line if has_line else mu)
    centers = RNG.choice(np.atleast_1d(boot), n) + (RNG.normal(0, sigma_extra, n) if sigma_extra > 0 else 0)
    margins, tres = pool.sample(centers, a_line)
    base = total_center if total_center is not None and np.isfinite(total_center) else (total_line if has_total else 44.0)
    home_pts, away_pts = scores_from(margins, base + tres)
    tot = home_pts + away_pts
    out = {
        "p_home_win": float(np.mean(margins > 0) + 0.5 * np.mean(margins == 0)),
        "p_tie": float(np.mean(margins == 0)),
        "p_home_cover": float(np.mean(margins > line)) if has_line else np.nan,
        "p_push": float(np.mean(margins == line)) if has_line else np.nan,
        "p_away_cover": float(np.mean(margins < line)) if has_line else np.nan,
        "sim_margin_p10": float(np.percentile(margins, 10)), "sim_margin_p50": float(np.median(margins)),
        "sim_margin_p90": float(np.percentile(margins, 90)),
        "sim_home_pts": float(np.median(home_pts)), "sim_away_pts": float(np.median(away_pts)),
        "p_over": float(np.mean(tot > total_line)) if has_total else np.nan,
        "p_under": float(np.mean(tot < total_line)) if has_total else np.nan,
        "p_total_push": float(np.mean(tot == total_line)) if has_total else np.nan,
    }
    if return_samples:
        out["samples"] = np.stack([home_pts, away_pts]).astype(np.uint8)
    pw = []
    for b in np.atleast_1d(boot)[:40]:
        m, _ = pool.sample(np.full(1500, b), a_line)
        pw.append(np.mean(m > 0) + 0.5 * np.mean(m == 0))
    out["p_home_win_lo"], out["p_home_win_hi"] = (float(x) for x in np.percentile(pw, [10, 90]))
    hist, _ = np.histogram(margins, bins=np.arange(-35.5, 36.5, 1))
    out["margin_hist"] = (hist / n).round(4).tolist()
    return out


# ------------------------------------------------------------------ layer 4: bet math
def american_to_decimal(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds > 0, 1 + odds / 100, 1 + 100 / np.abs(odds))


def bet_ev(p_win, p_push, odds):
    dec = american_to_decimal(odds)
    return p_win * (dec - 1) - (1 - p_win - p_push)


def kelly_fraction(p_win, p_push, odds):
    b = american_to_decimal(odds) - 1
    return np.maximum(0, (b * p_win - (1 - p_win - p_push)) / b)


def evaluate_bets(row, sims):
    """All four bets for one game -> list of dicts with EV and Kelly."""
    bets, tie = [], sims["p_tie"]
    if np.isfinite(row.home_moneyline) and np.isfinite(row.away_moneyline):
        bets.append(("ML", row.home_team, row.home_moneyline, sims["p_home_win"] - 0.5 * tie, tie))
        bets.append(("ML", row.away_team, row.away_moneyline, 1 - sims["p_home_win"] - 0.5 * tie, tie))
    if np.isfinite(row.spread_line):
        ho = row.home_spread_odds if np.isfinite(row.home_spread_odds) else -110
        ao = row.away_spread_odds if np.isfinite(row.away_spread_odds) else -110
        bets.append(("Spread", row.home_team, ho, sims["p_home_cover"], sims["p_push"]))
        bets.append(("Spread", row.away_team, ao, sims["p_away_cover"], sims["p_push"]))
    return [{"kind": k, "team": t, "odds": float(o), "p": float(p), "p_push": float(pp),
             "breakeven": float(1 / american_to_decimal(o)), "ev": float(bet_ev(p, pp, o)),
             "kelly": float(kelly_fraction(p, pp, o))} for k, t, o, p, pp in bets]

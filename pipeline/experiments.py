"""
experiments.py - every model improvement is tested the same honest way, then the winner is saved.

Protocol (walk-forward): for each season S from 2018 on, train on all seasons before S and predict
S. Settings are CHOSEN using 2018-2022 only, and REPORTED on 2023-2026, seasons the choice never saw.
Output: data/experiments.json (the before/after table) and data/model_config.json (chosen settings).
"""
import copy, itertools, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Fundamental, DEFAULT_CONFIG, BASE_FEATURES, KALMAN_FEATURES, fit_blend, margin_to_prob

SELECT, HOLDOUT = range(2018, 2023), range(2023, 2027)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def oos_predictions(df, cfg, seasons=range(2018, 2027)):
    played = df[(df.played == 1) & df.home_margin.notna()]
    out = []
    for s in seasons:
        tr, te = played[played.season < s], played[played.season == s].copy()
        if te.empty: continue
        te["mu_f"], _ = Fundamental(cfg, n_boot=0).fit(tr).predict(te)
        out.append(te[["game_id", "season", "week", "home_margin", "home_win", "spread_line", "mkt_p_home", "mu_f"]])
    return pd.concat(out)


def metrics(o, sigma):
    o = o.dropna(subset=["mu_f"])
    g = o[o.home_win != 0.5]
    p = margin_to_prob(g.mu_f, sigma)
    y = g.home_win.values
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    try:
        b = fit_blend(o)
    except np.linalg.LinAlgError:              # model equals the line exactly (beta = 0 blend)
        b = {"beta_raw": float("nan"), "beta_se": float("nan")}
    return {"games": int(len(o)), "mae": float(np.abs(o.mu_f - o.home_margin).mean()),
            "brier": float(np.mean((p - y) ** 2)), "logloss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "acc": float(np.mean((p > .5) == y)), "beta": b["beta_raw"], "beta_se": b["beta_se"],
            "vegas_mae": float(np.abs(o.spread_line - o.home_margin).mean()),
            "vegas_brier": float(np.mean((g.mkt_p_home - y) ** 2)), "vegas_acc": float(np.mean((g.mkt_p_home > .5) == y))}


def evaluate(name, df, cfg, note=""):
    t = time.time()
    o = oos_predictions(df, cfg)
    row = {"experiment": name, "note": note,
           "select": metrics(o[o.season.isin(SELECT)], cfg["sigma"]),
           "holdout": metrics(o[o.season.isin(HOLDOUT)], cfg["sigma"])}
    print(f"  {name:44} select MAE {row['select']['mae']:.3f} Brier {row['select']['brier']:.4f} | "
          f"holdout MAE {row['holdout']['mae']:.3f} Brier {row['holdout']['brier']:.4f} acc {row['holdout']['acc']:.1%}  ({time.time()-t:.0f}s)")
    return row, o


def best_sigma(o):
    """Calibration: choose the margin spread (sigma) that gives the best Brier on 2018-2022."""
    s = o[o.season.isin(SELECT) & (o.home_win != 0.5)]
    grid = np.arange(11.0, 16.01, 0.25)
    briers = [np.mean((margin_to_prob(s.mu_f, g) - s.home_win) ** 2) for g in grid]
    return float(grid[int(np.argmin(briers))])


def main():
    feats = {h: pd.read_parquet(f"{DATA}/features_hl{h}.parquet") for h in (6, 10, 16)}
    rows = []
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    print("1. Baseline (last month's model)")
    base = {**cfg, "features": BASE_FEATURES}
    r, _ = evaluate("Baseline: ridge + GBM, 37 features", feats[10], base, "model from earlier this season"); rows.append(r)

    print("2. Add state-space (Kalman) ratings")
    r, _ = evaluate("+ Kalman state-space ratings", feats[10], cfg, "Glickman & Stern style ratings"); rows.append(r)
    best_cfg, best_score = cfg, r["select"]["mae"]
    if r["select"]["mae"] > rows[0]["select"]["mae"]:
        best_cfg, best_score = base, rows[0]["select"]["mae"]

    print("3. Rating half-life")
    best_h = 10
    for h in (6, 16):
        c = {**best_cfg, "rating_halflife": float(h)}
        r, _ = evaluate(f"  half-life {h} weeks", feats[h], c, "how fast old games fade"); rows.append(r)
        if r["select"]["mae"] < best_score:
            best_cfg, best_score, best_h = c, r["select"]["mae"], h
    df = feats[best_h]

    print("4. Ridge strength (ridge alone)")
    alphas = {}
    for a in (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0):
        o = oos_predictions(df, {**best_cfg, "ridge_alpha": a, "w_ridge": 1.0}, seasons=SELECT)
        alphas[a] = float(np.abs(o.mu_f - o.home_margin).mean())
    best_alpha = min(alphas, key=alphas.get)
    print("   ", {k: round(v, 3) for k, v in alphas.items()}, "->", best_alpha)

    print("5. Gradient boosting settings (GBM alone)")
    gscore = {}
    for d, it, lr, leaf in itertools.product((2, 3), (150, 300), (0.03, 0.06), (40, 80)):
        g = {"max_depth": d, "learning_rate": lr, "max_iter": it, "min_samples_leaf": leaf, "l2_regularization": 1.0}
        o = oos_predictions(df, {**best_cfg, "gbm": g, "w_ridge": 0.0}, seasons=SELECT)
        gscore[json.dumps(g)] = float(np.abs(o.mu_f - o.home_margin).mean())
    best_gbm = json.loads(min(gscore, key=gscore.get))
    print("    best GBM", best_gbm, round(min(gscore.values()), 3))

    print("6. Ensemble weight")
    wsc = {}
    for w in (0.3, 0.5, 0.7, 0.85):
        o = oos_predictions(df, {**best_cfg, "ridge_alpha": best_alpha, "gbm": best_gbm, "w_ridge": w}, seasons=SELECT)
        wsc[w] = float(np.abs(o.mu_f - o.home_margin).mean())
    best_w = min(wsc, key=wsc.get)
    print("   ", {k: round(v, 3) for k, v in wsc.items()}, "->", best_w)
    tuned = {**best_cfg, "ridge_alpha": best_alpha, "gbm": best_gbm, "w_ridge": best_w}
    r, o = evaluate("+ tuned ridge, GBM and ensemble weight", df, tuned,
                    f"alpha {best_alpha:g}, GBM depth {best_gbm['max_depth']}/{best_gbm['max_iter']} trees, ridge weight {best_w}")
    rows.append(r)
    if r["select"]["mae"] > best_score:
        tuned = best_cfg
        _, o = evaluate("  (tuning rejected; keeping previous)", df, tuned)

    print("7. Probability calibration")
    sig = best_sigma(o)
    tuned = {**tuned, "sigma": sig}
    r, o = evaluate(f"+ calibrated probabilities (sigma {sig:g})", df, tuned, "spread of outcomes chosen on 2018-22"); rows.append(r)

    print("8. Market blend (final forecast)")
    fin = []
    for s in sorted(o.season.unique()):
        past = o[o.season < s]
        if past.season.nunique() < 2: continue
        b = fit_blend(past)
        cur = o[o.season == s].copy()
        cur["mu_f"] = cur.spread_line + b["beta"] * (cur.mu_f - cur.spread_line)
        fin.append(cur)
    fo = pd.concat(fin)
    rows.append({"experiment": "Final: market-anchored blend", "note": "Vegas line + beta x (model - line); beta learned from past seasons",
                 "select": metrics(fo[fo.season.isin(SELECT)], sig), "holdout": metrics(fo[fo.season.isin(HOLDOUT)], sig)})
    print(f"  final blend holdout MAE {rows[-1]['holdout']['mae']:.3f} Brier {rows[-1]['holdout']['brier']:.4f}")

    json.dump({"rows": rows, "select_seasons": [min(SELECT), max(SELECT)], "holdout_seasons": [min(HOLDOUT), max(HOLDOUT)],
               "alpha_grid": alphas, "gbm_grid": gscore, "weight_grid": wsc},
              open(f"{DATA}/experiments.json", "w"), indent=1)
    json.dump(tuned, open(f"{DATA}/model_config.json", "w"), indent=1)
    print("\nchosen config:", json.dumps({k: v for k, v in tuned.items() if k != "features"}))
    print(f"features: {len(tuned['features'])}")


if __name__ == "__main__":
    main()

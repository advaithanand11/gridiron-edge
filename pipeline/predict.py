"""
predict.py - the weekly run: record finished games, forecast the upcoming week, save it forever.

    python pipeline/predict.py              # next mostly-unplayed week
    python pipeline/predict.py --week 13    # a specific week
"""
import argparse, json, os, sys
from datetime import datetime
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import history
from forecast import forecast_week
from model import fit_blend, load_config
import numpy as np
import totals

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def target_week(df, season):
    frac = df[df.season == season].groupby("week").played.mean()
    open_weeks = frac[frac < 1.0]
    return int(open_weeks.index.min()) if len(open_weeks) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--week", type=int); ap.add_argument("--no-markets", action="store_true")
    a = ap.parse_args()
    df = pd.read_parquet(os.path.join(ROOT, "data", "features.parquet"))
    print("results recorded:", history.update_results(df))
    season = int(df.season.max())
    week = a.week or target_week(df, season)
    if week is None:
        sys.exit("No unplayed games left this season.")
    up = df[(df.season == season) & (df.week == week) & (df.played == 0)]
    print(f"forecasting {season} week {week}: {len(up)} unplayed games")

    markets, mstatus = {}, {"checked": "skipped"}
    if not a.no_markets:
        import markets as M
        markets, mstatus = M.fetch(zip(up.away_team, up.home_team))
        print("markets:", mstatus)

    bt = os.path.join(ROOT, "data", "backtest_games.parquet")
    blend = fit_blend(pd.read_parquet(bt)) if os.path.exists(bt) else None
    total_blend = totals.load_blend()
    rows = forecast_week(df, season, week, source="live", n_boot=40, n_sims=20000, blend=blend, markets=markets,
                         total_blend=total_blend, keep_samples=True)
    sims = {r["game_id"]: r.pop("_samples") for r in rows}
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    np.savez_compressed(os.path.join(ROOT, "data", "sims_current.npz"), **sims)     # simulated scores for the parlay builder
    history.save(rows, run_ts=run_ts)
    meta = {"season": season, "week": week, "run_ts": run_ts, "games": len(rows),
            "injury_report": bool(up.inj_report_available.max() == 1) if len(up) else False,
            "blend": blend, "total_blend": total_blend, "markets": mstatus, "config": {k: v for k, v in load_config().items() if k != "features"}}
    json.dump(meta, open(os.path.join(ROOT, "data", "meta.json"), "w"), indent=1, default=str)
    for r in rows:
        print(f"  {r['away']:>3} @ {r['home']:<3}  pick {r['pick']:<3} {r['pick_prob']:.0%}  model {r['model_margin']:+5.1f}  "
              f"vegas {r['spread_line'] if r['spread_line'] is not None else float('nan'):+5.1f}  {r['signal']}")


if __name__ == "__main__":
    main()

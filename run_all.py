"""
run_all.py - the whole weekly update in one command.

    python run_all.py              # download new games + injuries, rebuild ratings, forecast the week, save + grade
    python run_all.py --retune     # also re-tune the model (Kalman settings, experiments) and rerun the backtest (monthly)
    python run_all.py --no-markets # skip Kalshi / Polymarket / sportsbook prices
    python pipeline/markets.py     # refresh prices only (add --extras to force alternate lines + team totals)
    python run_all.py --week 13    # forecast a specific week

Then start the app:  streamlit run streamlit_app.py
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
retune = "--retune" in args
predict_args = [a for a in args if a not in ("--retune",)]


def step(name, cmd, env=None):
    t = time.time()
    print(f"\n=== {name} ===", flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT, env={**os.environ, **(env or {})})
    if r.returncode != 0:
        sys.exit(f"Step failed: {name}")
    print(f"({time.time() - t:.0f}s)")


step("Download data and build features", ["pipeline/build_data.py"])
if retune or not os.path.exists(os.path.join(ROOT, "data", "model_config.json")):
    step("Tune state-space ratings", ["-c", "import sys,json,pandas as pd; sys.path.insert(0,'pipeline'); import kalman; "
                                            "f=pd.read_parquet('data/features.parquet'); b,_=kalman.tune(f); "
                                            "json.dump(b, open('data/kalman_params.json','w'), indent=1); print(b)"])
    for h in ("6", "10", "16"):
        step(f"Build features with a {h}-week rating half-life", ["pipeline/build_data.py", "--offline"],
             env={"RATING_HALFLIFE": h, "FEATURES_OUT": f"data/features_hl{h}.parquet"})
    step("Model experiments (choose settings on 2018-22, check on 2023-26)", ["pipeline/experiments.py"])
    step("Rebuild features with the chosen settings", ["pipeline/build_data.py", "--offline"])
if retune or not os.path.exists(os.path.join(ROOT, "data", "backtest_summary.json")):
    step("Walk-forward backtest, 2020 to now", ["pipeline/backtest.py"])
if retune or not os.path.exists(os.path.join(ROOT, "data", "totals_games.parquet")):
    step("Points model walk-forward test (game totals and team totals), 2018 to now", ["pipeline/totals.py"])
if retune or not os.path.exists(os.path.join(ROOT, "data", "backtest_legs.parquet")):
    step("Price past closing moneylines, spreads and totals for the bet-builder replay", ["pipeline/parlays.py"])
if not os.path.exists(os.path.join(ROOT, "data", "history.db")):
    step("Re-create 2025-2026 weekly forecasts for the season tracker", ["pipeline/history.py", "--backfill"])
step("Forecast the week, save it, grade finished games", ["pipeline/predict.py"] + predict_args)
print("\nDone. Start the app with:  streamlit run streamlit_app.py")

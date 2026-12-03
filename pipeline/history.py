"""
history.py - the permanent record. Every forecast ever made is saved (never overwritten), final
scores are recorded when games end, and every pick is graded. This is what lets the app show any
past week and the whole season, instead of losing each week when the next one starts.

Tables in data/history.db:
  predictions  one row per game per run (run_ts = when the forecast was made)
  results      final score + closing line per game
"""
import json, os, sqlite3, sys, time
from datetime import datetime, timedelta
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB = os.path.join(ROOT, "data", "history.db")


def connect():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS results (
        game_id TEXT PRIMARY KEY, season INT, week INT, home TEXT, away TEXT, home_score REAL, away_score REAL,
        home_margin REAL, closing_spread REAL, closing_p_home REAL, updated TEXT)""")
    return con


def save(rows, run_ts=None):
    """Append a batch of forecasts (list of dicts from forecast.forecast_week)."""
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    df.insert(0, "run_ts", run_ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    with connect() as con:
        cols = [r[1] for r in con.execute("PRAGMA table_info(predictions)")]
        if cols:                                                    # add any new columns from newer versions
            for c in df.columns:
                if c not in cols:
                    con.execute(f'ALTER TABLE predictions ADD COLUMN "{c}"')
        df.to_sql("predictions", con, if_exists="append", index=False)
    return len(df)


def update_results(features):
    """Record final scores and closing lines for every finished game."""
    p = features[features.played == 1]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with connect() as con:
        con.executemany("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        [(r.game_id, int(r.season), int(r.week), r.home_team, r.away_team, float(r.home_score),
                          float(r.away_score), float(r.home_margin),
                          float(r.spread_line) if np.isfinite(r.spread_line) else None,
                          float(r.mkt_p_home) if np.isfinite(r.mkt_p_home) else None, now) for r in p.itertuples()])
    return len(p)


def predictions(latest_only=True):
    """All saved forecasts; by default only the most recent pregame forecast for each game."""
    if not os.path.exists(DB):
        return pd.DataFrame()
    with connect() as con:
        try:
            df = pd.read_sql("SELECT * FROM predictions", con)
        except Exception:
            return pd.DataFrame()
    for c in ("kalshi_p_home", "poly_p_home"):              # first saved while empty, so SQLite typed them TEXT
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if latest_only and len(df):
        df = df[df.run_ts <= df.kickoff.str.slice(0, 19)] if (df.source == "live").any() else df
        df = df.sort_values("run_ts").groupby("game_id").tail(1)
    return df


def graded():
    """Latest pregame forecast per game joined with its result, with every grade computed."""
    pr = predictions()
    if pr.empty:
        return pr
    with connect() as con:
        res = pd.read_sql("SELECT * FROM results", con)
    g = pr.merge(res[["game_id", "home_score", "away_score", "home_margin", "closing_spread", "closing_p_home"]],
                 on="game_id", how="inner")
    if g.empty:
        return g
    hw = np.where(g.home_margin > 0, 1.0, np.where(g.home_margin < 0, 0.0, 0.5))
    g["home_win"] = hw
    winner = np.where(g.home_margin > 0, g.home, np.where(g.home_margin < 0, g.away, "TIE"))
    g["winner"] = winner
    g["pick_correct"] = (g.pick == winner).astype(float)
    g["model_correct"] = (g.model_pick == winner).astype(float)
    g["vegas_correct"] = ((g.mkt_p_home >= 0.5) == (hw == 1)).astype(float)
    for c, col in [("final", "p_home_win"), ("model", "model_p_home"), ("vegas", "mkt_p_home"),
                   ("kalshi", "kalshi_p_home"), ("poly", "poly_p_home")]:
        if col in g:
            p = pd.to_numeric(g[col], errors="coerce")
            g[f"brier_{c}"] = (p - hw) ** 2
    tie = g.home_margin == 0
    for c in ["pick_correct", "model_correct", "vegas_correct"]:
        g.loc[tie, c] = np.nan
    line = pd.to_numeric(g.spread_line, errors="coerce")
    home_cover = np.where(g.home_margin > line, 1, np.where(g.home_margin < line, 0, np.nan))
    lean_home = g.ats_lean == g.home
    g["ats_result"] = np.where(np.isnan(home_cover), "push", np.where((home_cover == 1) == lean_home, "win", "loss"))
    g.loc[line.isna(), "ats_result"] = None
    # closing line value: did the line move toward the model's lean after the forecast? (live runs only)
    g["clv_pts"] = np.where(g.source == "live", np.where(lean_home, g.closing_spread - line, line - g.closing_spread), np.nan)
    return g.sort_values(["season", "week", "kickoff"])


def weekly_summary(g):
    if g.empty:
        return g
    w = g.groupby(["season", "week"]).agg(
        games=("game_id", "size"), pick_acc=("pick_correct", "mean"), model_acc=("model_correct", "mean"),
        vegas_acc=("vegas_correct", "mean"), brier_final=("brier_final", "mean"), brier_model=("brier_model", "mean"),
        brier_vegas=("brier_vegas", "mean"),
        ats_w=("ats_result", lambda s: (s == "win").sum()), ats_l=("ats_result", lambda s: (s == "loss").sum()),
        source=("source", lambda s: "live" if (s == "live").any() else "backfill")).reset_index()
    return w


def backfill(features, seasons, n_boot=10, n_sims=6000):
    """Re-create the forecast the model would have made before every past week (no look-ahead)."""
    from forecast import forecast_week
    blends = {}
    bfile = os.path.join(ROOT, "data", "backtest_summary.json")
    if os.path.exists(bfile):
        blends = {int(k): v for k, v in json.load(open(bfile)).get("blends", {}).items()}
    with connect() as con:
        try:
            con.execute("DELETE FROM predictions WHERE source = 'backfill'")
        except sqlite3.OperationalError:
            pass
    n = 0
    for s in seasons:
        weeks = sorted(features[(features.season == s) & (features.played == 1)].week.unique())
        for w in weeks:
            t = time.time()
            rows = forecast_week(features, s, int(w), source="backfill", n_boot=n_boot, n_sims=n_sims,
                                 blend=blends.get(s), include_played=True)
            rows = [r for r in rows if features.loc[features.game_id == r["game_id"], "played"].iloc[0] == 1]
            first = pd.Timestamp(min(r["kickoff"] for r in rows))
            n += save(rows, run_ts=(first - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"))
            print(f"  backfilled {s} week {w}: {len(rows)} games ({time.time()-t:.0f}s)")
    return n


if __name__ == "__main__":
    f = pd.read_parquet(os.path.join(ROOT, "data", "features.parquet"))
    print("results recorded:", update_results(f))
    if "--backfill" in sys.argv:
        print("backfilled rows:", backfill(f, [2025, 2026]))
    g = graded()
    print(weekly_summary(g).tail(10).to_string(index=False))

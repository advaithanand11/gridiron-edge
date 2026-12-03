"""practice.py - play-money betting: bet options from the Vegas odds, a small SQLite wallet, and settlement.

Every player starts with START dollars of play money. Bets are stored in data/practice.db (not committed to git), keyed
by the player's name, so a player gets the same wallet back by typing the same name. Live bets settle automatically
once the game's final score is in the data; past-week ("replay") bets settle the moment they are placed.
"""
import os, sqlite3
from datetime import datetime
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB = os.path.join(ROOT, "data", "practice.db")
START = 1000.0
DEFAULT_JUICE = -110.0
COLS = ["id", "player", "placed", "mode", "season", "week", "game_id", "game", "kickoff", "market", "selection", "line",
        "odds", "label", "stake", "status", "profit"]


def _con():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS bets (
        id INTEGER PRIMARY KEY AUTOINCREMENT, player TEXT, placed TEXT, mode TEXT, season INT, week INT, game_id TEXT,
        game TEXT, kickoff TEXT, market TEXT, selection TEXT, line REAL, odds REAL, label TEXT, stake REAL,
        status TEXT, profit REAL)""")
    return con


# ------------------------------------------------------------------ odds math
def decimal(american):
    a = float(american)
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def payout(stake, american):
    """Total returned if the bet wins (stake + profit)."""
    return stake * decimal(american)


def spread_txt(x):
    return "pk" if abs(x) < 0.05 else f"{x:+g}".replace("-", "−")


def options(row):
    """Every bet offered on one game, from a features row (Vegas consensus odds). spread_line is the home margin Vegas
    expects: 3.5 means home favored by 3.5, so the home bet is home −3.5 and the away bet is away +3.5."""
    h, a = row["home_team"], row["away_team"]
    out = []
    ok = lambda v: v is not None and not pd.isna(v)
    if ok(row.get("home_moneyline")) and ok(row.get("away_moneyline")):
        out += [dict(market="ml", selection=a, line=None, odds=float(row["away_moneyline"]), label=f"{a} to win"),
                dict(market="ml", selection=h, line=None, odds=float(row["home_moneyline"]), label=f"{h} to win")]
    s = row.get("spread_line")
    if ok(s):
        ao = row.get("away_spread_odds"); ho = row.get("home_spread_odds")
        out += [dict(market="spread", selection=a, line=float(s), odds=float(ao) if ok(ao) else DEFAULT_JUICE,
                     label=f"{a} {spread_txt(s)}"),
                dict(market="spread", selection=h, line=float(s), odds=float(ho) if ok(ho) else DEFAULT_JUICE,
                     label=f"{h} {spread_txt(-s)}")]
    tl = row.get("total_line")
    if ok(tl):
        oo, uo = row.get("over_odds"), row.get("under_odds")
        out += [dict(market="total", selection="Over", line=float(tl), odds=float(oo) if ok(oo) else DEFAULT_JUICE,
                     label=f"Over {tl:g}"),
                dict(market="total", selection="Under", line=float(tl), odds=float(uo) if ok(uo) else DEFAULT_JUICE,
                     label=f"Under {tl:g}")]
    return out


def outcome(market, selection, line, home, home_score, away_score):
    """'won', 'lost' or 'push' for one bet given the final score."""
    m = home_score - away_score
    if market == "ml":
        x = m if selection == home else -m
    elif market == "spread":
        x = (m - line) if selection == home else (line - m)
    else:
        x = (home_score + away_score - line) * (1 if selection == "Over" else -1)
    return "won" if x > 0 else "lost" if x < 0 else "push"


def profit(status, stake, american):
    return stake * (decimal(american) - 1) if status == "won" else -stake if status == "lost" else 0.0


# ------------------------------------------------------------------ wallet
def place(player, bets):
    """bets: list of dicts with COLS (minus id/player/placed). Returns how many were saved."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _con() as con:
        con.executemany(
            "INSERT INTO bets (player, placed, mode, season, week, game_id, game, kickoff, market, selection, line, odds, label, "
            "stake, status, profit) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(player, now, b["mode"], int(b["season"]), int(b["week"]), b["game_id"], b["game"], str(b["kickoff"]), b["market"],
              b["selection"], b["line"], float(b["odds"]), b["label"], float(b["stake"]), b.get("status", "open"),
              float(b.get("profit", 0.0))) for b in bets])
    return len(bets)


def history(player):
    with _con() as con:
        return pd.read_sql("SELECT * FROM bets WHERE player = ? ORDER BY id", con, params=(player,))


def reset(player):
    with _con() as con:
        con.execute("DELETE FROM bets WHERE player = ?", (player,))


def settle_open(features):
    """Settle every open live bet whose game is final. Returns how many were settled."""
    with _con() as con:
        op = pd.read_sql("SELECT id, game_id, market, selection, line, odds, stake FROM bets WHERE status = 'open'", con)
        if op.empty:
            return 0
        f = features[(features.played == 1)].set_index("game_id")
        upd = []
        for r in op.itertuples():
            if r.game_id not in f.index:
                continue
            g = f.loc[r.game_id]
            st = outcome(r.market, r.selection, r.line, g.home_team, float(g.home_score), float(g.away_score))
            upd.append((st, profit(st, r.stake, r.odds), int(r.id)))
        con.executemany("UPDATE bets SET status = ?, profit = ? WHERE id = ?", upd)
    return len(upd)


def wallet(h):
    """Summary numbers for one player's history."""
    settled = h[h.status != "open"] if len(h) else h
    open_ = h[h.status == "open"] if len(h) else h
    won = int((settled.status == "won").sum()) if len(h) else 0
    lost = int((settled.status == "lost").sum()) if len(h) else 0
    pushed = int((settled.status == "push").sum()) if len(h) else 0
    prof = float(settled.profit.sum()) if len(h) else 0.0
    at_risk = float(open_.stake.sum()) if len(h) else 0.0
    staked = float(settled.stake.sum()) if len(h) else 0.0
    return {"balance": START + prof - at_risk, "profit": prof, "at_risk": at_risk, "open": int(len(open_)),
            "won": won, "lost": lost, "push": pushed, "roi": prof / staked if staked else np.nan}

"""
kalshi_threshold.py - "Bet $10 on every team Kalshi prices above X% right before kickoff."
Which X would have made the most money? Uses Kalshi's real NFL game markets (2025 season onward).

Run on your own computer (Kalshi's public market data needs no account or key):
    pip3 install pandas numpy requests
    python3 kalshi_threshold.py                       # price 5 minutes before kickoff
    python3 kalshi_threshold.py --minutes-before 60   # price 1 hour before kickoff

Outputs: kalshi_bets.csv (every game), kalshi_thresholds.csv (profit by threshold), printed summary.
"""
import argparse, json, os, re, sys, time
from datetime import datetime, timezone
import numpy as np, pandas as pd, requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
STAKE = 10.0
FEE_RATE = 0.07            # Kalshi taker fee = 0.07 x contracts x P x (1-P), rounded up to the cent
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "raw", "kalshi_cache")
S = requests.Session()

ALIAS = {"ARI": "ARI", "ATL": "ATL", "BAL": "BAL", "BUF": "BUF", "CAR": "CAR", "CHI": "CHI", "CIN": "CIN", "CLE": "CLE",
         "DAL": "DAL", "DEN": "DEN", "DET": "DET", "GB": "GB", "HOU": "HOU", "IND": "IND", "JAX": "JAX", "JAC": "JAX",
         "KC": "KC", "LV": "LV", "LAC": "LAC", "LA": "LA", "LAR": "LA", "MIA": "MIA", "MIN": "MIN", "NE": "NE", "NO": "NO",
         "NYG": "NYG", "NYJ": "NYJ", "PHI": "PHI", "PIT": "PIT", "SF": "SF", "SEA": "SEA", "TB": "TB", "TEN": "TEN",
         "WAS": "WAS", "WSH": "WAS"}
NAMES = {"arizona": "ARI", "cardinals": "ARI", "atlanta": "ATL", "falcons": "ATL", "baltimore": "BAL", "ravens": "BAL",
         "buffalo": "BUF", "bills": "BUF", "carolina": "CAR", "panthers": "CAR", "chicago": "CHI", "bears": "CHI",
         "cincinnati": "CIN", "bengals": "CIN", "cleveland": "CLE", "browns": "CLE", "dallas": "DAL", "cowboys": "DAL",
         "denver": "DEN", "broncos": "DEN", "detroit": "DET", "lions": "DET", "green bay": "GB", "packers": "GB",
         "houston": "HOU", "texans": "HOU", "indianapolis": "IND", "colts": "IND", "jacksonville": "JAX", "jaguars": "JAX",
         "kansas city": "KC", "chiefs": "KC", "las vegas": "LV", "raiders": "LV", "chargers": "LAC", "los angeles c": "LAC",
         "rams": "LA", "los angeles r": "LA", "miami": "MIA", "dolphins": "MIA", "minnesota": "MIN", "vikings": "MIN",
         "new england": "NE", "patriots": "NE", "new orleans": "NO", "saints": "NO", "giants": "NYG", "new york g": "NYG",
         "jets": "NYJ", "new york j": "NYJ", "philadelphia": "PHI", "eagles": "PHI", "pittsburgh": "PIT", "steelers": "PIT",
         "san francisco": "SF", "49ers": "SF", "seattle": "SEA", "seahawks": "SEA", "tampa bay": "TB", "buccaneers": "TB",
         "tennessee": "TEN", "titans": "TEN", "washington": "WAS", "commanders": "WAS"}


def get(path, params=None, cache_key=None):
    """GET with retries, rate-limit backoff and an on-disk cache for finished (settled) data."""
    if cache_key:
        f = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9_.-]", "_", cache_key) + ".json")
        if os.path.exists(f):
            return json.load(open(f))
    for attempt in range(6):
        r = S.get(BASE + path, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(1.5 * (attempt + 1)); continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        if cache_key:
            os.makedirs(CACHE, exist_ok=True); json.dump(data, open(f, "w"))
        time.sleep(0.08)
        return data
    raise RuntimeError(f"Kalshi kept rate-limiting {path}")


def all_markets(series):
    """Settled game markets from both the live and the historical (older) endpoints."""
    out = {}
    for path, extra in [("/markets", {"status": "settled"}), ("/historical/markets", {})]:
        cursor = ""
        while True:
            params = {"series_ticker": series, "limit": 1000, **extra}
            if cursor: params["cursor"] = cursor
            try:
                d = get(path, params)
            except requests.HTTPError as e:
                print(f"  note: {path} not available ({e}); continuing"); break
            if not d: break
            for m in d.get("markets", []):
                out[m["ticker"]] = m
            cursor = d.get("cursor") or ""
            if not cursor: break
    return list(out.values())


def candles(series, ticker, start, end):
    params = {"start_ts": start, "end_ts": end, "period_interval": 1}
    d = get(f"/series/{series}/markets/{ticker}/candlesticks", params, cache_key=f"c_{ticker}_{start}_{end}")
    if not d or not d.get("candlesticks"):
        d = get(f"/historical/markets/{ticker}/candlesticks", params, cache_key=f"h_{ticker}_{start}_{end}")
    return (d or {}).get("candlesticks", [])


def num(x):
    try:
        v = float(x)
        return v if 0 < v < 1 else None
    except (TypeError, ValueError):
        return None


def price_before(cs, ts):
    """Last 1-minute candle that ended at or before ts -> (ask, mid). Ask = what you'd actually pay."""
    cs = [c for c in cs if c.get("end_period_ts", 0) <= ts]
    for c in reversed(cs):
        ask = num((c.get("yes_ask") or {}).get("close_dollars"))
        bid = num((c.get("yes_bid") or {}).get("close_dollars"))
        last = num((c.get("price") or {}).get("close_dollars"))
        if ask and bid:
            return ask, (ask + bid) / 2
        if last:
            return ask or last, last
    return None, None


def team_of(m):
    suf = m["ticker"].rsplit("-", 1)[-1].upper()
    if suf in ALIAS:
        return ALIAS[suf]
    name = (m.get("yes_sub_title") or "").lower()
    for k in sorted(NAMES, key=len, reverse=True):
        if k in name:
            return NAMES[k]
    return None


def event_date(event_ticker):
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", event_ticker)
    if not m: return None
    return datetime.strptime(f"20{m.group(1)}{m.group(2).title()}{m.group(3)}", "%Y%b%d").date()


def load_games():
    g = pd.read_csv(GAMES_URL)
    g = g[(g.season >= 2025) & g.home_score.notna()].copy()
    fix = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    g["home_team"], g["away_team"] = g.home_team.replace(fix), g.away_team.replace(fix)
    k = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    g["kick_ts"] = (k.astype("int64") // 10**9).astype(int)
    g["date"] = pd.to_datetime(g.gameday).dt.date
    return g


def build(series, minutes_before):
    games = load_games()
    print(f"nflverse: {len(games)} finished games since 2025")
    mk = all_markets(series)
    print(f"Kalshi: {len(mk)} settled markets in series {series}")
    if not mk:
        sys.exit("No markets found. Check the series ticker with --series (try listing /series?category=Sports).")
    by_event = {}
    for m in mk:
        by_event.setdefault(m["event_ticker"], []).append(m)
    rows, skipped = [], 0
    for i, (ev, ms) in enumerate(by_event.items()):
        teams = {team_of(m): m for m in ms if team_of(m)}
        d = event_date(ev)
        if len(teams) != 2 or not d:
            skipped += 1; continue
        a, b = list(teams)
        cand = games[games.apply(lambda r: {r.home_team, r.away_team} == {a, b} and abs((r.date - d).days) <= 1, axis=1)]
        if len(cand) != 1:
            skipped += 1; continue
        gm = cand.iloc[0]
        t = int(gm.kick_ts) - 60 * minutes_before
        px = {}
        for team, m in teams.items():
            cs = candles(series, m["ticker"], t - 6 * 3600, t)
            px[team] = price_before(cs, t)
        if any(v[0] is None for v in px.values()):
            skipped += 1; continue
        fav = max(px, key=lambda k: px[k][1])
        ask, mid = px[fav]
        won = teams[fav].get("result") == "yes"
        margin = (gm.home_score - gm.away_score) * (1 if fav == gm.home_team else -1)
        n = STAKE / ask
        fee = np.ceil(FEE_RATE * n * ask * (1 - ask) * 100) / 100
        profit = n * (1 - ask) - fee if won else -STAKE - fee
        rows.append({"season": int(gm.season), "week": int(gm.week), "date": str(gm.date), "game": f"{gm.away_team} @ {gm.home_team}",
                     "favorite": fav, "kalshi_prob": round(mid, 4), "price_paid": round(ask, 4), "fee": fee,
                     "won": int(won), "score_check": "ok" if (margin > 0) == won else "MISMATCH", "profit": round(profit, 2)})
        if (i + 1) % 25 == 0:
            print(f"  priced {len(rows)} games...")
    print(f"matched {len(rows)} games, skipped {skipped} events (missing prices or not a regular NFL game)")
    return pd.DataFrame(rows)


def sweep(b):
    out = []
    for t in np.round(np.arange(0.50, 0.951, 0.01), 2):
        x = b[b.kalshi_prob > t]
        out.append({"threshold": t, "bets": len(x), "win_rate": x.won.mean() if len(x) else np.nan,
                    "avg_price": x.price_paid.mean() if len(x) else np.nan,
                    "profit": round(x.profit.sum(), 2), "roi": x.profit.sum() / (STAKE * len(x)) if len(x) else np.nan})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="KXNFLGAME")
    ap.add_argument("--minutes-before", type=int, default=5)
    a = ap.parse_args()
    bets = build(a.series, a.minutes_before)
    bets.to_csv(os.path.join(ROOT, "data", "kalshi_bets.csv"), index=False)
    if (bets.score_check == "MISMATCH").any():
        print("WARNING: some Kalshi results disagree with final scores; see kalshi_bets.csv")
    for label, sub in [("All seasons", bets)] + [(str(s), bets[bets.season == s]) for s in sorted(bets.season.unique())]:
        s = sweep(sub)
        best = s.loc[s.profit.idxmax()]
        print(f"\n=== {label}: {len(sub)} games ===  best: above {best.threshold:.0%} -> {int(best.bets)} bets, "
              f"${best.profit:+.2f} (ROI {best.roi:+.1%})")
        v = s[s.threshold.isin([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9])]
        print(v.assign(win_rate=v.win_rate.map("{:.1%}".format), avg_price=v.avg_price.map("{:.2f}".format),
                       roi=v.roi.map("{:+.1%}".format)).to_string(index=False))
    seasons = sorted(bets.season.unique())
    if len(seasons) >= 2:
        pick = sweep(bets[bets.season == seasons[0]])
        pick = pick[pick.bets >= 20]
        t = pick.loc[pick.profit.idxmax(), "threshold"]
        test = bets[(bets.season > seasons[0]) & (bets.kalshi_prob > t)]
        print(f"\nHONEST CHECK: best threshold in {seasons[0]} was {t:.0%}. Used on later games: {len(test)} bets, "
              f"${test.profit.sum():+.2f} (ROI {test.profit.sum()/(STAKE*max(1,len(test))):+.1%})")
    sweep(bets).to_csv(os.path.join(ROOT, "data", "kalshi_thresholds.csv"), index=False)
    print("\nSaved data/kalshi_bets.csv and data/kalshi_thresholds.csv (the app picks these up)")

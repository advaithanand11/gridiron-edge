"""
markets.py - live prices from Kalshi, Polymarket and sportsbooks (sportsbooks need ODDS_API_KEY).

Gives each upcoming game a Kalshi and a Polymarket win probability for the home team, runs the arbitrage
scan, and saves every price for every game-level market (moneyline, spread, total, team total, including
alternate lines) to data/platform_odds.csv for the parlay builder. Needs a normal internet connection; if a
site can't be reached the rest of the pipeline still runs and the app says so.

    python pipeline/markets.py             # refresh prices for the current week without re-forecasting
    python pipeline/markets.py --extras    # also force alternate lines + team totals (about 4 requests per game)
"""
import json, os, sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arb_scanner as A
import odds_api

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLUMNS = ["venue", "away", "home", "market", "team", "side", "line", "dec", "note", "checked"]


def _pairs(quotes):
    """{(team, opp): ask}."""
    return {(q["team"], q["opp"]): q["price"] for q in quotes}


def _game(teams, games):
    a, b = teams
    if (a, b) in games: return a, b
    if (b, a) in games: return b, a
    return None


def fetch(games, extras="auto"):
    """games: iterable of (away, home). Returns {(away, home): {"kalshi": p_home, "polymarket": p_home}}, status."""
    import pandas as pd
    out, status, every, rows = {}, {}, [], []
    games = list(games)
    gset = set(games)
    for name, fn in [("kalshi", A.kalshi_quotes), ("polymarket", A.polymarket_quotes)]:
        try:
            q = fn()
            status[name] = f"{len(q)} prices" if q else "no prices (site unreachable or no open games)"
        except Exception as e:                       # site unreachable -> keep going
            q, status[name] = [], f"unavailable ({type(e).__name__})"
        every += q
        d = _pairs(q)
        for away, home in games:
            h, a = d.get((home, away)), d.get((away, home))
            if h and a:
                out.setdefault((away, home), {})[name] = round(h / (h + a), 4)   # remove the overround
        for x in q:
            g = _game((x["team"], x["opp"]), gset)
            if g:
                rows.append({"venue": x["venue"], "away": g[0], "home": g[1], "market": "ml", "team": x["team"],
                             "side": x["team"], "line": None, "dec": 1 / x["cost"], "note": x["note"]})
    try:
        kl = A.kalshi_line_quotes()
        for x in kl:
            g = _game(x["teams"], gset)
            if g:
                rows.append({**{k: v for k, v in x.items() if k != "teams"}, "away": g[0], "home": g[1]})
        status["kalshi_lines"] = f"{len(kl)} spread/total prices"
    except Exception as e:
        status["kalshi_lines"] = f"unavailable ({type(e).__name__})"
    try:
        sb, status["sportsbooks"] = odds_api.all_quotes(games, extras)
        sb = [x for x in sb if (x["away"], x["home"]) in gset]
        rows += sb
        for x in sb:                                 # moneylines also feed the arbitrage scan
            if x["market"] == "ml":
                every.append({"team": x["team"], "opp": x["home"] if x["team"] == x["away"] else x["away"],
                              "venue": x["venue"], "price": x["note"], "cost": 1 / x["dec"], "note": x["note"]})
    except Exception as e:
        status["sportsbooks"] = f"unavailable ({type(e).__name__}: {e})"
    if rows:
        q = pd.DataFrame(rows)
        q["checked"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        q = q.sort_values("dec", ascending=False).drop_duplicates(["venue", "away", "home", "market", "team", "side", "line"])
        q[COLUMNS].to_csv(os.path.join(ROOT, "data", "platform_odds.csv"), index=False)
    try:
        arbs, _ = A.find_arbs(every, 100)
        if len(arbs):
            arbs.to_csv(os.path.join(ROOT, "data", "arb_scan.csv"), index=False)
        status["arbitrage"] = f"{int((arbs.edge > 0).sum()) if len(arbs) else 0} found in {len(arbs)} games"
    except Exception as e:
        status["arbitrage"] = f"unavailable ({type(e).__name__})"
    status["checked"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    json.dump(status, open(os.path.join(ROOT, "data", "markets_status.json"), "w"), indent=1)
    return out, status


if __name__ == "__main__":
    import pandas as pd
    f = pd.read_parquet(os.path.join(ROOT, "data", "features.parquet"))
    m = json.load(open(os.path.join(ROOT, "data", "meta.json")))
    up = f[(f.season == m["season"]) & (f.week == m["week"]) & (f.played == 0)]
    _, st = fetch(zip(up.away_team, up.home_team), extras="always" if "--extras" in sys.argv else "auto")
    print(json.dumps(st, indent=1))

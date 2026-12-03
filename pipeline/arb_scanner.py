"""
arb_scanner.py - find NFL moneyline arbitrage across Kalshi, Polymarket and sportsbooks.

Arbitrage = buy Team A at one venue and Team B at another so that you profit whoever wins.
For each side we compute the all-in "cost to win $1" (price + fees). If the cheapest
cost for Team A + the cheapest cost for Team B is below $1.00, the gap is locked-in profit.

Run on your own computer (these sites are reachable from a normal internet connection):
    pip3 install requests pandas
    python3 arb_scanner.py                    # Kalshi + Polymarket
    ODDS_API_KEY=yourkey python3 arb_scanner.py  # + ~40 US sportsbooks (free key at the-odds-api.com)
    python3 arb_scanner.py --bankroll 200     # size the two bets for a $200 total outlay

Only use venues that are legal where you live.
"""
import argparse, os, sys, time
import pandas as pd, requests

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
ODDS = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"
KALSHI_FEE = 0.07          # taker fee per contract = 0.07 x P x (1-P)
POLY_FEE = 0.0             # set if your Polymarket account charges a taker fee on sports
NEAR_ARB = 0.01            # also list games within 1 cent of an arb (watchlist)

TEAMS = {"ARI": ["arizona", "cardinals"], "ATL": ["atlanta", "falcons"], "BAL": ["baltimore", "ravens"],
         "BUF": ["buffalo", "bills"], "CAR": ["carolina", "panthers"], "CHI": ["chicago", "bears"],
         "CIN": ["cincinnati", "bengals"], "CLE": ["cleveland", "browns"], "DAL": ["dallas", "cowboys"],
         "DEN": ["denver", "broncos"], "DET": ["detroit", "lions"], "GB": ["green bay", "packers"],
         "HOU": ["houston", "texans"], "IND": ["indianapolis", "colts"], "JAX": ["jacksonville", "jaguars"],
         "KC": ["kansas city", "chiefs"], "LV": ["las vegas", "raiders"], "LAC": ["chargers", "los angeles c"],
         "LA": ["rams", "los angeles r"], "MIA": ["miami", "dolphins"], "MIN": ["minnesota", "vikings"],
         "NE": ["new england", "patriots"], "NO": ["new orleans", "saints"], "NYG": ["giants", "new york g"],
         "NYJ": ["jets", "new york j"], "PHI": ["philadelphia", "eagles"], "PIT": ["pittsburgh", "steelers"],
         "SF": ["san francisco", "49ers"], "SEA": ["seattle", "seahawks"], "TB": ["tampa bay", "buccaneers"],
         "TEN": ["tennessee", "titans"], "WAS": ["washington", "commanders"]}
CODES = {"JAC": "JAX", "WSH": "WAS", "LAR": "LA", **{k: k for k in TEAMS}}


def team(text):
    t = str(text or "").strip()
    if t.upper() in CODES:
        return CODES[t.upper()]
    low = t.lower()
    for abbr, keys in TEAMS.items():
        if any(k in low for k in keys):
            return abbr
    return None


def http(url, params=None):
    for i in range(4):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(2 * (i + 1)); continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            err = e; time.sleep(1)
    print(f"  ! {url}: {err}")
    return None


def dec_to_cost(dec):                       # sportsbook decimal odds -> cost to win $1 payout
    return 1 / dec


def american_to_dec(a):
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


# --------------------------------------------------------------------- venues
def kalshi_quotes():
    """Open NFL game markets: one market per team, YES pays $1 if that team wins."""
    out, cursor = [], ""
    while True:
        p = {"series_ticker": "KXNFLGAME", "status": "open", "limit": 1000}
        if cursor: p["cursor"] = cursor
        d = http(f"{KALSHI}/markets", p)
        if not d: break
        for m in d.get("markets", []):
            t = team(m["ticker"].rsplit("-", 1)[-1]) or team(m.get("yes_sub_title"))
            ask = float(m.get("yes_ask_dollars") or 0)
            if t and 0 < ask < 1:
                fee = KALSHI_FEE * ask * (1 - ask)
                out.append({"event": m["event_ticker"], "team": t, "venue": "Kalshi", "price": ask, "cost": ask + fee,
                            "note": f"YES ask {ask:.2f} + fee {fee:.3f}"})
        cursor = d.get("cursor") or ""
        if not cursor: break
    # pair the two team markets of each event
    ev = {}
    for q in out:
        ev.setdefault(q["event"], []).append(q)
    res = []
    for e, qs in ev.items():
        if len(qs) == 2:
            a, b = qs
            for q, opp in ((a, b), (b, a)):
                res.append({**q, "opp": opp["team"]})
    return res


def _kalshi_teams(event_ticker):
    """'KXNFLSPREAD-26DEC06HOUPIT' -> ('HOU', 'PIT') (order as listed; matched to home/away later)."""
    code = event_ticker.split("-", 1)[-1][7:]
    for i in (2, 3):
        a, b = code[:i], code[i:]
        if a in CODES and b in CODES:
            return CODES[a], CODES[b]
    return None


def kalshi_line_quotes():
    """Kalshi spread, game-total and team-total ladders. Each market's YES and NO are two opposite bets."""
    out = []
    for series, kind in (("KXNFLSPREAD", "spread"), ("KXNFLTOTAL", "total"), ("KXNFLTEAMTOTAL", "team_total")):
        cursor = ""
        while True:
            p = {"series_ticker": series, "status": "open", "limit": 1000}
            if cursor: p["cursor"] = cursor
            d = http(f"{KALSHI}/markets", p)
            if not d: break
            for m in d.get("markets", []):
                teams = _kalshi_teams(m.get("event_ticker", ""))
                strike = m.get("floor_strike")
                if not teams or strike is None:
                    continue
                suffix = "".join(ch for ch in m["ticker"].rsplit("-", 1)[-1] if ch.isalpha())
                tm = CODES.get(suffix)
                for leg, ask in (("yes", m.get("yes_ask_dollars")), ("no", m.get("no_ask_dollars"))):
                    ask = float(ask or 0)
                    if not 0 < ask < 1:
                        continue
                    cost = ask + KALSHI_FEE * ask * (1 - ask)
                    if kind == "spread":
                        if tm not in teams: continue
                        other = teams[1] if tm == teams[0] else teams[0]
                        team, side, line = (tm, tm, -float(strike)) if leg == "yes" else (other, other, float(strike))
                    elif kind == "total":
                        team, side, line = "", "Over" if leg == "yes" else "Under", float(strike)
                    else:
                        if tm not in teams: continue
                        team, side, line = tm, "Over" if leg == "yes" else "Under", float(strike)
                    out.append({"venue": "Kalshi", "teams": teams, "market": kind, "team": team, "side": side,
                                "line": line, "dec": 1 / cost, "note": f"{leg.upper()} ask {ask:.2f} + fee"})
            cursor = d.get("cursor") or ""
            if not cursor: break
    return out


def polymarket_quotes():
    """Polymarket NFL game markets: one market with two outcome tokens (one per team)."""
    import json as _json
    res, offset = [], 0
    while True:
        evs = http(f"{GAMMA}/events", {"tag_slug": "nfl", "closed": "false", "active": "true", "limit": 100, "offset": offset})
        if not evs: break
        for e in evs:
            for m in e.get("markets", []):
                outs = m.get("outcomes"); toks = m.get("clobTokenIds")
                outs = _json.loads(outs) if isinstance(outs, str) else outs or []
                toks = _json.loads(toks) if isinstance(toks, str) else toks or []
                teams = [team(o) for o in outs]
                if len(outs) != 2 or len(toks) != 2 or None in teams or teams[0] == teams[1]:
                    continue
                q = (m.get("question") or "").lower()
                if any(w in q for w in ("spread", "o/u", "over", "under", "half", "quarter", "points", "yards")):
                    continue
                asks = []
                for tok in toks:
                    book = http(f"{CLOB}/book", {"token_id": tok}) or {}
                    a = [float(x["price"]) for x in book.get("asks", []) if float(x.get("size", 0)) > 0]
                    asks.append(min(a) if a else None)
                for i in (0, 1):
                    if asks[i]:
                        res.append({"team": teams[i], "opp": teams[1 - i], "venue": "Polymarket", "price": asks[i],
                                    "cost": asks[i] * (1 + POLY_FEE), "note": f"best ask {asks[i]:.3f}"})
        if len(evs) < 100: break
        offset += 100
    return res


def sportsbook_quotes():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        print("  (no ODDS_API_KEY set: skipping sportsbooks)")
        return []
    d = http(ODDS, {"apiKey": key, "regions": "us,us2", "markets": "h2h", "oddsFormat": "american"}) or []
    res = []
    for ev in d:
        h, a = team(ev.get("home_team")), team(ev.get("away_team"))
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk.get("key") != "h2h": continue
                for o in mk.get("outcomes", []):
                    t = team(o["name"])
                    if t in (h, a):
                        dec = american_to_dec(o["price"])
                        res.append({"team": t, "opp": a if t == h else h, "venue": bk["title"], "price": o["price"],
                                    "cost": dec_to_cost(dec), "note": f"{o['price']:+d}"})
    return res


# --------------------------------------------------------------------- arbitrage math
def find_arbs(quotes, bankroll):
    """For each game, best (cheapest) cost on each side across venues -> arb if sum < 1."""
    df = pd.DataFrame(quotes)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df["game"] = df.apply(lambda r: " vs ".join(sorted([r.team, r.opp])), axis=1)
    best = df.sort_values("cost").groupby(["game", "team"]).head(1)
    rows = []
    for g, x in best.groupby("game"):
        if len(x) != 2: continue
        a, b = x.iloc[0], x.iloc[1]
        total = a.cost + b.cost
        # stake each side in proportion to its cost so both outcomes pay the same amount
        payout = bankroll / total
        rows.append({"game": g, "total_cost": round(total, 4), "edge": round(1 - total, 4),
                     "profit_on_bankroll": round(payout - bankroll, 2),
                     "leg1": f"{a.team} @ {a.venue} ({a.note})", "stake1": round(payout * a.cost, 2),
                     "leg2": f"{b.team} @ {b.venue} ({b.note})", "stake2": round(payout * b.cost, 2),
                     "guaranteed_payout": round(payout, 2), "venues": df[df.game == g].venue.nunique()})
    out = pd.DataFrame(rows).sort_values("total_cost")
    return out, df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bankroll", type=float, default=100)
    a = ap.parse_args()
    q = []
    for name, fn in [("Kalshi", kalshi_quotes), ("Polymarket", polymarket_quotes), ("Sportsbooks", sportsbook_quotes)]:
        got = fn(); print(f"{name}: {len(got)} quotes"); q += got
    arbs, allq = find_arbs(q, a.bankroll)
    if arbs.empty:
        sys.exit("No games found on two or more venues.")
    allq.to_csv("all_quotes.csv", index=False); arbs.to_csv("arb_scan.csv", index=False)
    live = arbs[arbs.edge > 0]
    near = arbs[(arbs.edge <= 0) & (arbs.edge > -NEAR_ARB)]
    print(f"\n{len(arbs)} games compared. Arbitrage found: {len(live)}. Within 1 cent: {len(near)}.")
    if len(live):
        print("\nLOCKED-IN PROFIT (place both legs fast; prices move):")
        print(live[["game", "edge", "leg1", "stake1", "leg2", "stake2", "guaranteed_payout", "profit_on_bankroll"]].to_string(index=False))
    print("\nTightest markets (total cost to win $1 on both sides; under 1.000 = arbitrage):")
    print(arbs.head(10)[["game", "total_cost", "leg1", "leg2"]].to_string(index=False))
    print("\nSaved arb_scan.csv and all_quotes.csv")

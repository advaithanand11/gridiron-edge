"""
parlays.py - bet builder for every game-level market: moneyline, spread, game total and team totals,
including alternate lines. No player props.

Where the probabilities come from
  model      every game is simulated 20,000 times as a pair of scores (home points, away points). Any leg is
             priced off that: moneyline = P(team scores more), TB -3.5 = P(TB margin > 3.5), over 44.5 =
             P(total > 44.5), TB over 23.5 = P(TB points > 23.5). Pushes are counted (stake back).
             Because both scores come from one simulation, legs from the SAME game keep their correlation
             (a favourite covering and its team total going over tend to happen together).
  market     the no-vig consensus: each book's two-way price with the margin removed, median across books.
             Finds books that are out of line with everybody else (line shopping).

The maths
  leg value      p_win x d + p_push  per $1 staked (d = decimal odds). Above $1.00 = positive expected value.
  parlay         standard parlays take one leg per game, so legs are independent: expected return multiplies.
  same-game      a same-game parlay's true chance comes from the joint simulation. Books quote their own SGP
                 price, so the app shows the fair odds and the minimum price worth taking.
  Kelly          f* = (p(d-1) - (1-p-push)) / (d-1); we bet a fraction of it and cap total weekly risk.
  ranking        expected log growth of the bankroll, so long shots with a thin edge don't crowd out solid bets.

    python pipeline/parlays.py      # builds data/backtest_legs.parquet (closing ML/spread/total legs 2020-now)
"""
import itertools, math, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BACKTEST_LEGS = os.path.join(ROOT, "data", "backtest_legs.parquet")
MARKETS = {"ml": "Moneyline", "spread": "Spread", "total": "Game total", "team_total": "Team total"}
MAX_CANDIDATES = 18          # legs considered for cross-game parlays (bounds the combinatorics)
MAX_PER_GAME = 3             # of which at most this many from one game
LIFT_NEAR = 1.15             # same-game legs this close to independent are usually priced near the multiplied odds
LEG_COLS = ["leg_id", "game_id", "game", "kickoff", "home", "away", "market", "team", "side", "line", "venue", "dec",
            "p", "p_push", "value", "ev", "label"]


# --------------------------------------------------------------------- odds helpers
def american_to_dec(a):
    a = float(a)
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def dec_to_american(d):
    if d is None or not np.isfinite(d) or d <= 1:
        return None
    return int(round((d - 1) * 100)) if d >= 2 else int(round(-100 / (d - 1)))


def fmt_american(d):
    a = dec_to_american(d)
    return "—" if a is None else f"{a:+d}"


def fmt_line(x):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+g}"


def label(market, team, side, line, home, away):
    if market == "ml":
        return f"{team} moneyline"
    if market == "spread":
        return f"{team} {fmt_line(line)}"
    if market == "total":
        return f"{side} {line:g} ({away} at {home})"
    return f"{team} {side.lower()} {line:g} pts"


# --------------------------------------------------------------------- score distributions
class GameDist:
    """One game's simulated scores, with fast lookups for any single leg and joint masks for same-game parlays."""

    def __init__(self, home, away, samples):
        self.home, self.away = home, away
        self.h, self.a = samples[0].astype(np.int16), samples[1].astype(np.int16)
        self.n = len(self.h)
        self._sorted = {"diff": np.sort(self.h - self.a), "total": np.sort(self.h + self.a),
                        "hpts": np.sort(self.h), "apts": np.sort(self.a)}

    def _gt_eq(self, key, x, sign=1):
        s = self._sorted[key]
        if sign == -1:                                           # P(-X > x) = P(X < -x)
            lo, hi = np.searchsorted(s, -x, "left"), np.searchsorted(s, -x, "right")
            return lo / self.n, (hi - lo) / self.n
        lo, hi = np.searchsorted(s, x, "left"), np.searchsorted(s, x, "right")
        return 1 - hi / self.n, (hi - lo) / self.n

    def prob(self, market, team, side, line):
        """(p_win, p_push) for one leg."""
        line = 0.0 if market == "ml" else float(line)
        if market in ("ml", "spread"):                           # team margin + line > 0  <=>  margin > -line
            return self._gt_eq("diff", -line, 1 if team == self.home else -1)
        key = "total" if market == "total" else ("hpts" if team == self.home else "apts")
        gt, eq = self._gt_eq(key, line)
        return (gt, eq) if side == "Over" else (1 - gt - eq, eq)

    def mask(self, market, team, side, line):
        """(win, push) boolean arrays over the simulations."""
        line = 0.0 if market == "ml" else float(line)
        if market in ("ml", "spread"):
            d = (self.h - self.a) if team == self.home else (self.a - self.h)
            x = d + line
            return x > 0, x == 0
        x = self.h + self.a if market == "total" else (self.h if team == self.home else self.a)
        return ((x > line) if side == "Over" else (x < line)), x == line


def dists(games, sims):
    """{game_id: GameDist} for games with simulations."""
    out = {}
    for g in games.itertuples():
        if g.game_id in sims:
            out[g.game_id] = GameDist(g.home, g.away, sims[g.game_id])
    return out


# --------------------------------------------------------------------- legs
def _key(market, team, side, line):
    ln = "" if market == "ml" or line is None or not np.isfinite(line) else f"{round(float(line), 1) + 0.0:g}"
    return f"{market}|{team}|{side}|{ln}"


def _opposite(market, team, side, line, home, away):
    if market in ("ml", "spread"):
        other = away if team == home else home
        return _key(market, other, other, -line if market == "spread" else None)
    return _key(market, team, "Under" if side == "Over" else "Over", line)


def no_vig(quotes, games, min_venues=3):
    """
    Fair probability per (game_id, leg key): each venue's two-way pair with the margin removed, median across venues.
    Only bets priced two-way by at least `min_venues` platforms get a fair price: deep alternate lines with one or two
    books behind them are too noisy, and margin removal overstates long shots.
    """
    gi = games.set_index("game_id")
    q = quotes[quotes.game_id.isin(gi.index)].copy()
    if q.empty:
        return {}
    q["key"] = [_key(m, t, s, l) for m, t, s, l in zip(q.market, q.team, q.side, q.line)]
    q["okey"] = [_opposite(m, t, s, l, gi.home[g], gi.away[g]) for g, m, t, s, l in zip(q.game_id, q.market, q.team, q.side, q.line)]
    q["imp"] = 1 / q.dec
    pair = q.merge(q[["game_id", "venue", "key", "imp"]].rename(columns={"key": "okey", "imp": "imp_opp"}),
                   on=["game_id", "venue", "okey"])
    pair["fair"] = pair.imp / (pair.imp + pair.imp_opp)
    agg = pair.groupby(["game_id", "key"]).fair.agg(["median", "size"])
    return agg[agg["size"] >= min_venues]["median"].to_dict()


def legs(games, quotes, venue, gd=None, prob="model", markets=None, fair=None):
    """
    games:  one row per game: game_id, home, away, kickoff
    quotes: one row per price: game_id, venue, market, team, side, line, dec (payout per $1 after fees)
    gd:     {game_id: GameDist} (model probabilities); fair: no_vig() output (market probabilities)
    Returns one row per bet offered at this venue, best value first.
    """
    q = quotes[quotes.venue == venue]
    if markets:
        q = q[q.market.isin(markets)]
    gi = games.set_index("game_id")
    rows = []
    for r in q.itertuples():
        if r.game_id not in gi.index or not np.isfinite(r.dec) or r.dec <= 1:
            continue
        g = gi.loc[r.game_id]
        line = None if r.market == "ml" else float(r.line)
        if prob == "market":
            p, pp = (fair or {}).get((r.game_id, _key(r.market, r.team, r.side, line)), np.nan), 0.0
        else:
            if gd is None or r.game_id not in gd:
                continue
            p, pp = gd[r.game_id].prob(r.market, r.team, r.side, line)
        if not np.isfinite(p) or p <= 0:
            continue
        rows.append({"game_id": r.game_id, "game": f"{g.away} at {g.home}", "kickoff": g.kickoff, "home": g.home,
                     "away": g.away, "market": r.market, "team": r.team if isinstance(r.team, str) else "",
                     "side": r.side, "line": line, "venue": venue, "dec": float(r.dec), "p": float(p), "p_push": float(pp)})
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=LEG_COLS)
    d = d.sort_values("dec", ascending=False).drop_duplicates(["game_id", "market", "team", "side", "line"])
    d["value"] = d.p * d.dec + d.p_push
    d["ev"] = d.value - 1
    d["label"] = [label(m, t, s, l, h, a) for m, t, s, l, h, a in zip(d.market, d.team, d.side, d.line, d.home, d.away)]
    d["leg_id"] = [f"{g}|{_key(m, t, s, l)}" for g, m, t, s, l in zip(d.game_id, d.market, d.team, d.side, d.line)]
    return d.sort_values("ev", ascending=False).reset_index(drop=True)[LEG_COLS]


# --------------------------------------------------------------------- sizing
def kelly(p, d, push=0.0):
    """Kelly fraction for a bet that wins (returns d), pushes (stake back) or loses."""
    if d <= 1:
        return 0.0
    return max(0.0, (p * (d - 1) - (1 - p - push)) / (d - 1))


def growth(p, d, f, push=0.0):
    if f <= 0:
        return 0.0
    if f >= 1:
        return -math.inf
    return p * math.log(1 + f * (d - 1)) + (1 - p - push) * math.log(1 - f)


# --------------------------------------------------------------------- bets
def singles(lg, kelly_frac=0.25, min_p=0.0):
    """Every leg as a straight bet."""
    lg = lg[lg.p >= min_p]
    if lg.empty:
        return pd.DataFrame()
    rows = []
    for r in lg.itertuples():
        f = kelly_frac * kelly(r.p, r.dec, r.p_push)
        rows.append({"kind": "Single", "legs": 1, "leg_ids": (r.leg_id,), "games": (r.game_id,), "labels": (r.label,),
                     "P": r.p, "push": r.p_push, "D": r.dec, "ev": r.value - 1, "kelly_f": f,
                     "growth": growth(r.p, r.dec, f, r.p_push)})
    return pd.DataFrame(rows).sort_values(["growth", "ev"], ascending=False).reset_index(drop=True)


def parlays(lg, sizes=(2, 3, 4), kelly_frac=0.25, positive_only=True, min_p=0.0):
    """Standard parlays: one leg per game, legs independent. Pushes are treated as losses (conservative)."""
    c = lg[lg.p >= min_p]
    c = c[c.ev > 0] if positive_only else c
    if c.empty:
        return pd.DataFrame()
    c = c.assign(g=[growth(p, d, kelly(p, d, pp), pp) for p, d, pp in zip(c.p, c.dec, c.p_push)])
    c = c.sort_values(["g", "ev"], ascending=False).groupby("game_id").head(MAX_PER_GAME).head(MAX_CANDIDATES)
    c = c.reset_index(drop=True)
    p, dec, gid, lid, lab = c.p.values, c.dec.values, list(c.game_id), list(c.leg_id), list(c.label)
    rows = []
    for k in sizes:
        for idx in itertools.combinations(range(len(c)), k):
            if len({gid[i] for i in idx}) < k:
                continue
            P, D = float(np.prod(p[list(idx)])), float(np.prod(dec[list(idx)]))
            f = kelly_frac * kelly(P, D)
            rows.append({"kind": f"{k}-leg parlay", "legs": k, "leg_ids": tuple(lid[i] for i in idx),
                         "games": tuple(gid[i] for i in idx), "labels": tuple(lab[i] for i in idx), "P": P, "push": 0.0,
                         "D": D, "ev": P * D - 1, "kelly_f": f, "growth": growth(P, D, f)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["growth", "ev"], ascending=False).reset_index(drop=True)


def same_game(lg, gd, sizes=(2, 3), top=8, min_p=0.15, edge=0.0):
    """
    Same-game parlay ideas from one venue's legs. Chance comes from the joint simulation (correlation included).
    'fair' = the price at which the bet breaks even; take it only if the book's SGP price is at least that.
    'naive' = what the legs multiply to (books rarely pay this for correlated legs).
    """
    out = []
    for gid, x in lg[lg.p >= min_p].groupby("game_id"):
        if gid not in gd:
            continue
        x = x.sort_values("value", ascending=False).head(top)
        masks = {r.leg_id: gd[gid].mask(r.market, r.team, r.side, r.line) for r in x.itertuples()}
        group = {r.leg_id: (r.market if r.market != "team_total" else f"tt{r.team}") for r in x.itertuples()}
        rows = list(x.itertuples())
        for k in sizes:
            for combo in itertools.combinations(rows, k):
                if len({group[r.leg_id] for r in combo}) < k:           # one leg per market (per team for team totals)
                    continue
                win = np.logical_and.reduce([masks[r.leg_id][0] for r in combo])
                P = float(win.mean())
                if P <= 0:
                    continue
                naive_p = float(np.prod([r.p for r in combo]))
                D = float(np.prod([r.dec for r in combo]))
                out.append({"game_id": gid, "game": combo[0].game, "legs": k, "leg_ids": tuple(r.leg_id for r in combo),
                            "labels": tuple(r.label for r in combo), "P": P, "naive_P": naive_p, "lift": P / naive_p,
                            "naive_D": D, "ev_naive": P * D - 1, "fair_D": (1 + edge) / P})
    d = pd.DataFrame(out)
    if d.empty:
        return d
    # Weakly correlated legs: books price these close to the multiplied odds, so the expected return is realistic.
    # Strongly correlated legs: books cut the price, so they're only useful as a price check against the fair odds.
    d["near_naive"] = d.lift.between(1 / LIFT_NEAR, LIFT_NEAR)
    return d.sort_values(["near_naive", "ev_naive"], ascending=[False, False]).reset_index(drop=True)


def plan(cands, bankroll=100.0, n_bets=6, max_exposure=0.10, max_uses=2, min_stake=0.10):
    """
    The week's bet plan: best growth first, each leg in at most `max_uses` bets. Stakes = fractional Kelly x bankroll,
    scaled down so the week's total stays under max_exposure x bankroll.
    """
    if cands is None or cands.empty:
        return pd.DataFrame()
    pos = cands[cands.kelly_f > 0].sort_values(["growth", "ev"], ascending=False)
    used, pick = {}, []
    for r in pos.itertuples(index=False):
        if any(used.get(l, 0) >= max_uses for l in r.leg_ids):
            continue
        pick.append(r._asdict())
        for l in r.leg_ids:
            used[l] = used.get(l, 0) + 1
        if len(pick) >= n_bets:
            break
    s = pd.DataFrame(pick)
    if s.empty:
        return s
    s["stake"] = s.kelly_f * bankroll
    cap = max_exposure * bankroll
    if s.stake.sum() > cap:
        s["stake"] *= cap / s.stake.sum()
    s["stake"] = s.stake.round(2)
    s = s[s.stake >= min_stake].copy()
    s["payout"] = s.stake * s.D
    s["exp_profit"] = s.stake * s.ev
    return s.reset_index(drop=True)


def custom(selected, gd):
    """
    A slip the user builds: list of leg rows (dicts). Same-game legs are combined through the joint simulation,
    different games multiply. Returns chance of winning, chance of a full push, fair odds and standard parlay odds.
    """
    if not selected:
        return None
    by_game = {}
    for l in selected:
        by_game.setdefault(l["game_id"], []).append(l)
    P, P_push_all, er_parts = 1.0, 1.0, 1.0
    for gid, ls in by_game.items():
        if gid in gd and len(ls) > 1:
            m = [gd[gid].mask(l["market"], l["team"], l["side"], l["line"]) for l in ls]
            all_win = np.logical_and.reduce([w for w, _ in m])
            all_push = np.logical_and.reduce([p for _, p in m])
            # payout per $1 in each simulation: product over legs of d (win), 1 (push), 0 (loss)
            pay = np.prod([np.where(w, l["dec"], np.where(p, 1.0, 0.0)) for (w, p), l in zip(m, ls)], axis=0)
            er_parts *= float(pay.mean())
            P *= float(all_win.mean())
            P_push_all *= float(all_push.mean())
        else:
            for l in ls:
                er_parts *= l["p"] * l["dec"] + l["p_push"]
                P *= l["p"]
                P_push_all *= l["p_push"]
    D = float(np.prod([l["dec"] for l in selected]))
    sgp = any(len(v) > 1 for v in by_game.values())
    return {"legs": len(selected), "P": P, "push_all": P_push_all, "D": D, "er": er_parts, "ev": er_parts - 1,
            "fair_D": 1 / P if P > 0 else None, "same_game": sgp}


# --------------------------------------------------------------------- backtest
def build_backtest_legs(n=4000, first_season=2020):
    """
    For every past game: simulate scores from the pre-game forecast (backtest_games + totals_games, both out of sample)
    and price the six closing bets: both moneylines, both spreads, over and under. Saved for the app's replay.
    """
    from model import OutcomePool, simulate
    from totals import TOTALS_GAMES, fit_total_blend, blended_total
    f = pd.read_parquet(os.path.join(ROOT, "data", "features.parquet"))
    bt = pd.read_parquet(os.path.join(ROOT, "data", "backtest_games.parquet"))
    tg = pd.read_parquet(TOTALS_GAMES) if os.path.exists(TOTALS_GAMES) else pd.DataFrame(columns=["game_id", "total_model", "season"])
    g = bt[["game_id", "season", "week", "home_team", "away_team", "mu", "spread_line"]].merge(
        f[["game_id", "kickoff", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds",
           "over_odds", "under_odds", "home_score", "away_score"]], on="game_id").merge(
        tg[["game_id", "total_model"]], on="game_id", how="left")
    g = g[g.season >= first_season].dropna(subset=["spread_line", "total_line", "home_score"])
    out = []
    for s, x in g.groupby("season"):
        past = f[(f.played == 1) & (f.kickoff < x.kickoff.min())]
        pool = OutcomePool(past)
        tb = fit_total_blend(tg[tg.season < s]) if len(tg) else {"beta": 0.0}
        for r in x.itertuples():
            tc = blended_total(r.total_model, r.total_line, tb) if np.isfinite(r.total_model) else r.total_line
            sm = simulate(r.mu, np.array([r.mu]), 0.0, r.spread_line, r.total_line, pool, n=n, total_center=tc,
                          return_samples=True)["samples"]
            gdist = GameDist(r.home_team, r.away_team, sm)
            res = GameDist(r.home_team, r.away_team, np.array([[r.home_score], [r.away_score]]))
            o = lambda v, dflt=-110.0: float(v) if np.isfinite(v) else dflt
            bets = [("ml", r.home_team, r.home_team, None, r.home_moneyline), ("ml", r.away_team, r.away_team, None, r.away_moneyline),
                    ("spread", r.home_team, r.home_team, -r.spread_line, o(r.home_spread_odds)),
                    ("spread", r.away_team, r.away_team, r.spread_line, o(r.away_spread_odds)),
                    ("total", "", "Over", r.total_line, o(r.over_odds)), ("total", "", "Under", r.total_line, o(r.under_odds))]
            for m, t, sd, ln, odds in bets:
                if not np.isfinite(odds):
                    continue
                p, pp = gdist.prob(m, t, sd, ln)
                w, pu = res.prob(m, t, sd, ln)
                out.append({"season": int(s), "week": int(r.week), "game_id": r.game_id, "home": r.home_team,
                            "away": r.away_team, "kickoff": str(r.kickoff), "market": m, "team": t, "side": sd,
                            "line": ln, "venue": "Closing", "dec": american_to_dec(odds), "p": p, "p_push": pp,
                            "won": bool(w), "push": bool(pu)})
        print(f"  backtest legs {s}: {len(x)} games", flush=True)
    d = pd.DataFrame(out)
    d.to_parquet(BACKTEST_LEGS, index=False)
    return d


def backtest(bl, markets=("ml",), sizes=(2, 3), kelly_frac=0.25, n_bets=6, max_exposure=0.10, bankroll=100.0,
             max_uses=2, include_singles=True, include_parlays=True, min_p=0.0):
    """Replay the bet plan week by week at closing prices. Bankroll resets each week. Returns one row per week."""
    x = bl[bl.market.isin(markets)].copy()
    x["value"] = x.p * x.dec + x.p_push
    x["ev"] = x.value - 1
    x["game"] = x.away + " at " + x.home
    x["label"] = [label(m, t, s, l, h, a) for m, t, s, l, h, a in zip(x.market, x.team, x.side, x.line, x.home, x.away)]
    x["leg_id"] = [f"{g}|{_key(m, t, s, l)}" for g, m, t, s, l in zip(x.game_id, x.market, x.team, x.side, x.line)]
    out = []
    for (s, w), lg in x.groupby(["season", "week"]):
        lg = lg.sort_values("ev", ascending=False).reset_index(drop=True)
        cands = pd.concat([singles(lg, kelly_frac, min_p) if include_singles else pd.DataFrame(),
                           parlays(lg, sizes, kelly_frac, min_p=min_p) if include_parlays and sizes else pd.DataFrame()],
                          ignore_index=True)
        pl = plan(cands, bankroll, n_bets, max_exposure, max_uses)
        res = dict(zip(lg.leg_id, zip(lg.won, lg.push)))
        staked = ret = 0.0
        for r in pl.itertuples() if len(pl) else []:
            mult = 1.0
            for l, d in zip(r.leg_ids, _decs(lg, r.leg_ids)):
                won, push = res[l]
                mult *= d if won else (1.0 if push else 0.0)
            staked += r.stake
            ret += r.stake * mult
        out.append({"season": int(s), "week": int(w), "bets": len(pl), "staked": staked, "returned": ret,
                    "profit": ret - staked, "exp_profit": float(pl.exp_profit.sum()) if len(pl) else 0.0})
    return pd.DataFrame(out)


def _decs(lg, ids):
    m = dict(zip(lg.leg_id, lg.dec))
    return [m[i] for i in ids]


if __name__ == "__main__":
    d = build_backtest_legs()
    print(len(d), "legs saved to", BACKTEST_LEGS)
    for mk in (("ml",), ("spread",), ("total",), ("ml", "spread", "total")):
        r = backtest(d, mk, bankroll=1000)
        print(mk, f"staked ${r.staked.sum():,.0f}  profit ${r.profit.sum():+,.0f}  expected ${r.exp_profit.sum():+,.0f}  "
                  f"ROI {r.profit.sum() / max(r.staked.sum(), 1):+.1%}")

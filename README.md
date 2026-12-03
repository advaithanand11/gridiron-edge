# Gridiron Edge

An NFL forecasting app. Every week it predicts each game's winner, win probability, and point spread. It simulates each game 20,000 times and compares its numbers with Vegas, Kalshi, and Polymarket. Every forecast is saved before kickoff and graded afterward, so the season record never disappears.

## The short version

- **What it does:** each week it picks the winner of every NFL game and says how sure it is.
- **How good is it?** About as good as Vegas. It picks about 67% of winners, the same as the Vegas favorite.
- **Main lesson:** public stats alone can't beat Vegas. So the app makes picks but doesn't give betting tips.
- **The app:** four simple pages (This week, Track record, Team rankings, How it works). The detailed research pages are behind the **Show research pages** switch in the sidebar.

## Detailed results (all tested on games the model never trained on)

| | Final forecast | Football model alone | Vegas |
|---|---|---|---|
| **2026 season so far** (168 games) | **68.3%** winners, Brier 0.211 | 65.9%, Brier 0.212 | 67.7%, Brier 0.213 |
| **2025 season** (285 games) | 65.8%, Brier 0.211 | 63.4%, Brier 0.220 | 65.8%, Brier 0.210 |
| **Backtest 2020–2026** (1,855 games) | 66.8%, Brier 0.2102 | 64.9%, Brier 0.2187 | 66.9%, Brier 0.2103 |

- **The final forecast is as accurate as Vegas.** It starts from the Vegas line and adds the model's opinion only as far as testing shows it helps.
- **The football-only model** (no betting lines as inputs) gets within about 2 points of Vegas's accuracy. In 2026 so far, its Brier score is slightly better than Vegas's, but 168 games is too few to call that an edge.
- **No betting rule makes money out of sample.** The model's disagreements with the line didn't predict results in any season from 2020 to 2026, and favorite-only thresholds lost money. That's why the app shows "No bet signal" instead of tips.

## What each upgrade did (chosen on 2018–22, checked on 2023–26)

| Step | Winners picked | Brier |
|---|---|---|
| Earlier model (ridge + boosted trees) | 65.0% | 0.2178 |
| + State-space (Kalman) ratings | 64.7% | 0.2177 |
| + Tuned ridge, boosted trees, and ensemble weight | 65.6% | 0.2185 |
| + Calibrated probabilities | 65.6% | 0.2176 |
| **Final: market-anchored blend** | **68.0%** | **0.2101** |
| Vegas closing line | 68.2% | 0.2107 |

## Run it on your computer

```bash
pip3 install -r requirements.txt
python3 run_all.py                  # about 2 min the first time (downloads about 400 MB), about 30 s after that
python3 -m streamlit run streamlit_app.py
```

The app opens in your browser. Rerun `python3 run_all.py` each week, ideally on Tuesday to grade the weekend and on Saturday after the final injury reports.

Useful options:

```bash
python3 run_all.py --retune          # re-run the model experiments and the backtest (monthly)
python3 run_all.py --week 13         # forecast a specific week
python3 tests/test_pipeline.py       # 34 checks: no look-ahead, bet math, bet builder, points model, simulator, grading
python3 pipeline/markets.py          # refresh every platform's prices without re-forecasting (--extras forces alt lines)
python3 pipeline/kalshi_threshold.py # pull Kalshi's pregame prices since 2025 into the Markets page
python3 pipeline/arb_scanner.py      # one-off arbitrage scan across Kalshi, Polymarket, sportsbooks
```

To include about 40 sportsbooks, get a free key at the-odds-api.com, then run `export ODDS_API_KEY=yourkey` before `run_all.py`. Each update uses about 6 requests for moneylines, spreads and totals. Alternate lines and team totals cost about 4 requests per game, so they're fetched at most once every 6 days, which keeps you inside the free 500 a month (`data/odds_usage.json` tracks it).

## Put it online (free) so it works like an app on your phone

1. Create a GitHub repository and push this folder to it. The `raw/` folder is ignored, and `data/` is included.
2. Go to share.streamlit.io, choose **New app**, pick the repository, and set the main file to `streamlit_app.py`. You get a public link.
3. On your phone, open the link and choose **Add to Home Screen**. It then opens like an app.
4. Automatic updates: the workflow in `.github/workflows/update.yml` runs on Tuesday, Saturday, and Sunday. It runs the full update and commits the new data, and the online app refreshes on its own. To trigger it by hand, go to the GitHub **Actions** tab and choose **Weekly update**, then **Run workflow**. To include sportsbooks, add `ODDS_API_KEY` under Settings → Secrets → Actions.

## How it fits together

```
nflverse data ──► build_data.py ──► features.parquet ──► forecast.py ──► history.db ──► app
(plays, injuries,   ratings: opponent-     one row per game,   model + market blend   every forecast    5 pages
 snaps, lines)      adjusted EPA, Kalman,  ~200 pregame        + 20,000 simulations   saved + graded
                    Elo, QB, injuries      features
                                   experiments.py / backtest.py choose and test the settings
```

## Files, in the order to learn them

| File | What it does |
|---|---|
| `pipeline/build_data.py` | Downloads the data and builds every feature: weekly opponent-adjusted ratings (ridge regression), Elo, QB value, injury burden |
| `pipeline/kalman.py` | State-space team ratings (Glickman & Stern, 1998): each team's strength is a hidden number that a Kalman filter updates after every game |
| `pipeline/model.py` | The ridge + boosted-tree ensemble, market blend, key-number Monte Carlo simulator, and bet math (EV, Kelly) |
| `pipeline/experiments.py` | Tests each upgrade walk-forward, chooses settings on 2018–22, reports 2023–26 |
| `pipeline/backtest.py` | Full 2020–2026 test, including every betting rule |
| `pipeline/forecast.py` | Makes one week's forecast using only information from before that week |
| `pipeline/history.py` | The SQLite database: saves forecasts, records scores, grades picks |
| `pipeline/predict.py` | The weekly run (records results, forecasts, saves) |
| `pipeline/markets.py`, `arb_scanner.py`, `kalshi_threshold.py` | Live Kalshi and Polymarket prices, the arbitrage scan, and Kalshi history |
| `pipeline/totals.py` | The points model: each team's points from its offense vs the opponent's defense, QB, injuries, weather; market-anchored like the margin model |
| `pipeline/parlays.py` | Bet builder: prices moneylines, spreads, totals and team totals (alternate lines too) from simulated scores; singles, parlays, same-game parlays, fractional-Kelly stakes, and a 2020–2026 replay |
| `streamlit_app.py`, `app/` | The app: This week, Track record, Team rankings, How it works; research pages (Model lab, Markets, Bet builder) behind a sidebar switch |
| `run_all.py` | Runs everything in order |
| `tests/test_pipeline.py` | Safety checks |

## Key settings (chosen by `experiments.py`)

- **State-space ratings:** weekly drift 0.5, offseason drift 6, offseason regression to 50%, home field 1.2 points
- **Ensemble:** 70% ridge (strength 3000), 30% boosted trees (150 trees, depth 2)
- **Calibration:** outcome spread 11.25 points
- **Rating half-life:** 10 weeks
- **Market blend weight:** 0, learned each season from past out-of-sample predictions

## Bet builder: what it does and what testing says

- **Markets:** moneyline, spread, game total and team total, including alternate lines, from about 20 sportsbooks plus Kalshi (spread, total and team-total ladders) and Polymarket (moneylines only). No player props.
- **How bets are priced:** each game is simulated 20,000 times as a pair of final scores, so any line in any of these markets gets a chance of winning, losing or pushing. Same-game parlays use the same simulations, so correlation is built in. Books quote their own same-game prices, so the app shows the break-even price to accept.
- **Points model:** chosen on 2018–22 and checked on 2023–26. It's slightly less accurate than the Vegas total (average miss 10.3 vs 10.2 points since 2023), and its disagreements with the total didn't predict results, so the learned blend weight is 0 and the simulated total centers on the market total.
- **Replay at closing prices, 2020–2026, $1,000 bankroll:** moneylines −8.7%, spreads −16.7%, totals −1.5% on money staked. The model expected small profits each time. Bets it calls +EV against closing lines are mostly noise. Real edges have to come from a price better than the close: one book out of line with the rest, a slow-moving alternate line, or a thin exchange order book. Those can't be replayed because past book-by-book prices weren't saved.

## Limits

- **Injury timing:** injury reports come out Wednesday to Friday, so a Tuesday run uses the previous week's report.
- **Market access:** Kalshi and Polymarket data needs a normal internet connection. If a site can't be reached, the pipeline still runs and the app says so.
- **Backfilled weeks:** weeks before the live system started were re-created by training only on earlier games. Their Vegas lines are closing lines, so closing line value (CLV) is only measured for live runs.

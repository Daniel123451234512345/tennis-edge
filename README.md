# ATP Match Prediction + Value-Bet Flagging

A personal project that predicts P(Player A wins) for ATP matches, compares it to
the betting market, and flags bets only when the model's probability beats the
price by a margin (default 0.04). The rules: **no data leakage**, time-based splits
only, and the market's own probabilities are the benchmark to beat.

> Realistic expectation: beating Pinnacle's closing line with public data is
> very hard. The backtest is designed to tell you honestly whether an edge exists,
> not to assume one does.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## The web app (easiest way to use it)

Double-click **`Tennis Edge.command`** in Finder. A Terminal window opens and the app
appears in your browser at http://localhost:8501. Close the Terminal window to stop it.
(First time only: if macOS blocks it, right-click → Open → Open.) Or run:

```bash
.venv/bin/streamlit run app.py
```

- **Analyse a match**: search for both players, type the odds the way your book shows
  them (American, decimal or win %), pick surface / tournament / round, click Analyse.
  You get BET / NO BET, the probability table, the key stats and warnings, and a
  button to save it to the paper-trading log.
- **Paper trades**: set who won after each match, click Save results; the scorecard
  compares the model's log loss with the market's and tracks flat-stake ROI.
- **Ratings**: top 30 active players by overall or surface Elo.

It runs the same code as the CLI below, so the numbers are identical. After adding new
data, run `.venv/bin/python -m src.predict --refresh`, then restart the app.

## Phase 1 — Download data

```bash
.venv/bin/python -m src.download          # options: --start 2010 --end 2026 --force
```

| Source | What it has | Where it goes |
|---|---|---|
| Jeff Sackmann `tennis_atp` | results, serve/return stats, rankings, ages | `data/raw/sackmann/` |
| tennis-data.co.uk | results + bookmaker odds (Pinnacle `PSW/PSL`, average `AvgW/AvgL`) | `data/raw/tennis_data/` |

**Source notes (Nov 2026):**
- Sackmann's original GitHub repo is no longer public. The script pulls his files
  from a mirror, pinned to **his own last commit** (`2c40e40`, 6 May 2026), so the
  data is exactly his. Coverage runs through 22 Apr 2026. Sackmann data is
  licensed CC BY-NC-SA 4.0 (non-commercial).
- tennis-data.co.uk returns HTTP 403 from our network (in a browser too). The
  script tries the site first, then falls back to a GitHub repo holding the
  original, unrenamed tennis-data files, pinned to commit `535a091`. That copy
  covers **2010 through 28 Jun 2025**. Sanity checks passed: Pinnacle's margin is a
  steady 2.0–2.6%, favorites win 67–72%, and Pinnacle odds are present for over
  99% of rows. Phase 2 also cross-checks every row against Sackmann's results.
- **2025–2026 (manual download):** the Kaggle dataset
  [ATP & WTA Matches with Odds (Sackmann format)](https://www.kaggle.com/datasets/minmaxer/atp-wta-matches-with-odds),
  version of 16 Nov 2026. Put `atp_matches_2025.csv` and `atp_matches_2026.csv` in
  `data/raw/kaggle/`. Covers matches, serve stats, and opening + closing consensus
  odds through 15 Nov 2026. Cross-checks on the overlap:
  - Results vs Sackmann (Jan 2025 – Apr 2026): 97.4% of matches found, 9 of 3,430
    with a different winner, aces identical on 98.9%.
  - Odds vs tennis-data (Jan – Jun 2025): correlation 0.997 with Pinnacle and 0.999
    with the average. The Kaggle odds are effectively the *average* bookmaker
    price (margin about 5.8%), not Pinnacle.
  - Rankings are almost entirely missing in this dataset.

## Phase 2 — Link the sources

```bash
.venv/bin/python -m src.matching
```

Builds `data/processed/matches.parquet`: one row per match, 2010 → 15 Nov 2026,
in chronological order (`seq`).
- Sackmann rows up to 30 Apr 2026, then Kaggle rows. Kaggle players are mapped to
  Sackmann ids, learned from the overlap period.
- Odds attached from tennis-data (`PSW/PSL`, `AvgW/AvgL`, …) and Kaggle (`kg_*`).
- Odds rows are linked to matches by date window + (surname, first initial) for
  both players. Fallbacks: names learned from earlier links, and a fuzzy surname
  match within the date window (accepted only when unique).
- Every odds row that isn't linked is logged with a reason in
  `data/processed/unmatched_*.csv`. The full report is in `reports/phase2_matching.md`.

**Design decision:** ranking / ranking-points features are **dropped**, because
rankings are missing for most 2025–26 rows. Elo carries the same information.

## Phase 3 — Elo

```bash
.venv/bin/python -m src.elo            # ratings + report (reports/phase3_elo.md)
.venv/bin/python -m src.leakage_check  # proves future matches can't change past ratings
```

- Overall Elo plus separate Hard / Clay / Grass Elo. Start at 1500, with
  FiveThirtyEight-style K = 250 / (matches + 5)^0.4.
- Fed by tour-level, Challenger and tour-qualifying matches (Challenger files run
  through Apr 2026). Sackmann 2000–2009 is used only as warm-up.
- Saved per match **before** the update: `data/processed/elo.parquet`. Current
  ratings: `data/processed/elo_current.parquet`.
- Blend = 0.4 × surface + 0.6 × overall (weight chosen on 2022–23).

## Phase 4 — Features

```bash
.venv/bin/python -m src.features       # -> data/processed/features.parquet
.venv/bin/python -m src.leakage_check  # Elo + every feature, at three cutoff dates
```

One row per match (2010+, walkovers removed), from Player A's point of view.
A coin flip (a hash of `seq`) decides whether the winner is A. Target `y` = A won.

| Feature | What it is |
|---|---|
| `d_elo`, `d_selo`, `d_blend` | Elo gaps: overall, surface, blend |
| `d_log_n` | experience gap (log of matches played) |
| `d_serve`, `d_return`, `d_matchup` | 365-day serve / return points won %, surface-weighted, shrunk toward the 2000–09 tour average |
| `d_form10`, `d_form20` | win-rate gaps over the last 10 / 20 matches |
| `d_m7`, `d_sets7`, `d_m14`, `d_sets14` | fatigue: matches and sets in the last 7 / 14 days |
| `d_log_days` | rust: days since last match (log, capped at 365) |
| `h2h`, `h2h_n` | head-to-head share shrunk toward 50% (4 pseudo-matches), plus count |
| `d_age`, `A_age`, `B_age`, `round_rank`, `best_of`, `surface`, `level` | context |

Never used as features: odds (they're the benchmark), rankings (missing for 2025–26),
and anything decided by the match itself (score, stats, retirement).

## Phase 5 — Train and evaluate

```bash
.venv/bin/python -m src.train      # fits on 2010–21, tunes on 2022–23 -> models/
.venv/bin/python -m src.evaluate   # vs the market -> reports/phase5_models.md, calibration_val.png
```

Validation 2022–23, 5,268 matches with odds:

| | Accuracy | Log loss | Gap to Pinnacle |
|---|---|---|---|
| Elo (surface) baseline | 65.0% | 0.626 | +0.042 |
| Logistic regression | 66.6% | 0.598 | +0.014 |
| XGBoost | 66.6% | 0.600 | +0.015 |
| Pinnacle, no vig | 67.7% | 0.584 | — |

Both ML models clearly beat the Elo baseline and are well calibrated, but both are
clearly behind the market (bootstrap 95% intervals exclude zero). The 2024+ test
set has not been touched yet.

## Phase 6 — Backtest (test period 2024 → Nov 2026)

```bash
.venv/bin/python -m src.backtest   # -> reports/phase6_backtest.md, profit_curve.png
```

Walk-forward: each test year is predicted by a model trained only on earlier years.
Bet when `model_prob − 1/odds > margin`, either side. Flat 1u and quarter-Kelly
(capped at 2%).

- **At closing odds the rule loses.** LR at average odds: −1% to −5% ROI across
  margins; at Pinnacle odds, −0.5% to −4%. Quarter-Kelly shrinks the bankroll in
  every closing-odds setting.
- **At opening odds it shows +1% to +9%** (2025–26), with strong closing line value:
  68.8% of picks shortened, +6.0% on average. Checks found no leak or pricing
  artifact, but only margin 0.08 clears zero, and that's 1 of 24 combinations
  tried. Treat it as a lead to paper-trade, not a proven edge.

## Phase 7 — Prediction CLI

```bash
# first run, or after adding new data: rebuild player state + refit on 2010–2026 (~10 s)
.venv/bin/python -m src.predict --refresh

.venv/bin/python -m src.predict "Sinner" "Alcaraz" --surface hard --level M --odds -125 +105
.venv/bin/python -m src.predict "Zverev" "Shelton" --surface hard --level F --round SF --odds 1.75 2.15
.venv/bin/python -m src.predict --report      # score your settled paper trades
```

| Option | Meaning |
|---|---|
| `--surface` | hard / clay / grass |
| `--level` | G Slam, M Masters 1000, A 250/500, F Tour Finals, D Davis Cup, O Olympics |
| `--odds A B` | American (`-125 +105`) or decimal (`1.80 2.05`) |
| `--round` | R128 … F, RR, Q (default R32) |
| `--best-of` | 3 or 5 (default 5 at Slams, else 3) |
| `--date` | match date (default today) |
| `--margin` | required edge over 1/odds (default 0.04) |
| `--no-log` | don't record in the paper-trading log |

Prints both model probabilities, implied (raw and vig-free) probabilities, the edge,
and BET A / BET B / NO BET, plus the main reasons and warnings (stale data, long
layoffs, few matches, big model-vs-market disagreement, odds that add up to under
100%). Every run is appended to `reports/paper_trades.csv`. Write `A` or `B` in the
`result` column after the match, then run `--report`.

Features are computed with the same functions used in training. A check rebuilt
the state at 15 Sep 2026 and compared 42 matches: every feature was identical
except age (up to 0.14 years, because the CLI projects age forward), and predicted
probabilities differed by 0.14 points at most.

## Re-running everything

```bash
.venv/bin/python -m src.download && .venv/bin/python -m src.matching && .venv/bin/python -m src.elo \
  && .venv/bin/python -m src.features && .venv/bin/python -m src.leakage_check \
  && .venv/bin/python -m src.train && .venv/bin/python -m src.evaluate \
  && .venv/bin/python -m src.backtest && .venv/bin/python -m src.predict --refresh
```

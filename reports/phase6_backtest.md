# Phase 6 — Backtest (test period: 2024 → 15 Nov 2026)

## Model quality on the test matches (7,964 with odds)

|                          | accuracy   |   log loss |
|:-------------------------|:-----------|-----------:|
| Elo (surface)            | 64.7%      |     0.6331 |
| Logistic regression      | 66.2%      |     0.6075 |
| XGBoost                  | 66.0%      |     0.6086 |
| Market (average, no vig) | 67.7%      |     0.5951 |

## Logistic regression

### Average closing odds, Jan 2024 → Nov 2026 (closest to DraftKings)

|             |   bets | fav / dog   | win rate   |   avg odds |   flat profit (u) | flat ROI   | ROI 95% CI      |   max drawdown (u) | fav ROI / dog ROI   |   ¼-Kelly bankroll (from 100) | ¼-Kelly max DD   |
|:------------|-------:|:------------|:-----------|-----------:|------------------:|:-----------|:----------------|-------------------:|:--------------------|------------------------------:|:-----------------|
| margin 0.02 |   3579 | 1239 / 2340 | 44.5%      |       2.63 |            -182.3 | -5.1%      | [-9.2%, -1.0%]  |              250.8 | -4.1% / -5.6%       |                           1.3 | 99.5%            |
| margin 0.04 |   2416 | 789 / 1627  | 44.2%      |       2.58 |            -107   | -4.4%      | [-9.3%, +0.7%]  |              165.5 | -4.5% / -4.4%       |                           5.1 | 98.1%            |
| margin 0.06 |   1601 | 479 / 1122  | 44.0%      |       2.57 |             -71.2 | -4.4%      | [-10.5%, +1.5%] |              130.8 | -0.0% / -6.3%       |                          14.2 | 95.1%            |
| margin 0.08 |   1061 | 289 / 772   | 44.6%      |       2.6  |             -12.7 | -1.2%      | [-9.2%, +6.3%]  |               67.5 | +3.0% / -2.7%       |                          56   | 79.3%            |

### Pinnacle closing odds, Jan 2024 → Jun 2025

|             |   bets | fav / dog   | win rate   |   avg odds |   flat profit (u) | flat ROI   | ROI 95% CI      |   max drawdown (u) | fav ROI / dog ROI   |   ¼-Kelly bankroll (from 100) | ¼-Kelly max DD   |
|:------------|-------:|:------------|:-----------|-----------:|------------------:|:-----------|:----------------|-------------------:|:--------------------|------------------------------:|:-----------------|
| margin 0.02 |   2408 | 779 / 1629  | 42.6%      |       3.08 |             -12.3 | -0.5%      | [-6.7%, +5.9%]  |              104.7 | -1.8% / +0.1%       |                          17.3 | 94.7%            |
| margin 0.04 |   1631 | 483 / 1148  | 41.4%      |       2.93 |             -65.5 | -4.0%      | [-10.4%, +2.9%] |              131   | -2.5% / -4.7%       |                          16.1 | 94.3%            |
| margin 0.06 |   1064 | 300 / 764   | 42.8%      |       2.84 |              -7.1 | -0.7%      | [-8.6%, +7.7%]  |               68.2 | +2.2% / -1.8%       |                          57   | 80.0%            |
| margin 0.08 |    680 | 163 / 517   | 40.3%      |       2.88 |             -24.3 | -3.6%      | [-14.0%, +7.6%] |               77.6 | -0.3% / -4.6%       |                          47.4 | 82.0%            |

### Opening odds (Kaggle consensus), 2025 → Nov 2026

|             |   bets | fav / dog   | win rate   |   avg odds |   flat profit (u) | flat ROI   | ROI 95% CI      |   max drawdown (u) | fav ROI / dog ROI   |   ¼-Kelly bankroll (from 100) | ¼-Kelly max DD   |
|:------------|-------:|:------------|:-----------|-----------:|------------------:|:-----------|:----------------|-------------------:|:--------------------|------------------------------:|:-----------------|
| margin 0.02 |   2485 | 1006 / 1479 | 50.1%      |       2.41 |              31.8 | +1.3%      | [-3.4%, +5.9%]  |               55   | -0.5% / +2.5%       |                         118.2 | 66.6%            |
| margin 0.04 |   1693 | 668 / 1025  | 50.7%      |       2.37 |              50.5 | +3.0%      | [-2.6%, +8.5%]  |               45.5 | +3.8% / +2.5%       |                         173.2 | 60.7%            |
| margin 0.06 |   1162 | 433 / 729   | 51.2%      |       2.37 |              60.7 | +5.2%      | [-1.7%, +12.4%] |               21.5 | +6.5% / +4.5%       |                         250   | 37.5%            |
| margin 0.08 |    775 | 265 / 510   | 51.9%      |       2.42 |              70.7 | +9.1%      | [+0.5%, +17.1%] |               13.2 | +7.1% / +10.2%      |                         328.5 | 26.4%            |

## XGBoost

### Average closing odds, Jan 2024 → Nov 2026 (closest to DraftKings)

|             |   bets | fav / dog   | win rate   |   avg odds |   flat profit (u) | flat ROI   | ROI 95% CI      |   max drawdown (u) | fav ROI / dog ROI   |   ¼-Kelly bankroll (from 100) | ¼-Kelly max DD   |
|:------------|-------:|:------------|:-----------|-----------:|------------------:|:-----------|:----------------|-------------------:|:--------------------|------------------------------:|:-----------------|
| margin 0.02 |   3741 | 1272 / 2469 | 42.7%      |       2.78 |            -248.7 | -6.6%      | [-11.0%, -2.6%] |              281.4 | -6.0% / -7.0%       |                           0.5 | 99.7%            |
| margin 0.04 |   2524 | 808 / 1716  | 42.6%      |       2.7  |            -174.2 | -6.9%      | [-12.0%, -1.9%] |              227.2 | -6.7% / -7.0%       |                           1.9 | 99.2%            |
| margin 0.06 |   1676 | 487 / 1189  | 43.6%      |       2.65 |             -64.3 | -3.8%      | [-9.9%, +2.2%]  |              121.7 | -2.6% / -4.3%       |                          16.4 | 94.0%            |
| margin 0.08 |   1098 | 285 / 813   | 42.3%      |       2.66 |             -33.9 | -3.1%      | [-10.5%, +4.7%] |               94.6 | -0.4% / -4.0%       |                          35.2 | 88.3%            |

### Pinnacle closing odds, Jan 2024 → Jun 2025

|             |   bets | fav / dog   | win rate   |   avg odds |   flat profit (u) | flat ROI   | ROI 95% CI      |   max drawdown (u) | fav ROI / dog ROI   |   ¼-Kelly bankroll (from 100) | ¼-Kelly max DD   |
|:------------|-------:|:------------|:-----------|-----------:|------------------:|:-----------|:----------------|-------------------:|:--------------------|------------------------------:|:-----------------|
| margin 0.02 |   2545 | 809 / 1736  | 41.0%      |       3.49 |             -46.4 | -1.8%      | [-8.3%, +4.8%]  |              121.1 | -4.6% / -0.6%       |                          13.5 | 95.5%            |
| margin 0.04 |   1724 | 512 / 1212  | 39.7%      |       3.35 |             -46.6 | -2.7%      | [-10.4%, +5.1%] |              112   | -5.3% / -1.6%       |                          16.6 | 93.2%            |
| margin 0.06 |   1121 | 312 / 809   | 40.4%      |       3.14 |              13.6 | +1.2%      | [-9.0%, +11.7%] |               81.2 | -4.7% / +3.5%       |                          58.9 | 83.6%            |
| margin 0.08 |    727 | 189 / 538   | 39.6%      |       2.98 |             -36.5 | -5.0%      | [-15.3%, +4.8%] |               78.3 | -4.7% / -5.1%       |                          35.7 | 82.7%            |

### Opening odds (Kaggle consensus), 2025 → Nov 2026

|             |   bets | fav / dog   | win rate   |   avg odds |   flat profit (u) | flat ROI   | ROI 95% CI      |   max drawdown (u) | fav ROI / dog ROI   |   ¼-Kelly bankroll (from 100) | ¼-Kelly max DD   |
|:------------|-------:|:------------|:-----------|-----------:|------------------:|:-----------|:----------------|-------------------:|:--------------------|------------------------------:|:-----------------|
| margin 0.02 |   2535 | 1008 / 1527 | 49.3%      |       2.48 |              39.6 | +1.6%      | [-3.5%, +6.4%]  |               40.2 | +0.7% / +2.1%       |                         118.7 | 53.0%            |
| margin 0.04 |   1755 | 666 / 1089  | 48.8%      |       2.45 |              16.6 | +0.9%      | [-4.7%, +6.8%]  |               27.7 | +1.3% / +0.7%       |                          97.6 | 44.2%            |
| margin 0.06 |   1163 | 410 / 753   | 48.8%      |       2.47 |              50.7 | +4.4%      | [-2.9%, +11.3%] |               17.1 | +5.4% / +3.8%       |                         202.5 | 31.5%            |
| margin 0.08 |    755 | 250 / 505   | 50.7%      |       2.46 |              78.8 | +10.4%     | [+2.0%, +19.4%] |               14.5 | +8.1% / +11.6%      |                         392.6 | 25.8%            |

## Headline setting broken down (LR, average odds, margin 0.04)

|                                   |   bets | win rate   | flat ROI   | avg edge claimed   | actual win rate − 1/odds   |
|:----------------------------------|-------:|:-----------|:-----------|:-------------------|:---------------------------|
| all bets                          |   2416 | 44.2%      | -4.4%      | +8.8%              | -2.2%                      |
| no retirements                    |   2334 | 44.2%      | -4.8%      | +8.8%              | -2.3%                      |
| 2024                              |    767 | 40.9%      | -11.9%     | +8.2%              | -4.6%                      |
| 2025                              |    799 | 42.8%      | -3.0%      | +8.5%              | -2.2%                      |
| 2026 Jan–Apr (Challenger data)    |    299 | 39.8%      | -8.1%      | +8.0%              | -3.0%                      |
| 2026 May–Nov (no Challenger data) |    551 | 53.4%      | +5.9%      | +10.6%             | +1.4%                      |

## Does a bigger claimed edge mean a bigger real edge? (LR, average odds)

| bucket       |   bets | model_says   | won   | price_implies   | ROI    |
|:-------------|-------:|:-------------|:------|:----------------|:-------|
| (0.0, 0.02]  |   1508 | 50.2%        | 46.0% | 49.3%           | -8.2%  |
| (0.02, 0.04] |   1163 | 50.6%        | 45.1% | 47.7%           | -6.5%  |
| (0.04, 0.06] |    815 | 52.8%        | 44.8% | 47.8%           | -4.4%  |
| (0.06, 0.08] |    540 | 54.4%        | 42.8% | 47.5%           | -10.8% |
| (0.08, 0.12] |    630 | 54.9%        | 46.0% | 45.2%           | +0.5%  |
| (0.12, 1.0]  |    431 | 62.0%        | 42.5% | 44.6%           | -3.6%  |

## Closing line value (bets picked at the opening price, margin 0.04)

1,693 bets. The price shortened (moved our way) on **68.8%** of them; average closing line value **+6.0%** (opening odds ÷ closing odds − 1). Sharp bettors typically beat the close; a negative number means the market moved against our picks.

## Investigation: are the opening-price profits real?

Positive results at opening prices hit the 'too good, assume a bug' rule, so these checks try to break them:

|                                                                     |   bets | ROI    |
|:--------------------------------------------------------------------|-------:|:-------|
| Random side every match @ opening                                   |   5285 | -6.2%  |
| Random side every match @ closing                                   |   5285 | -6.0%  |
| Elo (surface) only @ opening, margin 0.04                           |   2556 | -3.2%  |
| Elo (blend) only @ opening, margin 0.04                             |   1918 | -2.1%  |
| Logistic regression @ opening, margin 0.04                          |   1693 | +3.0%  |
| Closing price used as the 'model' (cheating) @ opening, margin 0.04 |    747 | +19.7% |
| LR @ opening with +1% extra margin, margin 0.04                     |   1534 | +2.5%  |
| LR @ opening with +2% extra margin, margin 0.04                     |   1394 | +3.0%  |
| LR @ opening with +3% extra margin, margin 0.04                     |   1279 | +3.4%  |

- Random betting loses about the bookmaker margin at both prices, so the rebuilt opening odds aren't too generous.
- Extra opening margin barely changes LR's ROI, and Elo alone loses at opening prices.
- The leakage test passes at cutoffs inside 2025–26 (`python -m src.leakage_check`).
- We tried 24 combinations (2 models × 3 prices × 4 margins); one or two 95% intervals excluding zero is expected by luck alone.

## Profit curve

![profit](profit_curve.png)

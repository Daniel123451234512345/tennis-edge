# Phase 5 — Models vs the market (validation 2022–23)

5,268 validation matches with Pinnacle and average closing odds. Every row below is scored on the same matches.

|                           | accuracy   |   log_loss |   brier |   log loss vs Pinnacle |
|:--------------------------|:-----------|-----------:|--------:|-----------------------:|
| Elo (surface)             | 65.0%      |     0.6262 |  0.2181 |                 0.0419 |
| Elo (blend)               | 66.3%      |     0.6066 |  0.2103 |                 0.0224 |
| Logistic regression       | 66.6%      |     0.5984 |  0.207  |                 0.0141 |
| XGBoost                   | 66.6%      |     0.5995 |  0.2074 |                 0.0152 |
| Market (Pinnacle, no vig) | 67.7%      |     0.5843 |  0.201  |                 0      |
| Market (average, no vig)  | 67.8%      |     0.5856 |  0.2012 |                 0.0013 |

## Are the differences real? (bootstrap 95% intervals for the log-loss difference)

- Logistic regression minus Elo (surface): [-0.0342, -0.0215]  ← clearly different
- XGBoost minus Elo (surface): [-0.0329, -0.0205]  ← clearly different
- XGBoost minus Logistic regression: [-0.0005, +0.0028]  ← can't tell apart
- Logistic regression minus Market (Pinnacle, no vig): [+0.0098, +0.0183]  ← clearly different
- XGBoost minus Market (Pinnacle, no vig): [+0.0109, +0.0196]  ← clearly different

Negative = the first one is better.

## Calibration

![calibration](calibration_val.png)

**Elo (surface)**

| bin      |   n | predicted   | actual   |
|:---------|----:|:------------|:---------|
| 50%–55%  | 717 | 52.4%       | 54.0%    |
| 55%–60%  | 786 | 57.4%       | 54.8%    |
| 60%–65%  | 732 | 62.5%       | 56.4%    |
| 65%–70%  | 698 | 67.4%       | 61.2%    |
| 70%–75%  | 613 | 72.6%       | 67.4%    |
| 75%–80%  | 545 | 77.5%       | 72.5%    |
| 80%–85%  | 475 | 82.4%       | 75.8%    |
| 85%–90%  | 381 | 87.4%       | 82.9%    |
| 90%–95%  | 237 | 92.3%       | 86.9%    |
| 95%–100% |  84 | 96.7%       | 91.7%    |

**Logistic regression**

| bin      |   n | predicted   | actual   |
|:---------|----:|:------------|:---------|
| 50%–55%  | 909 | 52.5%       | 51.7%    |
| 55%–60%  | 866 | 57.5%       | 56.4%    |
| 60%–65%  | 745 | 62.5%       | 60.9%    |
| 65%–70%  | 698 | 67.4%       | 64.8%    |
| 70%–75%  | 619 | 72.5%       | 72.2%    |
| 75%–80%  | 512 | 77.5%       | 78.5%    |
| 80%–85%  | 413 | 82.3%       | 81.4%    |
| 85%–90%  | 253 | 87.3%       | 88.5%    |
| 90%–95%  | 166 | 92.2%       | 91.0%    |
| 95%–100% |  87 | 96.8%       | 97.7%    |

**XGBoost**

| bin      |   n | predicted   | actual   |
|:---------|----:|:------------|:---------|
| 50%–55%  | 824 | 52.5%       | 53.2%    |
| 55%–60%  | 831 | 57.6%       | 53.8%    |
| 60%–65%  | 761 | 62.5%       | 59.9%    |
| 65%–70%  | 738 | 67.4%       | 64.0%    |
| 70%–75%  | 667 | 72.4%       | 72.3%    |
| 75%–80%  | 552 | 77.4%       | 79.2%    |
| 80%–85%  | 420 | 82.2%       | 80.5%    |
| 85%–90%  | 255 | 87.4%       | 91.4%    |
| 90%–95%  | 190 | 92.3%       | 92.6%    |
| 95%–100% |  30 | 95.9%       | 96.7%    |

**Market (Pinnacle, no vig)**

| bin      |   n | predicted   | actual   |
|:---------|----:|:------------|:---------|
| 50%–55%  | 709 | 52.7%       | 50.4%    |
| 55%–60%  | 844 | 57.6%       | 54.4%    |
| 60%–65%  | 866 | 62.5%       | 60.7%    |
| 65%–70%  | 733 | 67.5%       | 68.5%    |
| 70%–75%  | 633 | 72.5%       | 72.8%    |
| 75%–80%  | 533 | 77.5%       | 79.4%    |
| 80%–85%  | 426 | 82.4%       | 82.6%    |
| 85%–90%  | 280 | 87.4%       | 89.3%    |
| 90%–95%  | 186 | 92.5%       | 96.8%    |
| 95%–100% |  58 | 96.4%       | 98.3%    |

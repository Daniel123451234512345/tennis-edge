# Phase 3 — Elo

## Top 10 at the end of 2023

Players with at least one match in 2023. Ratings frozen on 31 Dec 2023, using only matches before that date.
Elo is fed tour-level, Challenger and tour-qualifying matches.

### Overall

|   # | name             |   Elo |   matches |
|----:|:-----------------|------:|----------:|
|   1 | Novak Djokovic   |  2559 |      1345 |
|   2 | Jannik Sinner    |  2472 |       321 |
|   3 | Carlos Alcaraz   |  2447 |       259 |
|   4 | Rafael Nadal     |  2429 |      1332 |
|   5 | Daniil Medvedev  |  2399 |       579 |
|   6 | Alexander Zverev |  2328 |       646 |
|   7 | Andrey Rublev    |  2303 |       606 |
|   8 | Nick Kyrgios     |  2295 |       358 |
|   9 | Grigor Dimitrov  |  2284 |       800 |
|  10 | Hubert Hurkacz   |  2259 |       467 |

### Hard

|   # | name             |   Elo |   matches |
|----:|:-----------------|------:|----------:|
|   1 | Novak Djokovic   |  2513 |       850 |
|   2 | Jannik Sinner    |  2443 |       217 |
|   3 | Daniil Medvedev  |  2361 |       429 |
|   4 | Carlos Alcaraz   |  2316 |       109 |
|   5 | Rafael Nadal     |  2296 |       694 |
|   6 | Alexander Zverev |  2246 |       387 |
|   7 | Andrey Rublev    |  2226 |       412 |
|   8 | Nick Kyrgios     |  2224 |       235 |
|   9 | Taylor Fritz     |  2215 |       397 |
|  10 | Hubert Hurkacz   |  2215 |       320 |

### Clay

|   # | name               |   Elo |   matches |
|----:|:-------------------|------:|----------:|
|   1 | Rafael Nadal       |  2501 |       542 |
|   2 | Novak Djokovic     |  2388 |       358 |
|   3 | Carlos Alcaraz     |  2370 |       132 |
|   4 | Stefanos Tsitsipas |  2298 |       169 |
|   5 | Alexander Zverev   |  2264 |       208 |
|   6 | Casper Ruud        |  2231 |       256 |
|   7 | Andy Murray        |  2217 |       169 |
|   8 | Andrey Rublev      |  2212 |       156 |
|   9 | Matteo Berrettini  |  2196 |        93 |
|  10 | Jannik Sinner      |  2188 |        80 |

### Grass

|   # | name              |   Elo |   matches |
|----:|:------------------|------:|----------:|
|   1 | Novak Djokovic    |  2284 |       137 |
|   2 | Carlos Alcaraz    |  2106 |        18 |
|   3 | Matteo Berrettini |  2094 |        48 |
|   4 | Rafael Nadal      |  2079 |        96 |
|   5 | Andy Murray       |  2027 |       167 |
|   6 | Marin Cilic       |  2001 |       112 |
|   7 | Milos Raonic      |  1948 |        76 |
|   8 | Daniil Medvedev   |  1932 |        72 |
|   9 | Alexander Bublik  |  1928 |        63 |
|  10 | Andrey Rublev     |  1921 |        38 |

## How good is Elo alone? (matches with Pinnacle odds)

| period             | model             |     n |   accuracy |   log_loss |   brier |
|:-------------------|:------------------|------:|-----------:|-----------:|--------:|
| train 2010–21      | Overall Elo       | 29684 |     0.6771 |     0.5943 |  0.2045 |
| train 2010–21      | Surface Elo       | 29684 |     0.6771 |     0.6005 |  0.2066 |
| train 2010–21      | Blend (w=0.4)     | 29684 |     0.6846 |     0.5875 |  0.2017 |
| train 2010–21      | Pinnacle (no vig) | 29684 |     0.6975 |     0.5687 |  0.1941 |
| validation 2022–23 | Overall Elo       |  5269 |     0.6563 |     0.6124 |  0.2124 |
| validation 2022–23 | Surface Elo       |  5269 |     0.6502 |     0.6261 |  0.2181 |
| validation 2022–23 | Blend (w=0.4)     |  5269 |     0.6633 |     0.6065 |  0.2103 |
| validation 2022–23 | Pinnacle (no vig) |  5269 |     0.6760 |     0.5842 |  0.2010 |

Blend weight on surface Elo, chosen on 2022–23 log loss: 0.0: 0.6082, 0.1: 0.6053, 0.2: 0.6032, 0.3: 0.6021, 0.4: 0.6019, 0.5: 0.6026, 0.6: 0.6042, 0.7: 0.6068, 0.8: 0.6102, 0.9: 0.6144, 1.0: 0.6195

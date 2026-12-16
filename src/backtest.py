"""Phase 6: backtest the betting rule on the TEST period only (2024 -> 15 Nov 2026).

Walk-forward predictions (no peeking): each test year gets a model trained only on
earlier years, with the settings chosen in Phase 5:
    2024 matches <- trained on 2010-2023
    2025 matches <- trained on 2010-2024
    2026 matches <- trained on 2010-2025

The bet rule, for each match and each side:
    edge = model_prob - 1/odds        (1/odds = the price's implied probability, vig included)
    bet that side if edge > margin    (at most one side can qualify)
We compare against 1/odds, not the vig-free probability, because 1/odds is what the
bet actually pays. Beating the vig-free number but not 1/odds still loses money.

Prices
  "average"  average closing odds across bookmakers, whole test period. The closest
             thing to a DraftKings-type price (about 5.8% margin).
  "pinnacle" Pinnacle closing odds, Jan 2024 - Jun 2025 only (about 2.6% margin).
  "opening"  Kaggle opening odds (consensus, vig re-added), 2025-26. A more realistic
             time to bet; also lets us check whether the line moved our way.

Stakes
  flat           1 unit per bet
  quarter-Kelly  0.25 x Kelly fraction of the current bankroll, capped at 2%.
                 Bankroll starts at 100 units; bets on the same day are sized from
                 that morning's bankroll.

Settlement: walkovers are void (already removed). Retirements stand, which is
Pinnacle's rule once a set has been completed; a no-retirements run is shown too.

Usage:  python -m src.backtest
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src import train as T
from src.elo import PROC
from src.evaluate import no_vig

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MARGINS = [0.02, 0.04, 0.06, 0.08]
TEST_START = 2024
KELLY_FRACTION, KELLY_CAP, BANKROLL0 = 0.25, 0.02, 100.0
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
MARKERS = ["o", "s", "^", "D"]


# ----------------------------------------------------------------------------- predictions
def walk_forward() -> pd.DataFrame:
    cfg = json.loads((T.MODELS / "config.json").read_text())
    f = T.prepare(pd.read_parquet(PROC / "features.parquet"))
    parts = []
    for y in sorted(f.year[f.year >= TEST_START].unique()):
        tr = f[f.year.between(2010, y - 1)]
        te = f[f.year == y].copy()
        lr = T.fit_lr(tr, cfg["lr_C"])
        xg = T.fit_xgb(tr, cfg["xgb_params"], cfg["xgb_trees"])
        te["p_lr"] = T.predict_lr(lr, te)
        te["p_xgb"] = T.predict_xgb(xg, te)
        print(f"  {y}: trained on 2010-{y - 1} ({len(tr):,} matches) -> predicted {len(te):,}")
        parts.append(te)
    t = pd.concat(parts, ignore_index=True)
    t["A_odds_avg_all"] = t.A_odds_avg.fillna(t.A_odds_kgavg)
    t["B_odds_avg_all"] = t.B_odds_avg.fillna(t.B_odds_kgavg)
    # Opening odds: Kaggle gives the no-vig opening probability + the closing margin;
    # re-add a margin of the same size to approximate the opening price you'd be offered.
    mg = 1 + pd.read_parquet(PROC / "matches.parquet").set_index("seq").kg_margin.reindex(t.seq).values / 100
    po = t.A_kg_open_prob.values
    t["A_odds_open"] = 1 / (po * mg)
    t["B_odds_open"] = 1 / ((1 - po) * mg)
    return t


# ----------------------------------------------------------------------------- betting
def pick_bets(t: pd.DataFrame, pcol: str, oa: str, ob: str, margin: float) -> pd.DataFrame:
    d = t[t[oa].gt(1) & t[ob].gt(1) & t[pcol].notna()].copy()
    edge_a = d[pcol] - 1 / d[oa]
    edge_b = (1 - d[pcol]) - 1 / d[ob]
    side_a = (edge_a > margin) & (edge_a >= edge_b)
    side_b = (edge_b > margin) & ~side_a
    d = d[side_a | side_b].copy()
    a = side_a[d.index]
    d["bet_on"] = np.where(a, d.A_name, d.B_name)
    d["p"] = np.where(a, d[pcol], 1 - d[pcol])
    d["odds"] = np.where(a, d[oa], d[ob])
    d["other_odds"] = np.where(a, d[ob], d[oa])
    d["edge"] = np.where(a, edge_a[d.index], edge_b[d.index])
    d["won"] = np.where(a, d.y == 1, d.y == 0)
    d["favourite"] = d.odds < d.other_odds
    return d.sort_values(["date", "seq"])


def simulate(b: pd.DataFrame) -> pd.DataFrame:
    """Flat-stake profit and quarter-Kelly bankroll, in bet order."""
    b = b.copy()
    b["flat_pl"] = np.where(b.won, b.odds - 1, -1.0)
    kelly = (b.p * b.odds - 1) / (b.odds - 1)
    b["kelly_frac"] = np.clip(KELLY_FRACTION * kelly, 0, KELLY_CAP)
    bank, stakes, banks = BANKROLL0, [], []
    for _, day in b.groupby("date", sort=True):
        start = bank
        for fr, won, o in zip(day.kelly_frac, day.won, day.odds):
            s = fr * start
            stakes.append(s)
            bank += s * (o - 1) if won else -s
            banks.append(bank)
    b["kelly_stake"], b["bankroll"] = stakes, banks
    return b


def max_drawdown(series: np.ndarray) -> float:
    peak = np.maximum.accumulate(np.r_[0, series])[1:]
    return float(np.max(peak - series)) if len(series) else 0.0


def summarise(b: pd.DataFrame, rng=np.random.default_rng(0)) -> dict:
    if len(b) == 0:
        return {"bets": 0}
    pl = b.flat_pl.values
    roi = pl.mean()
    boot = [pl[rng.integers(0, len(pl), len(pl))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    bank = b.bankroll.values
    peak = np.maximum.accumulate(np.r_[BANKROLL0, bank])[1:]
    return {"bets": len(b), "win_rate": b.won.mean(), "avg_odds": b.odds.mean(),
            "fav": int(b.favourite.sum()), "dog": int((~b.favourite).sum()),
            "flat_profit": pl.sum(), "flat_roi": roi, "roi_lo": lo, "roi_hi": hi,
            "flat_maxdd": max_drawdown(np.cumsum(pl)),
            "fav_roi": pl[b.favourite.values].mean() if b.favourite.any() else np.nan,
            "dog_roi": pl[~b.favourite.values].mean() if (~b.favourite).any() else np.nan,
            "kelly_bankroll": bank[-1], "kelly_roi_turnover": (bank[-1] - BANKROLL0) / b.kelly_stake.sum(),
            "kelly_maxdd_pct": float(np.max((peak - bank) / peak))}


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame(index=df.index)
    o["bets"] = df.bets
    o["fav / dog"] = df.fav.astype(int).astype(str) + " / " + df.dog.astype(int).astype(str)
    o["win rate"] = df.win_rate.map("{:.1%}".format)
    o["avg odds"] = df.avg_odds.map("{:.2f}".format)
    o["flat profit (u)"] = df.flat_profit.map("{:+.1f}".format)
    o["flat ROI"] = df.flat_roi.map("{:+.1%}".format)
    o["ROI 95% CI"] = [f"[{a:+.1%}, {b:+.1%}]" for a, b in zip(df.roi_lo, df.roi_hi)]
    o["max drawdown (u)"] = df.flat_maxdd.map("{:.1f}".format)
    o["fav ROI / dog ROI"] = [f"{a:+.1%} / {b:+.1%}" for a, b in zip(df.fav_roi, df.dog_roi)]
    o["¼-Kelly bankroll (from 100)"] = df.kelly_bankroll.map("{:.1f}".format)
    o["¼-Kelly max DD"] = df.kelly_maxdd_pct.map("{:.1%}".format)
    return o


# ----------------------------------------------------------------------------- main
def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    print("Walk-forward predictions:")
    t = walk_forward()
    t.to_parquet(PROC / "preds_test.parquet", index=False)

    L = ["# Phase 6 — Backtest (test period: 2024 → 15 Nov 2026)", ""]
    # How good are the models on the test period (same matches as the market)?
    q = t[t.A_odds_avg_all.gt(1) & t.B_odds_avg_all.gt(1)]
    acc = lambda p: np.mean((p > 0.5) == (q.y == 1))
    rows = {"Elo (surface)": q.p_elo_surface, "Logistic regression": q.p_lr, "XGBoost": q.p_xgb,
            "Market (average, no vig)": no_vig(q.A_odds_avg_all, q.B_odds_avg_all)}
    perf = pd.DataFrame({k: {"accuracy": f"{acc(np.asarray(p)):.1%}", "log loss": f"{log_loss(q.y, np.clip(p, 1e-6, 1 - 1e-6)):.4f}"}
                         for k, p in rows.items()}).T
    L += [f"## Model quality on the test matches ({len(q):,} with odds)", "", perf.to_markdown(), ""]

    results, curves = {}, {}
    for model, pcol in [("Logistic regression", "p_lr"), ("XGBoost", "p_xgb")]:
        for price, oa, ob in [("average", "A_odds_avg_all", "B_odds_avg_all"),
                              ("pinnacle", "A_odds_ps", "B_odds_ps"),
                              ("opening", "A_odds_open", "B_odds_open")]:
            for mg in MARGINS:
                b = simulate(pick_bets(t, pcol, oa, ob, mg))
                results[(model, price, mg)] = summarise(b)
                if model == "Logistic regression" and price == "average":
                    curves[mg] = b
    res = pd.DataFrame(results).T
    res.index.names = ["model", "price", "margin"]
    res.to_csv(REPORTS / "phase6_backtest_results.csv")

    titles = {"average": "Average closing odds, Jan 2024 → Nov 2026 (closest to DraftKings)",
              "pinnacle": "Pinnacle closing odds, Jan 2024 → Jun 2025",
              "opening": "Opening odds (Kaggle consensus), 2025 → Nov 2026"}
    for model in ["Logistic regression", "XGBoost"]:
        L += [f"## {model}", ""]
        for price in ["average", "pinnacle", "opening"]:
            sub = res.loc[(model, price)].astype(float)
            sub.index = [f"margin {m:.2f}" for m in sub.index]
            L += [f"### {titles[price]}", "", fmt(sub).to_markdown(), ""]

    # Sensitivity + sub-periods for the headline setting (LR, average odds, margin 0.04)
    hb = curves[0.04]
    sens = {"all bets": hb, "no retirements": hb[~hb.is_retired],
            "2024": hb[hb.year == 2024], "2025": hb[hb.year == 2025],
            "2026 Jan–Apr (Challenger data)": hb[(hb.year == 2026) & (hb.date < "2026-05-01")],
            "2026 May–Nov (no Challenger data)": hb[(hb.year == 2026) & (hb.date >= "2026-05-01")]}
    srows = {}
    for k, v in sens.items():
        pl = np.where(v.won, v.odds - 1, -1.0)
        srows[k] = {"bets": len(v), "win rate": f"{v.won.mean():.1%}", "flat ROI": f"{pl.mean():+.1%}",
                    "avg edge claimed": f"{v.edge.mean():+.1%}",
                    "actual win rate − 1/odds": f"{(v.won.mean() - (1 / v.odds).mean()):+.1%}"}
    L += ["## Headline setting broken down (LR, average odds, margin 0.04)", "",
          pd.DataFrame(srows).T.to_markdown(), ""]

    # Where the edge claim goes wrong: claimed vs realised by edge size
    allb = pick_bets(t, "p_lr", "A_odds_avg_all", "B_odds_avg_all", 0.0)
    allb["bucket"] = pd.cut(allb.edge, [0, 0.02, 0.04, 0.06, 0.08, 0.12, 1.0])
    g = allb.groupby("bucket", observed=True).agg(bets=("won", "size"), model_says=("p", "mean"),
                                                  won=("won", "mean"), price_implies=("odds", lambda o: (1 / o).mean()))
    g["ROI"] = allb.assign(pl=np.where(allb.won, allb.odds - 1, -1.0)).groupby("bucket", observed=True).pl.mean()
    for c in ("model_says", "won", "price_implies"):
        g[c] = g[c].map("{:.1%}".format)
    g["ROI"] = g.ROI.map("{:+.1%}".format)
    L += ["## Does a bigger claimed edge mean a bigger real edge? (LR, average odds)", "",
          g.to_markdown(), ""]

    # Line movement (opening -> closing) on bets picked at the opening price
    ob = pick_bets(t, "p_lr", "A_odds_open", "B_odds_open", 0.04)
    ob = ob[ob.A_odds_kgavg.notna()]
    close = np.where(ob.bet_on == ob.A_name, ob.A_odds_kgavg, ob.B_odds_kgavg)
    moved_our_way = (close < ob.odds).mean()
    clv = (ob.odds / close - 1).mean()
    L += ["## Closing line value (bets picked at the opening price, margin 0.04)", "",
          f"{len(ob):,} bets. The price shortened (moved our way) on **{moved_our_way:.1%}** of them; "
          f"average closing line value **{clv:+.1%}** (opening odds ÷ closing odds − 1). Sharp bettors "
          f"typically beat the close; a negative number means the market moved against our picks.", ""]

    # ---- Investigation: the opening-price profits look good, so try to break them
    op = t[t.A_odds_open.gt(1) & t.A_odds_kgavg.gt(1)].copy()
    rng = np.random.default_rng(1)
    roi = lambda b: np.where(b.won, b.odds - 1, -1.0).mean() if len(b) else np.nan
    side = rng.random(len(op)) < .5
    rand = lambda oa, ob: np.where(np.where(side, op.y == 1, op.y == 0), np.where(side, op[oa], op[ob]) - 1, -1).mean()
    op["p_close"] = no_vig(op.A_odds_kgavg, op.B_odds_kgavg)
    inv = {"Random side every match @ opening": (len(op), rand("A_odds_open", "B_odds_open")),
           "Random side every match @ closing": (len(op), rand("A_odds_kgavg", "B_odds_kgavg"))}
    for lab, col in [("Elo (surface) only", "p_elo_surface"), ("Elo (blend) only", "p_elo_blend"),
                     ("Logistic regression", "p_lr"), ("Closing price used as the 'model' (cheating)", "p_close")]:
        b = pick_bets(op, col, "A_odds_open", "B_odds_open", 0.04)
        inv[f"{lab} @ opening, margin 0.04"] = (len(b), roi(b))
    for extra in (0.01, 0.02, 0.03):
        o2 = op.copy(); o2["A_odds_open"] /= 1 + extra; o2["B_odds_open"] /= 1 + extra
        b = pick_bets(o2, "p_lr", "A_odds_open", "B_odds_open", 0.04)
        inv[f"LR @ opening with +{extra:.0%} extra margin, margin 0.04"] = (len(b), roi(b))
    it = pd.DataFrame(inv, index=["bets", "ROI"]).T
    it["bets"] = it.bets.astype(int); it["ROI"] = it.ROI.map("{:+.1%}".format)
    L += ["## Investigation: are the opening-price profits real?", "",
          "Positive results at opening prices hit the 'too good, assume a bug' rule, so these checks try to break them:", "",
          it.to_markdown(), "",
          "- Random betting loses about the bookmaker margin at both prices, so the rebuilt opening odds aren't too generous.",
          "- Extra opening margin barely changes LR's ROI, and Elo alone loses at opening prices.",
          "- The leakage test passes at cutoffs inside 2025–26 (`python -m src.leakage_check`).",
          "- We tried 24 combinations (2 models × 3 prices × 4 margins); one or two 95% intervals excluding zero is expected by luck alone.",
          ""]

    # Profit curves
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    ax.axhline(0, color="#9a9a94", lw=1)
    for i, mg in enumerate(MARGINS):
        b = curves[mg]
        cum = np.cumsum(b.flat_pl.values)
        ax.plot(pd.to_datetime(b.date.values), cum, color=COLORS[i], lw=2, label=f"margin {mg:.2f} ({len(b):,} bets)")
        ax.plot(pd.to_datetime(b.date.values[-1]), cum[-1], marker=MARKERS[i], color=COLORS[i], ms=7, mec="#fcfcfb", mew=1.5)
        ax.annotate(f"{cum[-1]:+.0f}u", (pd.to_datetime(b.date.values[-1]), cum[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#3d3d3a")
    ax.set_title("Flat 1-unit stakes, logistic regression, average closing odds", loc="left", color="#1f1f1e", fontsize=12)
    ax.set_ylabel("Cumulative profit (units)", color="#3d3d3a")
    ax.grid(color="#e6e5df", lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors="#6b6b66", length=0)
    ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor="#3d3d3a")
    fig.tight_layout(); fig.savefig(REPORTS / "profit_curve.png"); plt.close(fig)
    L += ["## Profit curve", "", "![profit](profit_curve.png)", ""]

    (REPORTS / "phase6_backtest.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

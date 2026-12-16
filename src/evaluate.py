"""Phase 5: evaluate the models on validation (2022-23) against the betting market.

The market's probability: take the odds, turn each into 1/odds, then divide by the
sum. That removes the vig (bookmaker margin), so the two probabilities add to 1.
  odds 1.55 / 2.55 -> 0.645 / 0.392 (sums to 1.037) -> 0.622 / 0.378

All comparisons use the SAME matches (rows where Pinnacle odds exist), so
nobody gets an easier set of matches.

Calibration: sort predictions into bins (50-55%, 55-60%, ...) and check how often
the predicted player actually won in each bin. A calibrated model's 65% picks
win about 65% of the time; points then sit on the diagonal.

Usage:  python -m src.evaluate
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.elo import PROC

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# Reference categorical palette (validated: light surface, slots blue/orange/aqua/violet)
COLORS = {"Elo (surface)": "#2a78d6", "Logistic regression": "#eb6834",
          "XGBoost": "#1baf7a", "Market (Pinnacle, no vig)": "#6250d6"}
MARKERS = {"Elo (surface)": "o", "Logistic regression": "s", "XGBoost": "^", "Market (Pinnacle, no vig)": "D"}


def no_vig(oa, ob):
    ia, ib = 1 / np.asarray(oa, float), 1 / np.asarray(ob, float)
    return ia / (ia + ib)


def metrics(p, y) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return {"accuracy": np.mean((p > 0.5) == (y == 1)),
            "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
            "brier": np.mean((p - y) ** 2)}


def calibration(p, y, edges=np.arange(0, 1.0001, 0.1)):
    """Fold to the favourite's side (P >= 0.5) so each bin has plenty of matches."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    fav_p = np.where(p >= 0.5, p, 1 - p)
    fav_won = np.where(p >= 0.5, y, 1 - y)
    edges = np.arange(0.5, 1.0001, 0.05)
    b = np.clip(np.digitize(fav_p, edges) - 1, 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        m = b == i
        if m.sum() >= 30:
            rows.append({"bin": f"{edges[i]:.0%}–{edges[i + 1]:.0%}", "n": int(m.sum()),
                         "predicted": fav_p[m].mean(), "actual": fav_won[m].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    v = pd.read_parquet(PROC / "preds_val.parquet")
    v = v[v[["A_odds_ps", "B_odds_ps", "A_odds_avg", "B_odds_avg"]].notna().all(axis=1)].copy()
    v["p_market"] = no_vig(v.A_odds_ps, v.B_odds_ps)
    v["p_market_avg"] = no_vig(v.A_odds_avg, v.B_odds_avg)
    models = {"Elo (surface)": "p_elo_surface", "Elo (blend)": "p_elo_blend",
              "Logistic regression": "p_lr", "XGBoost": "p_xgb",
              "Market (Pinnacle, no vig)": "p_market", "Market (average, no vig)": "p_market_avg"}
    res = pd.DataFrame({k: metrics(v[c], v.y) for k, c in models.items()}).T
    gap = res.log_loss - res.loc["Market (Pinnacle, no vig)", "log_loss"]
    res["log loss vs Pinnacle"] = gap

    # Bootstrap: is LR / XGB really better than Elo, and how far behind the market?
    rng = np.random.default_rng(0)
    def ll(p, y): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    L = {k: ll(v[c].values, v.y.values) for k, c in models.items()}
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(v), len(v))
        boot.append({k: L[k][i].mean() for k in L})
    boot = pd.DataFrame(boot)
    ci = lambda a, b: np.percentile(boot[a] - boot[b], [2.5, 97.5])

    # Calibration plot
    REPORTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    ax.plot([0.5, 1], [0.5, 1], color="#9a9a94", lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(0.905, 0.955, "perfect calibration", rotation=45, color="#6b6b66", fontsize=8.5, ha="center")
    cal_tables = {}
    for name in ["Elo (surface)", "Logistic regression", "XGBoost", "Market (Pinnacle, no vig)"]:
        c = calibration(v[models[name]], v.y)
        cal_tables[name] = c
        ax.plot(c.predicted, c.actual, color=COLORS[name], lw=2, marker=MARKERS[name], ms=6.5,
                mec="#fcfcfb", mew=1.5, label=name, zorder=3)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Predicted win probability of the favourite", color="#3d3d3a")
    ax.set_ylabel("How often the favourite actually won", color="#3d3d3a")
    ax.set_title(f"Calibration on validation, 2022–23 ({len(v):,} matches)", color="#1f1f1e", loc="left", fontsize=12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(color="#e6e5df", lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors="#6b6b66", length=0)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5, labelcolor="#3d3d3a")
    fig.tight_layout(); fig.savefig(REPORTS / "calibration_val.png"); plt.close(fig)

    # Report
    t = res[["accuracy", "log_loss", "brier", "log loss vs Pinnacle"]].copy()
    t["accuracy"] = t.accuracy.map("{:.1%}".format)
    for c in ("log_loss", "brier"): t[c] = t[c].map("{:.4f}".format)
    t["log loss vs Pinnacle"] = t["log loss vs Pinnacle"].map("{:+.4f}".format)
    L_ = ["# Phase 5 — Models vs the market (validation 2022–23)", "",
          f"{len(v):,} validation matches with Pinnacle and average closing odds. Every row below is scored on the same matches.", "",
          t.to_markdown(), "",
          "## Are the differences real? (bootstrap 95% intervals for the log-loss difference)", ""]
    for a, b in [("Logistic regression", "Elo (surface)"), ("XGBoost", "Elo (surface)"),
                 ("XGBoost", "Logistic regression"), ("Logistic regression", "Market (Pinnacle, no vig)"),
                 ("XGBoost", "Market (Pinnacle, no vig)")]:
        lo, hi = ci(a, b)
        L_.append(f"- {a} minus {b}: [{lo:+.4f}, {hi:+.4f}]" + ("  ← clearly different" if lo > 0 or hi < 0 else "  ← can't tell apart"))
    L_ += ["", "Negative = the first one is better.", "", "## Calibration", "", "![calibration](calibration_val.png)", ""]
    for name, c in cal_tables.items():
        cc = c.copy(); cc["predicted"] = cc.predicted.map("{:.1%}".format); cc["actual"] = cc.actual.map("{:.1%}".format)
        L_ += [f"**{name}**", "", cc.to_markdown(index=False), ""]
    (REPORTS / "phase5_models.md").write_text("\n".join(L_))
    print("\n".join(L_))


if __name__ == "__main__":
    main()

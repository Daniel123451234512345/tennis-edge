"""Leakage tests: cut the data off at a date and confirm that everything computed
for matches BEFORE that date is identical. If deleting the future changes a
past value, that value was using the future. That's leakage.

Usage:  python -m src.leakage_check
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import elo as E
from src import features as F

CUTS = ["2015-06-01", "2020-01-01", "2024-03-01", "2026-07-01"]


def check_elo(m: pd.DataFrame, extra: pd.DataFrame) -> bool:
    full = pd.read_parquet(E.PROC / "elo.parquet").set_index("seq")
    ok = True
    for c in CUTS:
        cut = pd.Timestamp(c)
        pre, *_ = E.run(m[m.tourney_dt < cut], extra=extra[extra.tourney_dt < cut])
        b = pre.set_index("seq")
        diff = float(np.nanmax(np.abs(full.loc[b.index].values - b.values)))
        print(f"Elo  cut {c}: {len(b):,} rows, max diff {diff}  {'PASS' if diff == 0 else 'FAIL'}")
        ok &= diff == 0
    return ok


def check_features(m: pd.DataFrame, extra: pd.DataFrame) -> bool:
    """Rebuild features from scratch on truncated data; past rows must be unchanged."""
    full = pd.read_parquet(E.PROC / "features.parquet").set_index("seq")
    cols = F.FEATURES + ["y", "A_pid", "B_pid", "p_elo_blend"]
    ok = True
    for c in CUTS:
        cut = pd.Timestamp(c)
        mt, et = m[m.tourney_dt < cut], extra[extra.tourney_dt < cut]
        pre, *_ = E.run(mt, extra=et)
        f = F.build(mt, et, pre).set_index("seq")
        f = f.loc[f.index.intersection(full.index)]
        a, b = full.loc[f.index, cols], f[cols]
        bad = [col for col in cols if not a[col].equals(b[col]) and not np.allclose(
            a[col].astype(float), b[col].astype(float), equal_nan=True, rtol=0, atol=1e-12)
               if col not in ("A_pid", "B_pid")] + [col for col in ("A_pid", "B_pid") if not a[col].equals(b[col])]
        print(f"Features cut {c}: {len(f):,} rows x {len(cols)} cols  "
              f"{'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}")
        ok &= not bad
    return ok


def main() -> None:
    m = pd.read_parquet(E.PROC / "matches.parquet")
    extra = E.load_extra()
    ok = check_elo(m, extra)
    ok &= check_features(m, extra)
    print("\nALL PASS" if ok else "\nLEAKAGE FOUND")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

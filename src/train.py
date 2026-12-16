"""Phase 5: train the models.

Splits (by TIME, never random):
  train       2010-2021   fit the models
  validation  2022-2023   choose settings, compare models, check calibration
  test        2024+       untouched until the Phase 6 backtest

Models
  1. Elo baseline   P = Elo win probability from surface Elo. No fitting at all.
  2. Logistic reg.  A weighted sum of the feature gaps, squashed to 0-1.
  3. XGBoost        Many small decision trees added together; can learn
                    interactions (e.g. "rust matters more for older players").

Symmetry: swapping A and B must give P(A) -> 1 - P(A).
  - Logistic regression gets it for free: it only sees A-minus-B gaps and has no intercept.
  - XGBoost doesn't, so we (a) train on every match twice, once from each side,
    and (b) predict both ways and average: P = (p(A,B) + 1 - p(B,A)) / 2.

Usage:  python -m src.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from src.elo import PROC

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

TRAIN_YEARS, VAL_YEARS = (2010, 2021), (2022, 2023)

# Antisymmetric features (flip sign when A and B swap) -> logistic regression
LR_FEATS = ["d_elo", "d_selo", "d_log_n", "d_serve", "d_return", "d_form10", "d_form20",
            "d_m7", "d_sets7", "d_m14", "d_sets14", "d_log_days", "h2h_c", "d_age",
            "d_blend_bo5", "d_blend_young", "d_log_days_x_age"]
# XGBoost also gets symmetric context it can combine with the gaps
XGB_FEATS = ["d_elo", "d_selo", "d_blend", "d_log_n", "d_serve", "d_return", "d_matchup",
             "d_form10", "d_form20", "d_m7", "d_sets7", "d_m14", "d_sets14", "d_log_days",
             "h2h_c", "h2h_n", "d_age", "A_age", "B_age", "round_rank", "best_of",
             "surf_Hard", "surf_Clay", "surf_Grass", "lvl_G", "lvl_M", "lvl_A", "lvl_F", "lvl_D", "lvl_O",
             "min_n"]
# How each feature changes when A and B swap
SWAP_NEG = [c for c in XGB_FEATS if c.startswith("d_")] + ["h2h_c"]
SWAP_PAIRS = [("A_age", "B_age")]


def prepare(f: pd.DataFrame) -> pd.DataFrame:
    """Derived columns. All built from pre-match features only."""
    f = f.copy()
    f["h2h_c"] = f.h2h - 0.5
    bo5 = (f.best_of == 5).astype(float)
    f["d_blend_bo5"] = f.d_blend * bo5                 # favourites win more often over 5 sets
    young = np.minimum(np.log1p(f.A_n), np.log1p(f.B_n))
    f["min_n"] = np.minimum(f.A_n, f.B_n)
    f["d_blend_young"] = f.d_blend / (1 + young)       # Elo gap is less reliable for newcomers
    f["d_log_days_x_age"] = f.d_log_days * (f.A_age.fillna(27) + f.B_age.fillna(27)) / 54
    for s in ("Hard", "Clay", "Grass"):
        f[f"surf_{s}"] = (f.surface == s).astype(float)
    for lv in ("G", "M", "A", "F", "D", "O"):
        f[f"lvl_{lv}"] = (f.level == lv).astype(float)
    f["d_age"] = f.d_age.fillna(0)
    return f


def flip(X: pd.DataFrame) -> pd.DataFrame:
    """The same matches seen from the other side."""
    Y = X.copy()
    for c in SWAP_NEG:
        if c in Y:
            Y[c] = -Y[c]
    for a, b in SWAP_PAIRS:
        if a in Y:
            Y[a], Y[b] = X[b].values, X[a].values
    return Y


def split(f: pd.DataFrame):
    tr = f[f.year.between(*TRAIN_YEARS)]
    va = f[f.year.between(*VAL_YEARS)]
    return tr, va


# ----------------------------------------------------------------------------- LR
def fit_lr(tr: pd.DataFrame, C: float):
    scaler = StandardScaler(with_mean=False).fit(tr[LR_FEATS])   # no centring keeps it antisymmetric
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    lr.fit(scaler.transform(tr[LR_FEATS]), tr.y)
    return scaler, lr


def predict_lr(model, f: pd.DataFrame) -> np.ndarray:
    scaler, lr = model
    return lr.predict_proba(scaler.transform(f[LR_FEATS]))[:, 1]


# ----------------------------------------------------------------------------- XGB
def _aug(f: pd.DataFrame):
    X = f[XGB_FEATS]
    return pd.concat([X, flip(X)], ignore_index=True), np.r_[f.y.values, 1 - f.y.values]


def fit_xgb(tr: pd.DataFrame, params: dict, n_estimators: int, va: pd.DataFrame | None = None):
    Xtr, ytr = _aug(tr)
    model = xgb.XGBClassifier(n_estimators=n_estimators, objective="binary:logistic",
                              eval_metric="logloss", tree_method="hist", random_state=0,
                              early_stopping_rounds=100 if va is not None else None, **params)
    if va is not None:
        Xva, yva = _aug(va)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    else:
        model.fit(Xtr, ytr, verbose=False)
    return model


def predict_xgb(model, f: pd.DataFrame) -> np.ndarray:
    X = f[XGB_FEATS]
    p, q = model.predict_proba(X)[:, 1], model.predict_proba(flip(X))[:, 1]
    return (p + 1 - q) / 2


# ----------------------------------------------------------------------------- main
def main() -> None:
    MODELS.mkdir(exist_ok=True)
    f = prepare(pd.read_parquet(PROC / "features.parquet"))
    tr, va = split(f)
    print(f"train {len(tr):,} rows ({TRAIN_YEARS[0]}-{TRAIN_YEARS[1]}) | validation {len(va):,} rows "
          f"({VAL_YEARS[0]}-{VAL_YEARS[1]}) | test rows kept aside: {(f.year > VAL_YEARS[1]).sum():,}")

    # Logistic regression: choose regularisation strength C on validation log loss
    lr_scores = {}
    for C in (0.001, 0.01, 0.1, 1.0, 10.0):
        lr_scores[C] = log_loss(va.y, predict_lr(fit_lr(tr, C), va))
    best_C = min(lr_scores, key=lr_scores.get)
    lr_model = fit_lr(tr, best_C)
    print("LR  C -> val log loss:", {k: round(v, 4) for k, v in lr_scores.items()}, "best", best_C)

    # XGBoost: small grid; number of trees picked by early stopping on validation
    grid = [dict(max_depth=d, min_child_weight=mcw, learning_rate=0.03, subsample=0.8,
                 colsample_bytree=0.8, reg_lambda=5.0)
            for d in (2, 3, 4) for mcw in (20, 100)]
    best = None
    for params in grid:
        mdl = fit_xgb(tr, params, 3000, va)
        ll = log_loss(va.y, predict_xgb(mdl, va))
        print(f"XGB {params['max_depth']=} {params['min_child_weight']=}: trees {mdl.best_iteration + 1}, val log loss {ll:.4f}")
        if best is None or ll < best[0]:
            best = (ll, params, mdl.best_iteration + 1, mdl)
    _, xgb_params, xgb_trees, xgb_model = best

    # Save models + settings (Phase 6 refits these exact settings on 2010-2023)
    joblib.dump(lr_model, MODELS / "lr.joblib")
    xgb_model.save_model(MODELS / "xgb.json")
    cfg = {"lr_C": best_C, "lr_features": LR_FEATS, "xgb_params": xgb_params,
           "xgb_trees": xgb_trees, "xgb_features": XGB_FEATS,
           "train_years": TRAIN_YEARS, "val_years": VAL_YEARS}
    (MODELS / "config.json").write_text(json.dumps(cfg, indent=2))

    out = va[["seq", "date", "year", "y", "surface", "level", "A_name", "B_name", "p_elo_surface",
              "p_elo_blend", "A_odds_ps", "B_odds_ps", "A_odds_avg", "B_odds_avg", "odds_src"]].copy()
    out["p_lr"] = predict_lr(lr_model, va)
    out["p_xgb"] = predict_xgb(xgb_model, va)
    out.to_parquet(PROC / "preds_val.parquet", index=False)

    coef = pd.Series(lr_model[1].coef_[0], index=LR_FEATS).sort_values(key=abs, ascending=False)
    coef.to_frame("coef (per 1 std dev)").to_csv(MODELS / "lr_coefficients.csv")
    imp = pd.Series(xgb_model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    imp.to_frame("gain").to_csv(MODELS / "xgb_importance.csv")
    print("saved models/ and data/processed/preds_val.parquet")


if __name__ == "__main__":
    main()

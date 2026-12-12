"""Relative-return model: "will this stock beat the MEDIAN stock tomorrow?" plus a 5-day volatility forecast.

Why this exists (see EXPERIMENT_RESULTS.md, experiment C and V)
* Next-day *direction* shows no demonstrated edge. The *cross-sectional* question is easier because the market-wide
  move cancels out: held-out test ROC-AUC 0.530 (95% CI 0.521-0.539), rank-IC 0.051, positive in 7/7 yearly folds.
* Volatility clusters, so a 5-day volatility forecast is genuinely useful for risk sizing (R2 0.17 vs 0.09 naive).

What the numbers mean
* prob_outperform = estimated probability that the stock's next-day return is above the same-day median stock.
  It is a RANKING signal. It says nothing about whether the stock goes up or down in absolute terms.
* The edge is small and, after realistic costs, did not produce a profitable long-only strategy (see backtests).
* The final model is refit on all labelled history; its held-out numbers are the ones measured BEFORE that refit
  (stored in the bundle as `heldout`). Not financial advice.

Usage:  python relative_model.py            # trains and writes models/relative_model.joblib
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from experiments_v3 import MARKET_FEATURES, add_market_features, add_targets_v3
from features import build_features_v2, feature_names
from preprocessing import chronological_split, prepare_panel, prune_correlated

logger = logging.getLogger("tradevision.relative")
SEED = 42
BUNDLE = "relative_model.joblib"
DEFAULT_CLF_PARAMS = {"num_leaves": 8, "learning_rate": 0.05, "subsample": 1.0, "subsample_freq": 1,
                      "colsample_bytree": 0.5, "min_child_samples": 300, "reg_lambda": 1}
DEFAULT_VOL_PARAMS = {"num_leaves": 8, "learning_rate": 0.06, "min_child_samples": 200}
DISCLAIMER = ("Relative ranking for research and education only. A small, noisy statistical edge, not a trading "
              "recommendation and not financial advice.")


def _heldout_from_experiments(models_dir: str) -> tuple[dict, dict, dict, dict]:
    """Pull the held-out numbers and chosen hyper-parameters recorded by experiments_v3.py (if present)."""
    p = os.path.join(models_dir, "experiments_v3.json")
    if not os.path.exists(p):
        return DEFAULT_CLF_PARAMS, DEFAULT_VOL_PARAMS, {}, {}
    with open(p) as fh:
        ex = json.load(fh)["experiments"]
    c = ex["C_rel_1d_market_features"]
    sel = c["selected_on_validation"]
    clf_params = dict(DEFAULT_CLF_PARAMS)
    if sel == "LightGBM":
        clf_params.update(c["models"]["LightGBM"]["best_params"])
    cm = c["models"][sel]
    held = {"selected_model_in_experiment": sel, "test_roc_auc": cm["test"]["roc_auc"],
            "test_accuracy": cm["test"]["accuracy"], "test_roc_auc_ci95": cm["test_roc_auc_ci95"],
            "test_rank_ic": cm["test_rank_ic"], "test_rank_ic_tstat": cm["test_rank_ic_tstat"],
            "majority_accuracy_test": c["majority_accuracy_test"]}
    v = ex["V_volatility_5d"]
    vol_held = {"test_r2_model": v["test_r2_model"], "test_r2_naive_current_vol": v["test_r2_naive_current_vol"]}
    return clf_params, dict(v["params"]), held, vol_held


def build_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Features v2 + market/cross-sectional features + all targets (targets are NaN on the newest rows)."""
    return add_targets_v3(add_market_features(build_features_v2(prepare_panel(raw))))


def train(data_path: str, models_dir: str = "models") -> dict:
    t0 = time.time()
    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = build_frame(raw)
    feats_all = feature_names() + MARKET_FEATURES
    clf_params, vol_params, held, vol_held = _heldout_from_experiments(models_dir)

    lab = df.dropna(subset=["y_rel_1d"]).sort_values(["timestamp", "Stock"]).reset_index(drop=True)
    tr_m, _, _, _ = chronological_split(lab, horizon=5)
    feats = prune_correlated(lab.loc[tr_m, feats_all], 0.95)          # same pruning rule as the experiment (train only)
    lab = lab.dropna(subset=feats)
    clf = LGBMClassifier(n_estimators=200, n_jobs=2, random_state=SEED, verbose=-1, **clf_params)
    clf.fit(lab[feats].values, lab["y_rel_1d"].astype(int).values)

    vlab = df.dropna(subset=["y_logvol_5"] + feats).sort_values(["timestamp", "Stock"])
    vol = LGBMRegressor(n_estimators=250, n_jobs=2, random_state=SEED, verbose=-1, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.7, **vol_params)
    vol.fit(vlab[feats].values, vlab["y_logvol_5"].values)

    bundle = {"clf": clf, "vol": vol, "features": feats, "clf_params": clf_params, "vol_params": vol_params,
              "trained_through": str(lab["timestamp"].max().date()), "n_rows_clf": int(len(lab)),
              "n_rows_vol": int(len(vlab)), "heldout": held, "heldout_vol": vol_held,
              "version": time.time(), "disclaimer": DISCLAIMER}
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(bundle, os.path.join(models_dir, BUNDLE))
    logger.info("trained relative model on %d rows in %.0fs", len(lab), time.time() - t0)
    return {k: v for k, v in bundle.items() if k not in ("clf", "vol")}


def load_bundle(models_dir: str = "models") -> dict:
    p = os.path.join(models_dir, BUNDLE)
    if not os.path.exists(p):
        raise FileNotFoundError("No relative model. Run: python relative_model.py")
    return joblib.load(p)


def predict_latest_relative(raw: pd.DataFrame, bundle: dict | None = None, min_universe_frac: float = 0.7,
                            quantile: float = 0.2) -> tuple[pd.DataFrame, dict]:
    """Score every stock on the latest date that most of the universe has traded.

    Cross-sectional features (market averages, ranks) need the whole universe on the SAME date, so stocks whose
    latest bar is older than that date are not scored; they are reported in the returned info as `stale`.
    """
    b = bundle or load_bundle()
    full = build_frame(raw)
    counts = full.groupby("timestamp")["Stock"].nunique()
    n_universe = full["Stock"].nunique()
    ok = counts[counts >= min_universe_frac * n_universe]
    if ok.empty:
        raise ValueError("No date where enough of the universe has data")
    as_of = ok.index.max()
    day = full[full["timestamp"] == as_of].copy()
    feats = b["features"]
    day = day.dropna(subset=feats)
    if len(day) < 10:
        raise ValueError("Too few stocks with complete features on the latest date")
    day["prob_outperform"] = b["clf"].predict_proba(day[feats].values)[:, 1]
    day["rank_pct"] = day["prob_outperform"].rank(pct=True)                       # 1.0 = most likely to outperform
    day["rank"] = day["prob_outperform"].rank(ascending=False, method="first").astype(int)
    day["relative_signal"] = np.where(day["rank_pct"] > 1 - quantile, "OUTPERFORM",
                                      np.where(day["rank_pct"] <= quantile, "UNDERPERFORM", "NEUTRAL"))
    daily_vol = np.exp(b["vol"].predict(day[feats].values))                       # forecast of next-5-day realised daily vol
    day["pred_vol_5d_daily"] = daily_vol
    day["pred_vol_5d_annualized"] = daily_vol * np.sqrt(252)
    day["vol_vs_current"] = day["pred_vol_5d_daily"] / day["vol_std_20"].replace(0, np.nan)
    cols = ["Stock", "timestamp", "close", "prob_outperform", "rank", "rank_pct", "relative_signal",
            "pred_vol_5d_daily", "pred_vol_5d_annualized", "vol_vs_current"]
    out = day[cols].sort_values("rank").reset_index(drop=True)
    latest_by_stock = full.groupby("Stock")["timestamp"].max()
    info = {"as_of": str(as_of.date()), "n_scored": int(len(out)), "n_universe": int(n_universe),
            "stale": sorted(latest_by_stock[latest_by_stock < as_of].index.tolist()),
            "trained_through": b["trained_through"], "heldout": b["heldout"], "heldout_vol": b["heldout_vol"],
            "quantile": quantile, "disclaimer": DISCLAIMER}
    return out, info


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = next((p for p in ["data/processed/stocks.csv", "combined_stocks_fixed.csv"] if os.path.exists(p)), None)
    if data is None:
        sys.exit("No dataset. Run: python data_collection.py")
    meta = train(data)
    print(json.dumps(meta, indent=2, default=str))
    raw = pd.read_csv(data, parse_dates=["timestamp"])
    preds, info = predict_latest_relative(raw)
    print(preds.head(5).to_string())
    print({k: v for k, v in info.items() if k not in ("heldout", "heldout_vol")})

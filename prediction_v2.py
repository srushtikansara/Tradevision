"""Prediction engine v2: probabilities from the Phase 5 model on features v2, with transparent signals.

What the numbers mean (read this before trusting a signal)
* prob_up        = model's estimated probability that the NEXT trading day's close is above today's.
* signal_strength= |prob_up - 0.5| * 2 in [0, 1]; how far the probability is from a coin flip.
                   It is NOT model accuracy and NOT confidence that the call is right.
* model_edge     = honest summary from the held-out test results: if the AUC confidence interval includes
                   0.5, the model has shown NO demonstrated edge and signals should be treated as noise.
* BUY / SELL / HOLD thresholds are configurable (models/signal_config.json, chosen on validation).
* Nothing here is financial advice; there is no guarantee of profit.
"""
from __future__ import annotations

import json
import logging
import os

import joblib
import pandas as pd

from features import build_features_v2
from preprocessing import prepare_panel
from risk import universe_risk

logger = logging.getLogger(__name__)
SIGNAL_CONFIG = "models/signal_config.json"
DISCLAIMER = ("Model output for research and education only. Probabilities are estimates, not guarantees; "
              "this is not financial advice.")


def load_signal_config(path: str = SIGNAL_CONFIG) -> dict:
    cfg = {"buy_threshold": 0.55, "sell_threshold": 0.45, "chosen_on": "default"}
    if os.path.exists(path):
        with open(path) as fh:
            cfg.update(json.load(fh))
    return cfg


def get_signal(prob_up: float, buy: float, sell: float) -> str:
    if prob_up >= buy:
        return "BUY"
    if prob_up <= sell:
        return "SELL"
    return "HOLD"


def model_edge_summary(models_dir: str = "models") -> dict:
    """Honest, data-driven statement about the PRODUCTION model's held-out performance."""
    p = os.path.join(models_dir, "production_model.json")
    if not os.path.exists(p):
        return {"status": "unknown", "note": "Run: python production.py"}
    with open(p) as fh:
        r = json.load(fh)
    lo, hi = r["test_roc_auc_ci95"]
    has_edge = lo > 0.5
    return {"status": "edge_detected" if has_edge else "no_demonstrated_edge", "model": r["name"], "family": r["family"],
            "test_roc_auc": r["test_roc_auc"], "test_roc_auc_ci95": [lo, hi],
            "models_compared": r["n_models_compared"],
            "note": ("The held-out AUC interval excludes 0.5, but the effect is small and survives only one test period."
                     if has_edge else
                     "The held-out AUC interval includes 0.5: probabilities are statistically close to a coin flip.")}


def load_production(models_dir: str = "models") -> dict:
    """Load whichever model production.py selected (deep learning or classical)."""
    p = os.path.join(models_dir, "production_model.json")
    if not os.path.exists(p):
        raise FileNotFoundError("No production model. Run: python ml_experiments.py, python dl_models.py, python production.py")
    with open(p) as fh:
        meta = json.load(fh)
    path = os.path.join(models_dir, os.path.basename(meta["path"]))
    if meta["family"] == "dl":
        from dl_models import load_checkpoint
        model, ck = load_checkpoint(path)
        return {"kind": "dl", "model": model, "ck": ck, "name": meta["name"], "meta": meta,
                "version": os.path.getmtime(path), "horizon_days": 1}
    b = joblib.load(path)
    return {"kind": "ml", "bundle": b, "name": b["name"], "meta": meta, "version": b.get("version"), "horizon_days": 1}


def predict_latest(df_raw: pd.DataFrame, production: dict | None = None, config: dict | None = None) -> pd.DataFrame:
    """One row per stock: prediction for the day after that stock's latest bar."""
    prod = production or load_production()
    cfg = config or load_signal_config()
    panel = prepare_panel(df_raw)
    if prod["kind"] == "dl":
        from dl_models import predict_latest_sequences
        latest = predict_latest_sequences(df_raw, prod["model"], prod["ck"])
    else:
        b = prod["bundle"]
        full = build_features_v2(panel)                  # keeps the most recent rows (no target needed)
        latest = full.sort_values("timestamp").groupby("Stock").tail(1).copy()
        X = latest[b["features"]]
        if X.isna().any().any():
            raise ValueError("NaN in inference features")
        if b.get("scaler") is not None:
            X = b["scaler"].transform(X)
        latest["prob_up"] = b["model"].predict_proba(X.values)[:, 1]
    p = latest["prob_up"].values
    latest["prob_down"] = 1 - p
    latest["signal"] = [get_signal(x, cfg["buy_threshold"], cfg["sell_threshold"]) for x in p]
    latest["direction"] = ["UP" if x >= 0.5 else "DOWN" for x in p]
    latest["signal_strength"] = (abs(latest["prob_up"] - 0.5) * 2).round(4)
    risk = universe_risk(panel)[["Stock", "annualized_volatility", "risk_category", "max_drawdown", "sharpe", "var_95_1d"]]
    latest = latest.merge(risk, on="Stock", how="left")
    latest["horizon_days"] = prod["horizon_days"]
    latest["model_name"] = prod["name"]
    latest["model_version"] = str(prod["version"])
    return latest.sort_values("prob_up", ascending=False).reset_index(drop=True)

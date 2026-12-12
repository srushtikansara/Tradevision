"""Inference. Uses build_features (no target) so the most recent bar is scored."""
import logging
import os

import joblib
import numpy as np
import pandas as pd

from feature_engineering import build_features

logger = logging.getLogger(__name__)
MODEL_PATH = "models/best_model.joblib"

# Thresholds on P(up). Configurable; NOT yet validated (Phase 9).
BUY_STRONG, BUY, SELL = 0.70, 0.60, 0.40


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run model_training.py first")
    data = joblib.load(MODEL_PATH)
    if data.get("model") is None:
        raise ValueError("Saved model is empty. Retrain with model_training.py")
    return data["model"], data["features"], data


def get_signal(prob):
    if prob > BUY_STRONG:
        return "STRONG BUY"
    if prob > BUY:
        return "BUY"
    if prob < SELL:
        return "SELL"
    return "HOLD"


def get_risk(vol, vol_history):
    """Percentile of current volatility within history (cutoffs 40/75; placeholder until Phase 8)."""
    pct = (vol_history <= vol).mean()
    if pct > 0.75:
        return "HIGH"
    if pct > 0.40:
        return "MEDIUM"
    return "LOW"


def predict_all_stocks(df_raw):
    model, features, _ = load_model()
    df = build_features(df_raw.copy())

    latest = df.groupby("Stock").tail(1).copy()
    missing = [f for f in features if f not in latest.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    X = latest[features]
    if X.isna().any().any():
        raise ValueError("NaN in inference features")

    probs = model.predict_proba(X)[:, 1]
    latest["prob_up"] = probs
    latest["prob_down"] = 1 - probs
    latest["signal"] = latest["prob_up"].apply(get_signal)
    # NOTE: this is P(up) as a percentage, not model accuracy or true confidence. Kept for
    # backward compatibility; the dashboard labels it "P(up)".
    latest["confidence_pct"] = (latest["prob_up"] * 100).round(2)

    # Per-stock volatility history (only rows up to and including the latest bar).
    latest["risk"] = [
        get_risk(row["volatility"], df.loc[df["Stock"] == row["Stock"], "volatility"])
        for _, row in latest.iterrows()
    ]
    latest["risk_tier"] = latest["risk"]
    return latest.sort_values("prob_up", ascending=False)


def predict_best_stock(df_raw):
    best = predict_all_stocks(df_raw).iloc[0]
    result = {
        "ticker": best["Stock"], "stock": best["Stock"], "signal": best["signal"],
        "confidence_pct": float(best["confidence_pct"]),
        "close": float(best["close"]), "latest_close": float(best["close"]),
        "volatility": float(best["volatility"]), "risk_tier": best["risk"],
        "rsi": float(best["rsi"]), "as_of": str(best["timestamp"]),
    }
    logger.info("Best stock: %s", result)
    return result


if __name__ == "__main__":
    from tradevision_dataloading import load_stock_data

    logging.basicConfig(level=logging.INFO)
    df = load_stock_data("combined_stocks.csv")
    print(predict_all_stocks(df)[["Stock", "timestamp", "prob_up", "signal", "risk"]])
    print(predict_best_stock(df))

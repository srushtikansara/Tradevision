import os
import joblib
import numpy as np
import pandas as pd

from feature_engineering import engineer_features

MODEL_PATH = "models/best_model.joblib"


# -------------------------
# Load Model
# -------------------------
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run model_training.py first")

    data = joblib.load(MODEL_PATH)
    return data["model"], data["features"]


# -------------------------
# Signal Logic
# -------------------------
def get_signal(prob):
    if prob > 0.70:
        return "STRONG BUY"
    elif prob > 0.60:
        return "BUY"
    elif prob < 0.40:
        return "SELL"
    else:
        return "HOLD"


# -------------------------
# Risk Logic (SAFE VERSION)
# -------------------------
def get_risk(vol, series):
    if "volatility" not in series.columns:
        return "MEDIUM"

    pct = (series["volatility"] <= vol).mean()

    if pct > 0.75:
        return "HIGH"
    elif pct > 0.40:
        return "MEDIUM"
    else:
        return "LOW"


# -------------------------
# Predict All Stocks
# -------------------------
def predict_all_stocks(df_raw):

    model, features = load_model()

    # Feature engineering
    df = engineer_features(df_raw.copy())

    # Keep latest row per stock
    latest = df.groupby("Stock").tail(1).copy()

    # Ensure features exist
    for f in features:
        if f not in latest.columns:
            latest[f] = 0

    X = latest[features].fillna(0)

    probs = model.predict_proba(X)[:, 1]

    latest["prob_up"] = probs
    latest["prob_down"] = 1 - probs

    latest["signal"] = latest["prob_up"].apply(get_signal)
    latest["confidence_pct"] = (latest["prob_up"] * 100).round(2)

    # SAFE fallback columns
    if "volatility" not in latest.columns:
        latest["volatility"] = 0

    latest["risk"] = latest["volatility"].apply(
        lambda v: get_risk(v, latest)
    )

    # Ensure RSI exists (IMPORTANT FIX)
    if "rsi" not in latest.columns:
        latest["rsi"] = 0

    return latest.sort_values("prob_up", ascending=False)


# -------------------------
# Best Stock
# -------------------------
def predict_best_stock(df_raw):

    df = predict_all_stocks(df_raw)

    best = df.iloc[0]

    result = {
        "ticker": best["Stock"],
        "stock": best["Stock"],
        "signal": best["signal"],
        "confidence_pct": float(best["confidence_pct"]),
        "close": float(best["close"]),
        "volatility": float(best.get("volatility", 0)),
        "risk_tier": best.get("risk", "MEDIUM"),
        "latest_close": float(best["close"]),
        "rsi": float(best.get("rsi", 0)),
    }

    print("\n===== TRADEVISION AI =====")
    print(result)

    return result


# -------------------------
# CLI TEST
# -------------------------
if __name__ == "__main__":

    from tradevision_dataloading import load_stock_data

    df = load_stock_data("combined_stocks.csv")

    result_df = predict_all_stocks(df)

    print("\n===== TOP PREDICTIONS =====")
    print(result_df[[
        "Stock", "prob_up", "signal", "confidence_pct", "risk"
    ]].head(10))

    print("\n===== BEST STOCK =====")
    print(predict_best_stock(df))
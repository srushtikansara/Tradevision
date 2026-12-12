"""Feature and target generation.

Phase 2 change: features and target are now built by separate functions.

* build_features(df)  - inputs only. Uses data up to and including each row, so it is
                        safe for inference and KEEPS the most recent rows.
* add_target(df)      - labels only. Looks FORWARD, so it must never be used at inference.
* engineer_features() - training convenience wrapper (features + target, labelled rows only).

The model feature list (FEATURES) is intentionally unchanged from the original project so the
existing baseline results stay comparable. Feature improvements belong to Phase 4.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "ma5",
    "ma10",
    "ema_10",
    "ema_20",
    "momentum",
    "rsi",
    "volatility",
    "returns_3",
    "returns_5",
    "volume_ma5",
    "price_to_ma5",
    "price_to_ma10",
]

# Prediction horizon (trading days) and "up" threshold used by the original project.
HORIZON_DAYS = 3
UP_THRESHOLD = 0.015


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute input features only (no target). Rows with incomplete windows are dropped."""
    df = df.sort_values(["Stock", "timestamp"]).copy()
    close = df.groupby("Stock")["close"]

    df["ma5"] = close.transform(lambda x: x.rolling(5).mean())
    df["ma10"] = close.transform(lambda x: x.rolling(10).mean())
    df["ema_10"] = close.transform(lambda x: x.ewm(span=10).mean())
    df["ema_20"] = close.transform(lambda x: x.ewm(span=20).mean())
    df["momentum"] = close.transform(lambda x: x - x.shift(5))

    df["rsi"] = close.transform(
        lambda x: 100 - (100 / (1 + x.diff().clip(lower=0).rolling(14).mean()
                                / (x.diff().clip(upper=0).abs().rolling(14).mean() + 1e-9)))
    )
    df["volatility"] = close.transform(lambda x: x.pct_change().rolling(10).std())
    df["returns_3"] = close.pct_change(3)
    df["returns_5"] = close.pct_change(5)
    df["volume_ma5"] = df.groupby("Stock")["volume"].transform(lambda x: x.rolling(5).mean())
    df["price_to_ma5"] = df["close"] / df["ma5"]
    df["price_to_ma10"] = df["close"] / df["ma10"]

    # Display-only indicators for the dashboard/API (NOT in FEATURES, so the model is unaffected).
    ema12 = close.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26 = close.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df.groupby("Stock")["macd"].transform(lambda x: x.ewm(span=9, adjust=False).mean())

    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset=FEATURES)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add forward-looking label columns. Training only."""
    df = df.sort_values(["Stock", "timestamp"]).copy()
    future = df.groupby("Stock")["close"].shift(-HORIZON_DAYS)
    df["future_return"] = future / df["close"] - 1
    df["target"] = (df["future_return"] > UP_THRESHOLD).astype(int)
    # The last HORIZON_DAYS rows per stock have no known outcome: mark them unlabeled.
    df.loc[future.isna(), "target"] = np.nan
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Training wrapper: features + target, keeping only rows whose label is known."""
    out = add_target(build_features(df))
    out = out.dropna(subset=["target"]).copy()
    out["target"] = out["target"].astype(int)
    return out

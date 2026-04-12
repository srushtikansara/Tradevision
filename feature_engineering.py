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
    "price_to_ma10"
]

def engineer_features(df):
    df = df.copy()
    df = df.sort_values(["Stock", "timestamp"])

    # TARGET
    df["future_return"] = df.groupby("Stock")["close"].shift(-3) / df["close"] - 1
    df["target"] = (df["future_return"] > 0.015).astype(int)

    # FEATURES
    df["ma5"] = df.groupby("Stock")["close"].transform(lambda x: x.rolling(5).mean())
    df["ma10"] = df.groupby("Stock")["close"].transform(lambda x: x.rolling(10).mean())

    df["ema_10"] = df.groupby("Stock")["close"].transform(lambda x: x.ewm(span=10).mean())
    df["ema_20"] = df.groupby("Stock")["close"].transform(lambda x: x.ewm(span=20).mean())

    df["momentum"] = df.groupby("Stock")["close"].transform(lambda x: x - x.shift(5))

    df["rsi"] = df.groupby("Stock")["close"].transform(
        lambda x: 100 - (100 / (1 + x.diff().clip(lower=0).rolling(14).mean()
                                / (x.diff().clip(upper=0).abs().rolling(14).mean() + 1e-9)))
    )

    df["volatility"] = df.groupby("Stock")["close"].transform(
        lambda x: x.pct_change().rolling(10).std()
    )

    df["returns_3"] = df.groupby("Stock")["close"].pct_change(3)
    df["returns_5"] = df.groupby("Stock")["close"].pct_change(5)

    df["volume_ma5"] = df.groupby("Stock")["volume"].transform(lambda x: x.rolling(5).mean())

    df["price_to_ma5"] = df["close"] / df["ma5"]
    df["price_to_ma10"] = df["close"] / df["ma10"]

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    return df
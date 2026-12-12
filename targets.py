"""Target (label) generation. FORWARD-LOOKING: use for training/evaluation only, never as inputs.

Prediction horizon
* Primary target: y_dir_1d = 1 if the NEXT trading day's adjusted close > today's adjusted close.
  Features at day t are computed from data up to the close of day t; the label describes t -> t+1.
* The last `h` rows of every stock have no known outcome and get NaN labels (they are scoring rows).

Targets (all per stock, no cross-stock mixing)
  fwd_ret_1, fwd_ret_5   future simple return over 1 / 5 trading days    (regression)
  y_dir_1d, y_dir_5d     1 if future return > 0 else 0                    (binary, primary = 1d)
  y_cls3_1d              2=UP, 1=NEUTRAL, 0=DOWN using a volatility band: |fwd_ret_1| must exceed
                         k * vol_std_20 (volatility known at t) to count as UP/DOWN
  y_riskadj_1d           fwd_ret_1 / vol_std_20  (risk-adjusted move, regression)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMNS = ["fwd_ret_1", "fwd_ret_5", "y_dir_1d", "y_dir_5d", "y_cls3_1d", "y_riskadj_1d"]
NEUTRAL_K = 0.5     # band half-width in units of trailing daily volatility


def make_targets(df: pd.DataFrame, neutral_k: float = NEUTRAL_K) -> pd.DataFrame:
    """Add target columns. Requires `vol_std_20` (from features.build_features_v2)."""
    df = df.sort_values(["Stock", "timestamp"]).reset_index(drop=True).copy()
    close = df.groupby("Stock")["close"]
    for h in (1, 5):
        df[f"fwd_ret_{h}"] = close.shift(-h) / df["close"] - 1

    known1 = df["fwd_ret_1"].notna()
    known5 = df["fwd_ret_5"].notna()
    df["y_dir_1d"] = np.where(known1, (df["fwd_ret_1"] > 0).astype(float), np.nan)
    df["y_dir_5d"] = np.where(known5, (df["fwd_ret_5"] > 0).astype(float), np.nan)

    band = neutral_k * df["vol_std_20"]
    cls = np.where(df["fwd_ret_1"] > band, 2.0, np.where(df["fwd_ret_1"] < -band, 0.0, 1.0))
    df["y_cls3_1d"] = np.where(known1 & band.notna(), cls, np.nan)
    df["y_riskadj_1d"] = df["fwd_ret_1"] / df["vol_std_20"].replace(0, np.nan)
    return df

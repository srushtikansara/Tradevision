"""Feature set v2: scale-free technical indicators (Phase 4).

Design rules
* Every feature at row t uses only data up to and including day t (rolling windows, positive shifts).
* Features are STATIONARY (returns, ratios, oscillators, z-like values). Raw price levels are never
  model inputs: they let a model identify a stock by its price instead of learning market behaviour.
* The original project's list lives on as feature_engineering.FEATURES (baseline, unchanged).

Note on requested indicators: Rate-of-Change and Momentum are the same quantity (price now vs n days
ago), so they are implemented once as roc_{5,10,20}. Several moving-average ratios are strongly
correlated; use preprocessing.prune_correlated() on the TRAIN split to drop redundancy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
SMA_WINDOWS = (10, 20, 50, 100, 200)
EMA_WINDOWS = (10, 20, 50, 100)
RET_WINDOWS = (2, 3, 5, 10, 20)      # ROC / momentum
N_LAGS = 5


def _wilder(x: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing (EMA with alpha = 1/n); first n-1 values are NaN (needs a full window)."""
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _stock_features(g: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (g[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    f = pd.DataFrame(index=g.index)

    # ── returns & price-change features
    ret1 = c.pct_change()
    f["ret_1"] = ret1
    f["logret_1"] = np.log(c / c.shift(1))
    for w in RET_WINDOWS:
        f[f"roc_{w}"] = c.pct_change(w)
    for k in range(1, N_LAGS + 1):
        f[f"ret_lag_{k}"] = ret1.shift(k)
    f["ret_mean_5"] = ret1.rolling(5).mean()
    f["ret_mean_20"] = ret1.rolling(20).mean()

    # ── trend: price relative to moving averages (scale-free)
    for w in SMA_WINDOWS:
        f[f"sma_ratio_{w}"] = c / c.rolling(w).mean() - 1
    for w in EMA_WINDOWS:
        f[f"ema_ratio_{w}"] = c / c.ewm(span=w, adjust=False, min_periods=w).mean() - 1
    ema12 = c.ewm(span=12, adjust=False, min_periods=26).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd_norm"] = macd / c
    f["macd_signal_norm"] = signal / c
    f["macd_hist_norm"] = (macd - signal) / c

    # ── ADX (Wilder)
    up, down = h.diff(), -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = _wilder(tr, 14)
    plus_di = 100 * _wilder(pd.Series(plus_dm, index=g.index), 14) / (atr14 + 1e-12)
    minus_di = 100 * _wilder(pd.Series(minus_dm, index=g.index), 14) / (atr14 + 1e-12)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    f["adx_14"] = _wilder(dx, 14)
    f["di_diff_14"] = plus_di - minus_di

    # ── momentum oscillators
    delta = c.diff()
    avg_gain = _wilder(delta.clip(lower=0), 14)
    avg_loss = _wilder((-delta).clip(lower=0), 14)
    f["rsi_14"] = 100 - 100 / (1 + avg_gain / (avg_loss + 1e-12))
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    rng = (hh - ll).replace(0, np.nan)
    f["stoch_k_14"] = 100 * (c - ll) / rng
    f["stoch_d_14"] = f["stoch_k_14"].rolling(3).mean()
    f["willr_14"] = -100 * (hh - c) / rng

    # ── volatility
    sma20, std20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb_20"] = (c - (sma20 - 2 * std20)) / (4 * std20).replace(0, np.nan)
    f["bb_width_20"] = 4 * std20 / sma20
    f["atr_pct_14"] = atr14 / c
    f["vol_std_5"] = ret1.rolling(5).std()
    f["vol_std_10"] = ret1.rolling(10).std()
    f["vol_std_20"] = ret1.rolling(20).std()
    f["hist_vol_20_ann"] = f["vol_std_20"] * np.sqrt(TRADING_DAYS)
    f["vol_ratio_5_20"] = f["vol_std_5"] / f["vol_std_20"].replace(0, np.nan)

    # ── volume
    vma20 = v.rolling(20).mean()
    f["vol_ma_ratio_20"] = v / vma20.replace(0, np.nan) - 1
    f["vol_change_1"] = np.log((v + 1) / (v.shift(1) + 1))
    obv = (np.sign(delta).fillna(0) * v).cumsum()
    f["obv_chg_10_norm"] = (obv - obv.shift(10)) / (vma20 * 10 + 1e-9)   # OBV level is not stationary
    tp = (h + l + c) / 3
    mf = tp * v
    pos = mf.where(tp.diff() > 0, 0.0).rolling(14).sum()
    neg = mf.where(tp.diff() < 0, 0.0).rolling(14).sum()
    f["mfi_14"] = 100 - 100 / (1 + pos / (neg + 1e-9))

    # ── candle shape
    f["hl_range_pct"] = (h - l) / c
    f["oc_diff_pct"] = (c - o) / o
    f["gap_pct"] = o / c.shift(1) - 1
    return f


def build_features_v2(df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Return df plus feature columns. Rows lacking a full indicator window are dropped.

    No target is created here; see targets.make_targets. Most recent rows are KEPT so the same
    function serves training and inference.
    """
    df = df.sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    parts = [_stock_features(g) for _, g in df.groupby("Stock", sort=False)]
    feats = pd.concat(parts)
    out = pd.concat([df, feats.loc[df.index]], axis=1)
    out = out.replace([np.inf, -np.inf], np.nan)
    if dropna:
        out = out.dropna(subset=feature_names(out))
    return out.reset_index(drop=True)


_NON_FEATURE = {"Stock", "timestamp", "open", "high", "low", "close", "volume", "raw_close",
                "adj_factor", "zero_volume", "ret_outlier"}


def feature_names(df: pd.DataFrame | None = None) -> list[str]:
    """Names of v2 feature columns (deterministic order)."""
    names = ["ret_1", "logret_1"] + [f"roc_{w}" for w in RET_WINDOWS] + \
            [f"ret_lag_{k}" for k in range(1, N_LAGS + 1)] + ["ret_mean_5", "ret_mean_20"] + \
            [f"sma_ratio_{w}" for w in SMA_WINDOWS] + [f"ema_ratio_{w}" for w in EMA_WINDOWS] + \
            ["macd_norm", "macd_signal_norm", "macd_hist_norm", "adx_14", "di_diff_14",
             "rsi_14", "stoch_k_14", "stoch_d_14", "willr_14",
             "bb_pctb_20", "bb_width_20", "atr_pct_14", "vol_std_5", "vol_std_10", "vol_std_20",
             "hist_vol_20_ann", "vol_ratio_5_20",
             "vol_ma_ratio_20", "vol_change_1", "obv_chg_10_norm", "mfi_14",
             "hl_range_pct", "oc_diff_pct", "gap_pct"]
    return names

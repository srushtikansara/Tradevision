"""Preprocessing: validation, outlier flags, leak-free splitting, train-only scaling (Phase 4).

Rules enforced here
* Chronological only. No shuffling anywhere.
* One GLOBAL calendar cutoff for all stocks (every stock's train rows precede every stock's
  validation rows in time), so cross-stock information from the future cannot leak into training.
* An embargo of `horizon` trading days is removed before each boundary: a training label at day t
  spans t..t+h, so rows within h days of the boundary would otherwise overlap the next segment.
* Scalers / winsorizing bounds are fit on TRAIN rows only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ───────────────────────── validation & flags ─────────────────────────
def prepare_panel(df: pd.DataFrame, outlier_z: float = 8.0) -> pd.DataFrame:
    """Sort, de-duplicate and add quality flags. Nothing is silently deleted:
    * zero_volume : bar traded no shares (indicator inputs that divide by volume are unreliable)
    * ret_outlier : |daily return| above `outlier_z` robust sigmas (median/MAD per stock).
      These are usually REAL events (e.g. a crash) so they are flagged, not removed.
    """
    df = df.drop_duplicates(["Stock", "timestamp"]).sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Non-positive prices found; run the collector's cleaning first.")
    df["zero_volume"] = df["volume"] <= 0
    ret = df.groupby("Stock")["close"].pct_change()
    med = ret.groupby(df["Stock"]).transform("median")
    mad = (ret - med).abs().groupby(df["Stock"]).transform("median") * 1.4826
    df["ret_outlier"] = ((ret - med).abs() > outlier_z * mad.replace(0, np.nan)).fillna(False)
    return df


# ───────────────────────── splitting ─────────────────────────
@dataclass
class SplitInfo:
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    embargo_days: int


def chronological_split(df: pd.DataFrame, horizon: int = 5, val_frac: float = 0.15,
                        test_frac: float = 0.15):
    """Return (train_idx, val_idx, test_idx, SplitInfo) as boolean masks on `df`.

    Segment boundaries are quantiles of the unique trading dates. `horizon` rows (trading days) just
    before each boundary are dropped from the earlier segment (embargo).
    """
    dates = np.sort(df["timestamp"].unique())
    n = len(dates)
    val_start_i = int(n * (1 - val_frac - test_frac))
    test_start_i = int(n * (1 - test_frac))
    train_last = dates[val_start_i - horizon - 1]
    val_last = dates[test_start_i - horizon - 1]
    val_start, test_start = dates[val_start_i], dates[test_start_i]

    ts = df["timestamp"].values
    train = ts <= train_last
    val = (ts >= val_start) & (ts <= val_last)
    test = ts >= test_start
    info = SplitInfo(pd.Timestamp(train_last), pd.Timestamp(val_start), pd.Timestamp(val_last),
                     pd.Timestamp(test_start), horizon)
    return train, val, test, info


def walk_forward_splits(df: pd.DataFrame, n_splits: int = 5, horizon: int = 5,
                        min_train_frac: float = 0.4, val_frac: float = 0.1):
    """Expanding-window walk-forward folds on the global calendar.

    Yields (train_mask, val_mask). Each validation block follows its training window, separated by an
    embargo of `horizon` days. Use inside the TRAIN segment only for hyper-parameter tuning.
    """
    dates = np.sort(df["timestamp"].unique())
    n = len(dates)
    val_len = max(int(n * val_frac), 1)
    first_val_start = int(n * min_train_frac)
    step = max((n - val_len - first_val_start) // max(n_splits - 1, 1), 1)
    ts = df["timestamp"].values
    for k in range(n_splits):
        vs = first_val_start + k * step
        ve = min(vs + val_len, n)
        if vs - horizon - 1 < 0 or ve <= vs:
            continue
        train = ts <= dates[vs - horizon - 1]
        val = (ts >= dates[vs]) & (ts <= dates[ve - 1])
        yield train, val


# ───────────────────────── train-only transforms ─────────────────────────
def prune_correlated(X_train: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """Greedy removal of features correlated above `threshold` (fit on TRAIN only).
    Keeps the first feature of each correlated pair (feature order = priority)."""
    corr = X_train.corr().abs()
    keep: list[str] = []
    for col in X_train.columns:
        if all(corr.loc[col, k] < threshold for k in keep):
            keep.append(col)
    return keep


@dataclass
class TrainOnlyScaler:
    """Winsorize to train quantiles then standardise. Fit on train, apply anywhere."""
    lower_q: float = 0.005
    upper_q: float = 0.995
    columns_: list = field(default_factory=list)

    def fit(self, X: pd.DataFrame) -> "TrainOnlyScaler":
        self.columns_ = list(X.columns)
        self.lo_ = X.quantile(self.lower_q)
        self.hi_ = X.quantile(self.upper_q)
        clipped = X.clip(self.lo_, self.hi_, axis=1)
        self.mean_ = clipped.mean()
        self.std_ = clipped.std().replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.columns_]
        return (X.clip(self.lo_, self.hi_, axis=1) - self.mean_) / self.std_

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

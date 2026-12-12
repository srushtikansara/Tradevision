"""Phase 4 tests. Uses a synthetic random-walk panel as a TEST FIXTURE only."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd, pytest
from features import build_features_v2, feature_names
from targets import make_targets
from preprocessing import (prepare_panel, chronological_split, walk_forward_splits,
                           prune_correlated, TrainOnlyScaler)

def panel(n=450, stocks=("AAA", "BBB", "CCC"), seed=1):
    rng = np.random.default_rng(seed); rows = []
    dates = pd.bdate_range("2020-01-01", periods=n)
    for s in stocks:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        o = c * (1 + rng.normal(0, 0.003, n)); h = np.maximum(o, c) * 1.005; l = np.minimum(o, c) * 0.995
        rows.append(pd.DataFrame({"Stock": s, "timestamp": dates, "open": o, "high": h, "low": l,
                                  "close": c, "volume": rng.integers(1_000, 5_000, n)}))
    return pd.concat(rows, ignore_index=True)

@pytest.fixture(scope="module")
def data():
    return make_targets(build_features_v2(prepare_panel(panel())))

def test_no_nan_inf_in_features(data):
    F = feature_names()
    assert not data[F].isna().any().any() and not np.isinf(data[F].values).any()

def test_features_are_causal():
    """Perturbing prices AFTER day t must not change any feature at or before t."""
    base = prepare_panel(panel())
    a = build_features_v2(base)
    cut = pd.Timestamp("2021-06-01")
    p2 = base.copy()
    late = p2["timestamp"] > cut
    for col in ["open", "high", "low", "close"]:
        p2.loc[late, col] *= 1.7
    p2.loc[late, "volume"] *= 3
    b = build_features_v2(p2)
    F = feature_names()
    A = a[a.timestamp <= cut].set_index(["Stock", "timestamp"])[F]
    B = b[b.timestamp <= cut].set_index(["Stock", "timestamp"])[F]
    pd.testing.assert_frame_equal(A, B)

def test_features_exclude_targets_and_raw_prices():
    F = set(feature_names())
    assert not F & {"fwd_ret_1", "y_dir_1d", "close", "open", "high", "low", "volume", "raw_close"}

def test_next_day_target_definition(data):
    for _, g in data.groupby("Stock"):
        g = g.sort_values("timestamp")
        manual = (g["close"].shift(-1) > g["close"]).astype(float)
        manual[g["close"].shift(-1).isna()] = np.nan
        pd.testing.assert_series_equal(g["y_dir_1d"], manual, check_names=False)
        assert g["y_dir_1d"].iloc[-1] != g["y_dir_1d"].iloc[-1]          # last row unlabeled (NaN)
        assert g["y_dir_5d"].iloc[-5:].isna().all()

def test_three_class_uses_known_volatility_band(data):
    d = data.dropna(subset=["y_cls3_1d"])
    up = d["y_cls3_1d"] == 2
    assert (d.loc[up, "fwd_ret_1"] > 0.5 * d.loc[up, "vol_std_20"]).all()
    assert set(d["y_cls3_1d"].unique()) <= {0.0, 1.0, 2.0}

def test_split_chronological_with_embargo(data):
    lab = data.dropna(subset=["y_dir_5d"])
    tr, va, te, info = chronological_split(lab, horizon=5)
    assert not (tr & va).any() and not (va & te).any()
    assert lab.timestamp[tr].max() < lab.timestamp[va].min() <= lab.timestamp[va].max() < lab.timestamp[te].min()
    dates = np.sort(lab.timestamp.unique())
    gap_tv = (dates > lab.timestamp[tr].max()) & (dates < lab.timestamp[va].min())
    assert gap_tv.sum() >= 5                                              # embargo >= horizon
    # every stock appears on both sides of a boundary (global calendar, not per-stock split)
    assert set(lab.Stock[tr]) == set(lab.Stock[te])

def test_walk_forward_expanding_and_ordered(data):
    lab = data.dropna(subset=["y_dir_5d"])
    sizes = []
    for tr, va in walk_forward_splits(lab, n_splits=4, horizon=5):
        assert lab.timestamp[tr].max() < lab.timestamp[va].min()
        sizes.append(int(tr.sum()))
    assert sizes == sorted(sizes) and len(sizes) == 4

def test_scaler_fit_on_train_only(data):
    F = feature_names(); X = data[F]
    tr = X.iloc[: len(X) // 2]; te = X.iloc[len(X) // 2:]
    sc = TrainOnlyScaler().fit(tr)
    assert np.allclose(sc.mean_.values, tr.clip(sc.lo_, sc.hi_, axis=1).mean().values)
    out = sc.transform(te)
    assert list(out.columns) == F and not out.isna().any().any()

def test_prune_correlated_drops_duplicates(data):
    F = feature_names(); keep = prune_correlated(data[F], 0.95)
    assert len(keep) < len(F) and keep[0] == F[0]
    assert "logret_1" not in keep                                          # ~identical to ret_1

def test_prepare_panel_flags_not_deletes():
    p = panel(); p.loc[10, "volume"] = 0; p.loc[20, "close"] *= 3
    out = prepare_panel(p)
    assert len(out) == len(p) and out["zero_volume"].sum() == 1 and out["ret_outlier"].sum() >= 1

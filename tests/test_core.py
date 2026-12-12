import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd, pytest
from feature_engineering import build_features, add_target, engineer_features, FEATURES
from tradevision_dataloading import load_stock_data
from model_training import split_data

CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "combined_stocks.csv")

@pytest.fixture(scope="module")
def raw(): return load_stock_data(CSV)

def test_features_keep_latest_row(raw):
    f = build_features(raw)
    assert f.groupby("Stock").timestamp.max().eq(raw.groupby("Stock").timestamp.max()).all()

def test_features_do_not_use_future(raw):
    # Changing future prices must not change an earlier row's features.
    a = build_features(raw)
    r2 = raw.copy(); r2.loc[r2.index[-5:], "close"] *= 3
    b = build_features(r2)
    t = a.timestamp.sort_values().iloc[100]
    pd.testing.assert_frame_equal(a[a.timestamp <= t][FEATURES].reset_index(drop=True),
                                  b[b.timestamp <= t][FEATURES].reset_index(drop=True))

def test_target_not_in_features():
    assert "target" not in FEATURES and "future_return" not in FEATURES

def test_target_marks_last_rows_unlabeled(raw):
    t = add_target(build_features(raw))
    assert t.groupby("Stock").tail(3)["target"].isna().all()

def test_training_frame_has_no_nan(raw):
    d = engineer_features(raw)
    assert not d[FEATURES + ["target"]].isna().any().any()

def test_split_is_chronological(raw):
    d = engineer_features(raw)
    Xtr, Xte, _, _ = split_data(d)
    for s, g in d.groupby("Stock"):
        assert g.loc[Xtr.index.intersection(g.index)].timestamp.max() < g.loc[Xte.index.intersection(g.index)].timestamp.min()

def test_no_duplicates(raw):
    assert not raw.duplicated(["Stock", "timestamp"]).any()

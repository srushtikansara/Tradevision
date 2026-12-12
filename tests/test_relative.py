import os, sys
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, pytest
from test_phase4 import panel
import relative_model as rm

def raw_panel(n=700):
    p = panel(n=n, stocks=tuple("ABCDEFGHIJKLMNOPQRST"), seed=3)
    return p

def small_bundle(raw, tmp):
    # tiny hyper-parameters so the unit test is quick; this tests plumbing and causality, not skill
    from lightgbm import LGBMClassifier, LGBMRegressor
    from features import feature_names
    from experiments_v3 import MARKET_FEATURES
    df = rm.build_frame(raw)
    feats = feature_names() + MARKET_FEATURES
    lab = df.dropna(subset=["y_rel_1d"] + feats)
    clf = LGBMClassifier(n_estimators=20, num_leaves=4, verbose=-1, random_state=0).fit(lab[feats].values, lab["y_rel_1d"].astype(int))
    vl = df.dropna(subset=["y_logvol_5"] + feats)
    vol = LGBMRegressor(n_estimators=20, num_leaves=4, verbose=-1, random_state=0).fit(vl[feats].values, vl["y_logvol_5"])
    return {"clf": clf, "vol": vol, "features": feats, "trained_through": "x", "heldout": {}, "heldout_vol": {}}

def test_predict_latest_shapes_and_ranges(tmp_path):
    raw = raw_panel()
    b = small_bundle(raw, tmp_path)
    out, info = rm.predict_latest_relative(raw, b)
    assert len(out) == info["n_scored"] == 20 and info["stale"] == []
    assert out["prob_outperform"].between(0, 1).all() and (out["pred_vol_5d_annualized"] > 0).all()
    assert sorted(out["rank"]) == list(range(1, 21))
    assert set(out["relative_signal"]) <= {"OUTPERFORM", "NEUTRAL", "UNDERPERFORM"}
    assert out.loc[out["rank"] == 1, "relative_signal"].iloc[0] == "OUTPERFORM"

def test_stale_stocks_are_reported_not_scored(tmp_path):
    raw = raw_panel()
    b = small_bundle(raw, tmp_path)
    last = raw["timestamp"].max()
    cut = raw[~((raw["Stock"].isin(["A", "B"])) & (raw["timestamp"] == last))]
    out, info = rm.predict_latest_relative(cut, b)
    assert info["stale"] == ["A", "B"] and "A" not in set(out["Stock"]) and len(out) == 18

def test_inference_on_truncated_history_matches_full_history(tmp_path):
    """Scoring date d must give identical numbers whether or not later data exists (no look-ahead)."""
    raw = raw_panel()
    b = small_bundle(raw, tmp_path)
    dates = np.sort(raw["timestamp"].unique())
    d = pd.Timestamp(dates[-30])
    a, _ = rm.predict_latest_relative(raw[raw["timestamp"] <= d], b)
    full = rm.build_frame(raw)
    day = full[full["timestamp"] == d].dropna(subset=b["features"]).set_index("Stock")
    exp = pd.Series(b["clf"].predict_proba(day[b["features"]].values)[:, 1], index=day.index)
    got = a.set_index("Stock")["prob_outperform"]
    pd.testing.assert_series_equal(got.sort_index(), exp.loc[got.index].sort_index(), check_names=False, atol=1e-12)

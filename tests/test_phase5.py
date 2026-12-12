"""Phase 5 tests (synthetic panel fixture; the real experiment is run via ml_experiments.py)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, pytest
from test_phase4 import panel
import ml_experiments as ml

def test_metrics_perfect_and_random():
    y = np.array([0, 1] * 50)
    assert ml.metrics(y, y.astype(float))["roc_auc"] == 1.0
    assert abs(ml.metrics(y, np.full(100, 0.5))["roc_auc"] - 0.5) < 1e-9

def test_subsample_even_keeps_order_and_span():
    idx = ml.subsample_even(1000, 100)
    assert len(idx) <= 100 and idx[0] == 0 and idx[-1] == 999 and (np.diff(idx) > 0).all()

def test_date_block_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    d = np.repeat(pd.bdate_range("2023-01-02", periods=60), 10)
    y = rng.integers(0, 2, len(d)); p = (rng.random(len(d)) + y * 0.3) / 1.3
    lo, hi = ml.date_block_bootstrap_auc(d, y, p, n=100)
    assert lo < ml.metrics(y, p)["roc_auc"] < hi

def test_walk_forward_cv_no_overlap_and_embargo():
    dates = np.sort(np.repeat(pd.bdate_range("2020-01-01", periods=400), 3))
    for a, b in ml.wf_cv(None, dates):
        assert dates[a].max() < dates[b].min()
        assert len(np.unique(dates[(dates > dates[a].max()) & (dates < dates[b].min())])) >= ml.HORIZON

def test_run_end_to_end_quick(tmp_path):
    csv = tmp_path / "s.csv"; p = panel(n=900, stocks=("AAA", "BBB", "CCC", "DDD"))
    p.to_csv(csv, index=False)
    out = ml.run(str(csv), str(tmp_path / "m"), quick=True, only=["Logistic Regression", "Decision Tree"])
    assert out["selected_on_validation"] in out["models"]
    sp = out["split"]; assert sp["train_end"] < sp["val_start"] < sp["val_end"] < sp["test_start"]
    for r in out["models"].values():
        assert "val" in r and "test" in r and 0 <= r["test"]["roc_auc"] <= 1
    assert "target" not in out["features_after_pruning"] and not any(
        f.startswith(("y_", "fwd_")) for f in out["features_after_pruning"])
    assert json.load(open(tmp_path / "m" / "experiment_results.json"))["quick_mode"] is True

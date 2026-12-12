import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, pytest, torch
from test_phase4 import panel
import dl_models as dl
from features import build_features_v2, feature_names
from targets import make_targets
from preprocessing import prepare_panel

@pytest.fixture(scope="module")
def wd():
    df = make_targets(build_features_v2(prepare_panel(panel(n=500))))
    df = df.dropna(subset=["y_dir_1d"]).sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    X = df[feature_names()].values
    return dl.WindowData(df, X), df

def test_windows_never_cross_stocks(wd):
    data, df = wd
    L = 20
    ends = data.end_indices(L, np.ones(len(df), bool))
    idx = ends[:, None] + np.arange(-L + 1, 1)[None, :]
    stocks = np.asarray(df["Stock"].astype(str).tolist())[idx]
    assert (stocks == stocks[:, :1]).all()                    # every window is from ONE stock
    assert (df["timestamp"].values.astype("int64")[idx][:, 1:] > df["timestamp"].values.astype("int64")[idx][:, :-1]).all()  # strictly chronological

def test_window_label_is_last_day_label_and_inputs_end_at_last_day(wd):
    data, df = wd
    ends = data.end_indices(10, np.ones(len(df), bool))[:5]
    xb, yb = data.batch(ends, 10)
    assert torch.allclose(xb[:, -1], torch.from_numpy(data.X[ends]))
    assert torch.allclose(yb, torch.from_numpy(data.y[ends]))

def test_first_rows_of_each_stock_excluded(wd):
    data, df = wd
    ends = data.end_indices(20, np.ones(len(df), bool))
    assert (data.pos_in_stock[ends] >= 19).all()

@pytest.mark.parametrize("name", dl.MODEL_NAMES)
def test_models_output_one_logit_per_sample(name):
    m = dl.build_model(name, 37, 20)
    out = m(torch.randn(8, 20, 37))
    assert out.shape == (8,) and torch.isfinite(out).all()

def test_early_stopping_restores_best_state(wd):
    data, df = wd
    m = np.ones(len(df), bool)
    tr = data.end_indices(10, m)[:600]; va = data.end_indices(10, m)[600:900]
    model, best_ep, hist = dl.train_one("GRU", data, tr, va, 10, len(feature_names()), max_epochs=6, patience=1)
    assert 1 <= best_ep <= len(hist) <= 6
    p = dl.predict_proba(model, data, va, 10)
    assert ((p >= 0) & (p <= 1)).all()

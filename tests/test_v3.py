import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__))); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from test_phase4 import panel
import experiments_v3 as ex
from features import build_features_v2, feature_names
from preprocessing import prepare_panel

def base(n=450, seed=1):
    return build_features_v2(prepare_panel(panel(n=n, stocks=tuple("ABCDEFGHIJ"), seed=seed)))

def test_market_features_are_causal():
    p = prepare_panel(panel(n=450, stocks=tuple("ABCDEFGHIJ")))
    cut = pd.Timestamp("2021-06-01")
    a = ex.add_market_features(build_features_v2(p))
    p2 = p.copy(); late = p2.timestamp > cut
    for c in ("open", "high", "low", "close"): p2.loc[late, c] *= 1.8
    b = ex.add_market_features(build_features_v2(p2))
    cols = ex.MARKET_FEATURES
    A = a[a.timestamp <= cut].set_index(["Stock", "timestamp"])[cols]; B = b[b.timestamp <= cut].set_index(["Stock", "timestamp"])[cols]
    pd.testing.assert_frame_equal(A, B)

def test_relative_target_is_balanced_per_day_and_uses_future_only_in_label():
    d = ex.add_targets_v3(ex.add_market_features(base()))
    lab = d.dropna(subset=["y_rel_1d"])
    per_day = lab.groupby("timestamp")["y_rel_1d"].mean()
    assert per_day.between(0.3, 0.7).all()                      # ~half beat the median each day
    assert not set(ex.MARKET_FEATURES) & {"y_rel_1d", "fwd_ret_1", "y_logvol_5", "rv_5"}
    assert not set(feature_names()) & {"y_rel_1d", "fwd_ret_1"}

def test_rank_features_are_percentiles():
    d = ex.add_market_features(base())
    assert d["cs_rank_roc_5"].between(0, 1).all()

def test_daily_rank_ic_detects_signal_and_noise():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.bdate_range("2023-01-02", periods=80), 20)
    r = rng.normal(0, 1, len(dates)); s_good = r + rng.normal(0, 1, len(dates)); s_bad = rng.normal(0, 1, len(dates))
    ic_g, t_g, _ = ex.daily_rank_ic(dates, s_good, r); ic_b, t_b, _ = ex.daily_rank_ic(dates, s_bad, r)
    assert ic_g > 0.4 and t_g > 10 and abs(t_b) < 3.5

def test_volatility_target_uses_only_future_returns():
    d = ex.add_targets_v3(ex.add_market_features(base()))
    g = d[d.Stock == "A"].reset_index(drop=True)
    ret = g.close.pct_change()
    manual = np.sqrt((ret.shift(-1) ** 2 + ret.shift(-2) ** 2 + ret.shift(-3) ** 2 + ret.shift(-4) ** 2 + ret.shift(-5) ** 2) / 5)
    pd.testing.assert_series_equal(g.rv_5, manual, check_names=False)

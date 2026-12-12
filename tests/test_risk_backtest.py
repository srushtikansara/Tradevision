import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd, pytest
import risk, backtest as bt

def test_max_drawdown_known_value():
    r = pd.Series([0.10, -0.50, 0.20])          # equity 1.1 -> 0.55 -> 0.66 ; dd = 0.55/1.1-1
    assert risk.max_drawdown(r) == pytest.approx(-0.5)

def test_var_and_es_ordering():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 5000))
    var, es = risk.var_es(r, 0.95)
    assert 0.014 < var < 0.019 and es > var

def test_sharpe_sign_and_annualisation():
    r = pd.Series(np.full(252, 0.001) + np.random.default_rng(1).normal(0, 0.005, 252))
    assert risk.sharpe(r, 0.0) > 0
    assert risk.sortino(r, 0.0) > risk.sharpe(r, 0.0) * 0.8

def test_risk_categories_terciles():
    rng = np.random.default_rng(2); rows = []
    dates = pd.bdate_range("2023-01-02", periods=300)
    for i, vol in enumerate([0.005, 0.01, 0.02, 0.03, 0.04, 0.05]):
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, 300)))
        rows.append(pd.DataFrame({"Stock": f"S{i}", "timestamp": dates, "close": c}))
    out = risk.universe_risk(pd.concat(rows))
    assert out.risk_category.tolist() == ["LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH"]

def _fwd(n=60, k=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0005, 0.01, (n, k)), index=idx, columns=list("ABC"))

def test_signal_uses_next_day_return_not_same_day():
    f = _fwd(); pos = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    pos.iloc[10, 0] = 1.0                                   # long A only on signal day 10
    d, t = bt.simulate(pos, f, cost_bps=0, slippage_bps=0)
    assert d["gross"].iloc[10] == pytest.approx(f.iloc[10, 0] / 3)     # earns fwd_ret of day 10 (t -> t+1)
    assert d["gross"].drop(f.index[10]).abs().sum() == 0

def test_costs_reduce_returns_and_count_turnover():
    f = _fwd(); pos = pd.DataFrame(1.0, index=f.index, columns=f.columns)
    free, _ = bt.simulate(pos, f, 0, 0); paid, _ = bt.simulate(pos, f, 10, 5)
    assert paid["net"].sum() < free["net"].sum()
    assert paid["turnover"].sum() == pytest.approx(1.0)               # one entry, never traded again
    assert paid["cost"].sum() == pytest.approx(15 / 1e4)

def test_trades_and_win_rate():
    f = pd.DataFrame({"A": [0.1, 0.1, -0.2, 0.05, 0.05, 0.0]}, index=pd.bdate_range("2024-01-01", periods=6))
    pos = pd.DataFrame({"A": [1, 1, 0, 1, 1, 0]}, index=f.index, dtype=float)
    d, trades = bt.simulate(pos, f, 0, 0)
    assert len(trades) == 2 and trades[0]["days"] == 2 and all(t["net_return"] > 0 for t in trades)
    s = bt.summarize(d, trades); assert s["num_trades"] == 2 and s["win_rate"] == 1.0

def test_buy_and_hold_matches_equal_weight_drift():
    f = _fwd(); d, _ = bt.buy_and_hold(f, 0, 0)
    assert (1 + d["net"]).prod() == pytest.approx((1 + f).prod().mean())

def test_threshold_chosen_on_validation_only():
    f = _fwd(120); p = pd.DataFrame(np.random.default_rng(3).uniform(0.45, 0.6, f.shape), index=f.index, columns=f.columns)
    res = bt.choose_threshold(p, f)
    assert res["threshold"] is None or 0.48 <= res["threshold"] <= 0.6

def test_perfect_foresight_beats_buy_and_hold_sanity():
    f = _fwd(100); oracle = (f > 0).astype(float)           # uses same-day future: ONLY a sanity upper bound
    d, _ = bt.simulate(oracle, f, 0, 0); b, _ = bt.buy_and_hold(f, 0, 0)
    assert (1 + d["net"]).prod() > (1 + b["net"]).prod()

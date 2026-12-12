"""Collector tests. The provider is MOCKED with a synthetic frame in yfinance's format - this is
a test fixture only; no synthetic data is ever used by the real collector."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd, pytest
import data_collection as dc

def fake_frame(start, end=None, split_on=None, n_days=60):
    idx = pd.bdate_range(start=start, periods=n_days)
    if end: idx = idx[idx < pd.Timestamp(end)]
    rng = np.random.default_rng(0)
    adj = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    close = adj.copy()
    if split_on is not None:                      # 2:1 split: raw price halves, adjusted is continuous
        close[idx >= split_on] = adj[idx >= split_on] / 2
        close[idx < split_on] = adj[idx < split_on]
        adj_close = np.where(idx >= split_on, close, close / 2)
    else:
        adj_close = adj
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Adj Close": adj_close, "Volume": 1000}, index=idx)

@pytest.fixture(autouse=True)
def no_sleep(monkeypatch): monkeypatch.setattr(dc.time, "sleep", lambda s: None)

def test_validate_symbol():
    assert dc.validate_symbol(" infy.ns ") == "INFY"
    assert dc.validate_symbol("M&M") == "M&M"
    with pytest.raises(ValueError): dc.validate_symbol("bad symbol!")

def test_adjustment_factor_applied_consistently():
    f = fake_frame("2024-01-01", split_on=pd.Timestamp("2024-02-01"))
    a = dc.to_adjusted(f)
    assert np.allclose(a["close"], f["Adj Close"].values)
    assert np.allclose(a["high"] / a["close"], 1.01)          # OHLC scaled by the same factor
    assert (a["close"].pct_change().abs().dropna() < 0.1).all()  # no fake -50% split crash
    assert (a["raw_close"].values == f["Close"].values).all()

def test_clean_drops_bad_rows():
    a = dc.to_adjusted(fake_frame("2024-01-01"))
    dup = pd.concat([a, a.iloc[[3]]])
    bad = dup.copy(); bad.loc[bad.index[5], "high"] = 0.01      # high below open/close
    out = dc.clean_ohlcv(bad, "INFY")
    assert not out["timestamp"].duplicated().any()
    assert (out["high"] >= out[["open", "close"]].max(axis=1) - 1e-6).all()
    assert list(out.columns) == dc.COLUMNS

def test_full_then_incremental_no_duplicates(tmp_path):
    calls = []
    def dl(sym, start, end):
        calls.append(start); return fake_frame("2024-01-01", end, n_days=80 if len(calls) > 1 else 60)
    r1 = dc.update_symbol("INFY", 1, raw_dir=tmp_path, downloader=dl)
    r2 = dc.update_symbol("INFY", 1, raw_dir=tmp_path, downloader=dl)
    assert r1["mode"] == "full" and r2["mode"] == "incremental"
    assert r2["rows"] == 80 and r2["rows"] > r1["rows"]
    stored = dc.load_stored("INFY", tmp_path)
    assert not stored["timestamp"].duplicated().any()
    assert pd.Timestamp(calls[1]) > pd.Timestamp(calls[0]) or calls[1] != calls[0]  # started later

def test_corporate_action_triggers_full_refresh(tmp_path):
    dc.update_symbol("INFY", 1, raw_dir=tmp_path, downloader=lambda s, a, b: fake_frame("2024-01-01"))
    def shifted(s, a, b):
        f = fake_frame("2024-01-01"); f["Adj Close"] *= 0.9; return f   # history re-adjusted
    r = dc.update_symbol("INFY", 1, raw_dir=tmp_path, downloader=shifted)
    assert r["mode"] == "full-refresh"

def test_one_failing_symbol_does_not_stop_batch(tmp_path):
    def dl(sym, a, b):
        if sym.startswith("BAD"): raise ConnectionError("blocked")
        return fake_frame("2024-01-01")
    out = dc.update_universe(["INFY", "BAD", "TCS"], 1, raw_dir=tmp_path, downloader=dl)
    assert sorted(out["symbol"]) == ["INFY", "TCS"]

def test_empty_response_is_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        dc.download_symbol("INFY", "2024-01-01", downloader=lambda *a: pd.DataFrame())

def test_combined_matches_loader_schema(tmp_path):
    dc.update_symbol("INFY", 1, raw_dir=tmp_path, downloader=lambda s, a, b: fake_frame("2024-01-01"))
    out = tmp_path / "all.csv"; dc.build_combined(tmp_path, out)
    from tradevision_dataloading import load_stock_data
    df = load_stock_data(str(out)); assert df["Stock"].nunique() == 1

def test_fix_legacy_csv_real_file(tmp_path):
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "combined_stocks.csv")
    out = dc.fix_legacy_csv(src, str(tmp_path / "fixed.csv"))
    # Remaining weekend dates are real NSE special sessions (e.g. Diwali Muhurat 2023-11-12).
    wk = set(out.loc[out.timestamp.dt.dayofweek >= 5, "timestamp"].dt.strftime("%Y-%m-%d"))
    assert wk == {"2023-11-12", "2024-01-20", "2024-03-02", "2024-05-18", "2025-02-01"}
    assert out.groupby("Stock").size().eq(854).all()            # 855 minus 1 partial intraday row each
    assert out.timestamp.max() == pd.Timestamp("2025-07-03")
    assert not out.duplicated(["Stock", "timestamp"]).any()

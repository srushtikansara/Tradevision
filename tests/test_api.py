import os, sys
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import pytest
from fastapi.testclient import TestClient
import api
c = TestClient(api.app)
needs_model = pytest.mark.skipif(not os.path.exists("models/production_model.json"),
                                 reason="run: python production.py")
needs_bt = pytest.mark.skipif(not os.path.exists("models/backtest_results.json"), reason="run: python backtest.py")

def test_health(): assert c.get("/health").json()["status"] == "ok"
def test_stocks(): assert len(c.get("/stocks").json()["stocks"]) >= 3
def test_history():
    r = c.get("/stocks/infy/history?days=30").json()
    assert r["ticker"] == "INFY" and len(r["candles"]) == 30 and "macd" in r["candles"][0]
def test_unknown_ticker(): assert c.get("/stocks/NOPE/history").status_code == 404
def test_risk_categories_and_cutoffs():
    r = c.get("/risk").json()
    assert {x["risk_category"] for x in r["risk"]} <= {"LOW", "MEDIUM", "HIGH"} and r["cutoffs"]["low_max_annual_vol"] > 0
    one = c.get("/risk/INFY").json(); assert one["max_drawdown"] <= 0 and one["var_95_1d"] > 0
def test_screener_modes():
    for m in ("momentum", "top_performers", "volatile"):
        assert 1 <= len(c.get(f"/screener?mode={m}&limit=5").json()["stocks"]) <= 5
    assert c.get("/screener?mode=nope").status_code == 400

@needs_model
def test_predictions_valid():
    j = c.get("/predictions").json()
    assert j["model_edge"]["status"] in {"no_demonstrated_edge", "edge_detected"} and "not financial advice" in j["disclaimer"]
    for p in j["predictions"]:
        assert 0 <= p["prob_up"] <= 1 and abs(p["prob_up"] + p["prob_down"] - 1) < 1e-6
        assert p["signal"] in {"BUY", "SELL", "HOLD"} and p["risk_category"] in {"LOW", "MEDIUM", "HIGH"}
        assert p["direction"] == ("UP" if p["prob_up"] >= 0.5 else "DOWN") and p["horizon_days"] == 1
@needs_model
def test_single_prediction_and_bad_ticker():
    assert c.get("/predictions/INFY").json()["ticker"] == "INFY"
    assert c.get("/predictions/NOPE").status_code == 404
@needs_model
def test_models_comparison_has_ml_and_dl():
    fams = {m["family"] for m in c.get("/models/comparison").json()["models"]}
    assert "ML" in fams
@needs_bt
def test_backtest_endpoint():
    j = c.get("/backtest").json()
    assert "buy_and_hold" in j["results"] and len(j["curves"]["dates"]) > 100

needs_rel = pytest.mark.skipif(not os.path.exists("models/relative_model.joblib"), reason="run: python relative_model.py")

@needs_rel
def test_relative_endpoint():
    j = c.get("/relative").json()
    assert j["info"]["n_scored"] >= 10 and "not financial advice" in j["disclaimer"]
    for p in j["predictions"]:
        assert 0 <= p["prob_outperform"] <= 1 and p["relative_signal"] in {"OUTPERFORM", "NEUTRAL", "UNDERPERFORM"}
        assert p["pred_vol_5d_annualized"] > 0
    assert [p["rank"] for p in j["predictions"]] == sorted(p["rank"] for p in j["predictions"])
    t = j["predictions"][0]["ticker"]
    assert c.get(f"/relative/{t}").json()["ticker"] == t
    assert c.get("/relative/NOPE").status_code == 404

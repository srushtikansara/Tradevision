import os, sys, json
ROOT = os.path.dirname(os.path.dirname(__file__)); sys.path.insert(0, ROOT)
import pytest, pandas as pd
import prediction_v2 as pv2, production

def test_signal_thresholds():
    assert pv2.get_signal(0.60, 0.55, 0.45) == "BUY" and pv2.get_signal(0.40, 0.55, 0.45) == "SELL"
    assert pv2.get_signal(0.50, 0.55, 0.45) == "HOLD"

def test_selection_uses_validation_not_test(tmp_path):
    ml = {"selected_on_validation": "A", "baselines": {}, "models": {
        "A": {"val": {"roc_auc": .52}, "test": {"roc_auc": .50}, "test_roc_auc_ci95_date_bootstrap": [.49, .51]}}}
    dl = {"models": {"G": {"val": {"roc_auc": .51}, "test": {"roc_auc": .99}, "test_roc_auc_ci95_date_bootstrap": [.9, 1]}}}
    json.dump(ml, open(tmp_path / "experiment_results.json", "w")); json.dump(dl, open(tmp_path / "dl_results.json", "w"))
    assert production.select(str(tmp_path))["name"] == "A"                  # higher VAL auc wins despite worse test

def test_edge_summary_flags_interval_containing_half(tmp_path):
    json.dump({"family": "dl", "name": "G", "n_models_compared": 11, "test_roc_auc": .515, "test_roc_auc_ci95": [.498, .534]},
              open(tmp_path / "production_model.json", "w"))
    assert pv2.model_edge_summary(str(tmp_path))["status"] == "no_demonstrated_edge"

@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "models", "production_model.json")), reason="no model")
def test_inference_matches_evaluation_pipeline():
    """Live prediction on data cut at a past date equals the stored out-of-sample probability for that date."""
    os.chdir(ROOT)
    p = "data/processed/stocks.csv"
    if not os.path.exists(p) or not os.path.exists("models/oos_predictions.csv"):
        pytest.skip("needs data/processed/stocks.csv and models/oos_predictions.csv")
    meta = json.load(open("models/production_model.json"))
    if meta["family"] != "dl":
        pytest.skip("consistency check implemented for the deep-learning production model")
    raw = pd.read_csv(p, parse_dates=["timestamp"]); oos = pd.read_csv("models/oos_predictions.csv", parse_dates=["timestamp"])
    day = oos[oos.segment == "test"].timestamp.sort_values().unique()[100]
    live = pv2.predict_latest(raw[raw.timestamp <= day]).set_index("Stock")
    e = oos[(oos.segment == "test") & (oos.timestamp == day)].set_index("Stock").proba
    ok = live.timestamp.reindex(e.index) == day
    assert ok.sum() > 30 and (live.prob_up.reindex(e.index)[ok] - e[ok]).abs().max() < 1e-5

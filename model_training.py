"""Baseline training (Random Forest vs XGBoost).

Phase 2 fixes: seeded models, a best-model selection that cannot return None, richer metrics,
and a metrics file for the API/dashboard.

KNOWN LIMITATION (fixed in Phase 5): the winner is still chosen on the test split, exactly like the
original project, so the baseline numbers stay comparable. Do not treat them as unbiased.
"""
import json
import logging
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from xgboost import XGBClassifier

from feature_engineering import FEATURES, engineer_features

logger = logging.getLogger(__name__)
SEED = 42
MODEL_PATH = "models/best_model.joblib"
METRICS_PATH = "models/metrics.json"


def split_data(df):
    """Chronological 80/20 split per stock (no shuffling)."""
    df = df.sort_values(["Stock", "timestamp"])
    train_list, test_list = [], []
    for _, g in df.groupby("Stock"):
        split = int(len(g) * 0.8)
        train_list.append(g.iloc[:split])
        test_list.append(g.iloc[split:])

    train_df = pd.concat(train_list)
    test_df = pd.concat(test_list)
    return (train_df[FEATURES], test_df[FEATURES],
            train_df["target"], test_df["target"])


def _evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    return {
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "majority_baseline_accuracy": float(1 - y_test.mean()),
    }


def train_models(df):
    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1,
                                 subsample=1.0, eval_metric="logloss", random_state=SEED),
    }

    results, best_name, best_model, best_score = {}, None, None, -1.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = _evaluate(model, X_test, y_test)
        logger.info("%s: %s", name, results[name])
        print(name, {k: round(v, 4) for k, v in results[name].items()})
        # >= with a -1 start: a model scoring F1 == 0 can still be selected (old code saved None).
        if results[name]["f1"] > best_score:
            best_name, best_model, best_score = name, model, results[name]["f1"]

    if best_model is None:
        raise RuntimeError("No model could be trained.")

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": best_model, "features": FEATURES, "name": best_name,
                 "horizon_days": 3, "version": pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")},
                MODEL_PATH)
    with open(METRICS_PATH, "w") as fh:
        json.dump({"best_model": best_name, "selected_on": "test split (baseline; see docstring)",
                   "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                   "models": results}, fh, indent=2)

    print("\nBEST MODEL:", best_name, "F1:", round(best_score, 4))
    return results


if __name__ == "__main__":
    from tradevision_dataloading import load_stock_data

    logging.basicConfig(level=logging.INFO)
    train_models(engineer_features(load_stock_data("combined_stocks.csv")))

"""Out-of-sample probabilities for backtesting and the dashboard.

For a given classical model (default: Random Forest with the hyper-parameters chosen in Phase 5):
* validation-segment probabilities come from a model trained on TRAIN only;
* test-segment probabilities come from a model trained on TRAIN+VAL (as in ml_experiments).
Nothing is predicted by a model that has seen that segment's labels.

Usage: python oos_predictions.py --data data/processed/stocks.csv
Writes models/oos_predictions.csv (Stock, timestamp, segment, proba).
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from features import feature_names
from ml_experiments import HORIZON, SEED, TARGET, load_dataset
from preprocessing import chronological_split, prune_correlated


def make(data_path: str, out_dir: str = "models", results_json: str | None = None) -> pd.DataFrame:
    results_json = results_json or os.path.join(out_dir, "experiment_results.json")
    params = {"max_depth": 8, "min_samples_leaf": 500, "max_features": "sqrt"}
    if os.path.exists(results_json):
        with open(results_json) as fh:
            params = json.load(fh)["models"]["Random Forest"]["best_params"]
    df = load_dataset(data_path)
    tr_m, va_m, te_m, _ = chronological_split(df, horizon=HORIZON)
    feats = prune_correlated(df.loc[tr_m, feature_names()], 0.95)
    mk = lambda: RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=SEED, **params)
    y = df[TARGET].astype(int)
    m_val = mk().fit(df.loc[tr_m, feats], y[tr_m])
    m_te = mk().fit(df.loc[tr_m | va_m, feats], y[tr_m | va_m])
    out = pd.concat([
        pd.DataFrame({"Stock": df.loc[va_m, "Stock"], "timestamp": df.loc[va_m, "timestamp"], "segment": "val",
                      "proba": m_val.predict_proba(df.loc[va_m, feats])[:, 1]}),
        pd.DataFrame({"Stock": df.loc[te_m, "Stock"], "timestamp": df.loc[te_m, "timestamp"], "segment": "test",
                      "proba": m_te.predict_proba(df.loc[te_m, feats])[:, 1]}),
    ], ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(os.path.join(out_dir, "oos_predictions.csv"), index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/stocks.csv")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    print(make(a.data, a.out).groupby("segment")["proba"].describe())

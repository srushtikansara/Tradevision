"""Phase 5: compare 7 classical ML models on next-day direction (y_dir_1d), leak-free.

Protocol (fixed in advance, not adjusted after seeing test results)
 1. Features v2 + targets; one global chronological split with a 5-day embargo (train/val/test).
 2. Correlation pruning (|r| > 0.95) and scaling are FIT ON TRAIN ONLY.
 3. Hyper-parameters: RandomizedSearchCV / GridSearchCV scored by ROC-AUC on expanding-window
    walk-forward folds INSIDE the train segment (never sees val or test).
 4. MODEL SELECTION uses the validation segment only (ROC-AUC).
 5. Every model is then refit on train+val with its chosen hyper-parameters and scored ONCE on the
    untouched test segment. Test numbers are reported for all models for a consistent comparison but
    were not used to choose anything.
 6. Honest context: majority-class baseline accuracy, and a date-block bootstrap CI for test ROC-AUC
    (rows on the same day are correlated, so a plain row bootstrap would be over-confident).

Usage:  python ml_experiments.py --data data/processed/stocks.csv [--quick]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from features import build_features_v2, feature_names
from preprocessing import (TrainOnlyScaler, chronological_split, prepare_panel, prune_correlated,
                           walk_forward_splits)
from targets import make_targets

logger = logging.getLogger("tradevision.ml")
SEED = 42
TARGET = "y_dir_1d"
HORIZON = 5            # embargo in trading days (>= longest label horizon used, the 5-day target)
SVM_MAX_ROWS = 12_000  # RBF-SVM is O(n^2): trained on an evenly spaced chronological subsample


def load_dataset(path: str):
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    df = make_targets(build_features_v2(prepare_panel(raw)))
    df = df.dropna(subset=[TARGET]).sort_values(["timestamp", "Stock"]).reset_index(drop=True)
    return df


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6))),
        "brier": float(brier_score_loss(y, proba)),
        "pred_up_rate": float(pred.mean()),
    }


def date_block_bootstrap_auc(dates, y, proba, n=300, seed=SEED):
    """95% CI for ROC-AUC resampling whole trading days (keeps same-day correlation)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"d": dates, "y": y, "p": proba})
    groups = {d: g for d, g in df.groupby("d")}
    keys = np.array(list(groups))
    out = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        s = pd.concat([groups[k] for k in pick])
        if s["y"].nunique() == 2:
            out.append(roc_auc_score(s["y"], s["p"]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def wf_cv(X_train_df, dates_train, n_splits=4):
    """Positional (train_idx, val_idx) pairs for sklearn, from walk-forward folds on the train segment."""
    tmp = pd.DataFrame({"timestamp": dates_train})
    folds = []
    for tr, va in walk_forward_splits(tmp, n_splits=n_splits, horizon=HORIZON,
                                      min_train_frac=0.4, val_frac=0.12):
        folds.append((np.where(tr)[0], np.where(va)[0]))
    return folds


def model_specs(quick: bool):
    """name -> (estimator, param_space, search_kind, n_iter, needs_scaling)."""
    n_it = 4 if quick else 12
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {"C": [0.0005, 0.005, 0.05, 0.5, 5], "penalty": ["l2"]}, "grid", None, True),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [2, 3, 4, 6, 8], "min_samples_leaf": [100, 250, 500, 1000]}, "grid", None, False),
        "Random Forest": (
            RandomForestClassifier(n_estimators=150, n_jobs=2, random_state=SEED),
            {"max_depth": [3, 5, 8, 12], "min_samples_leaf": [50, 100, 250, 500],
             "max_features": ["sqrt", 0.3, 0.5]}, "random", n_it, False),
        "XGBoost": (
            XGBClassifier(n_estimators=300, eval_metric="logloss", n_jobs=2, random_state=SEED,
                          tree_method="hist"),
            {"max_depth": [2, 3, 4, 5], "learning_rate": [0.01, 0.03, 0.05, 0.1],
             "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.5, 0.8, 1.0],
             "min_child_weight": [5, 20, 50], "reg_lambda": [1, 10, 50]}, "random", n_it, False),
        "LightGBM": (
            LGBMClassifier(n_estimators=300, n_jobs=2, random_state=SEED, verbose=-1),
            {"num_leaves": [4, 8, 16, 31], "learning_rate": [0.01, 0.03, 0.05, 0.1],
             "subsample": [0.6, 0.8, 1.0], "subsample_freq": [1], "colsample_bytree": [0.5, 0.8, 1.0],
             "min_child_samples": [50, 100, 300], "reg_lambda": [0, 10, 50]}, "random", n_it, False),
        "SVM (RBF)": (
            SVC(kernel="rbf", probability=True, random_state=SEED),
            {"C": [0.1, 1.0], "gamma": ["scale", 0.01]}, "grid", None, True),
        "KNN": (
            KNeighborsClassifier(n_jobs=2),
            {"n_neighbors": [25, 50, 100, 200, 400], "weights": ["uniform", "distance"]}, "grid", None, True),
    }


def subsample_even(n_rows, k):
    return np.arange(n_rows) if n_rows <= k else np.unique(np.linspace(0, n_rows - 1, k).astype(int))


def run(data_path: str, out_dir: str = "models", quick: bool = False, only=None):
    t0 = time.time()
    df = load_dataset(data_path)
    F_all = feature_names()
    tr_m, va_m, te_m, info = chronological_split(df, horizon=HORIZON)
    tr, va, te = df[tr_m], df[va_m], df[te_m]
    feats = prune_correlated(tr[F_all], 0.95)            # fit on TRAIN only
    logger.info("rows train/val/test = %d/%d/%d | features %d -> %d after pruning",
                len(tr), len(va), len(te), len(F_all), len(feats))

    y_tr, y_va, y_te = tr[TARGET].astype(int).values, va[TARGET].astype(int).values, te[TARGET].astype(int).values
    base = {
        "majority_up_accuracy_test": float(max(y_te.mean(), 1 - y_te.mean())),
        "test_up_rate": float(y_te.mean()), "val_up_rate": float(y_va.mean()),
        "train_up_rate": float(y_tr.mean()),
    }
    scaler_tr = TrainOnlyScaler().fit(tr[feats])
    trva = pd.concat([tr, va])
    y_trva = trva[TARGET].astype(int).values
    scaler_trva = TrainOnlyScaler().fit(trva[feats])
    folds_tr = wf_cv(tr, tr["timestamp"].values)
    logger.info("walk-forward CV folds (train rows, val rows): %s", [(len(a), len(b)) for a, b in folds_tr])

    results, fitted = {}, {}
    for name, (est, space, kind, n_iter, scaled) in model_specs(quick).items():
        if only and name not in only:
            continue
        ts = time.time()
        Xtr = scaler_tr.transform(tr[feats]).values if scaled else tr[feats].values
        Xva = scaler_tr.transform(va[feats]).values if scaled else va[feats].values
        idx = subsample_even(len(Xtr), SVM_MAX_ROWS) if name.startswith("SVM") else np.arange(len(Xtr))
        cv = folds_tr
        if name.startswith("SVM"):                         # remap folds onto the subsample
            pos = {p: i for i, p in enumerate(idx)}
            cv = [([pos[p] for p in a if p in pos], [pos[p] for p in b if p in pos]) for a, b in folds_tr]
        search = (GridSearchCV(est, space, scoring="roc_auc", cv=cv, n_jobs=1, refit=True)
                  if kind == "grid" else
                  RandomizedSearchCV(est, space, n_iter=n_iter, scoring="roc_auc", cv=cv, n_jobs=1,
                                     random_state=SEED, refit=True))
        search.fit(Xtr[idx], y_tr[idx])
        p_val = search.best_estimator_.predict_proba(Xva)[:, 1]
        results[name] = {
            "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
            "cv_roc_auc_walk_forward": float(search.best_score_),
            "val": metrics(y_va, p_val),
            "train_rows_used": int(len(idx)),
            "seconds_tuning": round(time.time() - ts, 1),
        }
        fitted[name] = (search.best_params_, scaled)
        logger.info("%-20s cv_auc=%.4f val_auc=%.4f (%ss)", name, search.best_score_,
                    results[name]["val"]["roc_auc"], results[name]["seconds_tuning"])

    # ── 4. selection on VALIDATION only
    best_name = max(results, key=lambda n: results[n]["val"]["roc_auc"])

    # ── 5. refit on train+val, score ONCE on test
    best_bundle = None
    for name, (params, scaled) in fitted.items():
        est = model_specs(quick)[name][0].set_params(**params)
        Xa = scaler_trva.transform(trva[feats]).values if scaled else trva[feats].values
        Xt = scaler_trva.transform(te[feats]).values if scaled else te[feats].values
        idx = subsample_even(len(Xa), SVM_MAX_ROWS) if name.startswith("SVM") else np.arange(len(Xa))
        est.fit(Xa[idx], y_trva[idx])
        p_te = est.predict_proba(Xt)[:, 1]
        results[name]["test"] = metrics(y_te, p_te)
        results[name]["test_roc_auc_ci95_date_bootstrap"] = date_block_bootstrap_auc(
            te["timestamp"].values, y_te, p_te)
        if name == best_name:
            best_bundle = {"model": est, "name": name, "features": feats, "scaled": scaled,
                           "scaler": scaler_trva if scaled else None, "target": TARGET,
                           "horizon_days": 1, "params": params,
                           "version": pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")}
            if hasattr(est, "feature_importances_"):
                imp = pd.Series(est.feature_importances_, index=feats).sort_values(ascending=False)
                results[name]["top_features"] = {k: float(v) for k, v in imp.head(10).items()}

    out = {
        "protocol": __doc__.strip().split("Usage:")[0].strip(),
        "target": f"{TARGET}: next trading day adjusted close > today's",
        "split": {k: str(v) for k, v in vars(info).items()},
        "rows": {"train": len(tr), "val": len(va), "test": len(te)},
        "stocks": int(df["Stock"].nunique()),
        "features_after_pruning": feats,
        "baselines": base,
        "selected_on_validation": best_name,
        "models": results,
        "quick_mode": quick,
        "total_seconds": round(time.time() - t0, 1),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "experiment_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    if best_bundle is not None and not quick:
        joblib.dump(best_bundle, os.path.join(out_dir, "best_model_v2.joblib"))
    return out


def print_table(out):
    print(f"\nSelected on validation: {out['selected_on_validation']}")
    print(f"Majority-class test accuracy baseline: {out['baselines']['majority_up_accuracy_test']:.4f}\n")
    hdr = f"{'Model':<20}{'cvAUC':>7}{'valAUC':>8}{'testAUC':>9}{'AUC 95% CI':>16}{'testAcc':>9}{'balAcc':>8}{'F1':>7}"
    print(hdr)
    for n, r in out["models"].items():
        t = r.get("test", {})
        ci = r.get("test_roc_auc_ci95_date_bootstrap", [np.nan, np.nan])
        print(f"{n:<20}{r['cv_roc_auc_walk_forward']:>7.4f}{r['val']['roc_auc']:>8.4f}{t.get('roc_auc', np.nan):>9.4f}"
              f"  [{ci[0]:.3f},{ci[1]:.3f}]{t.get('accuracy', np.nan):>9.4f}{t.get('balanced_accuracy', np.nan):>8.4f}"
              f"{t.get('f1', np.nan):>7.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/stocks.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--quick", action="store_true", help="fewer search iterations (smoke test)")
    ap.add_argument("--only", nargs="*", help="subset of model names")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print_table(run(a.data, a.out, a.quick, a.only))

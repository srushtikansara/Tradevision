"""Accuracy experiments (protocol fixed BEFORE running; every result is reported).

Question: can we get a measurably better signal by changing what we predict and what we feed the model?

Experiments (same chronological split, 5-day embargo, train-only fitting as Phase 5):
  A  y_dir_1d  + v2 features                     (baseline from Phase 5)
  B  y_dir_1d  + v2 + market/relative features
  C  y_rel_1d  + v2 + market/relative features   (beats the same-day MEDIAN stock tomorrow)
  D  y_dir_5d  + v2 + market/relative features
  E  y_rel_5d  + v2 + market/relative features
  V  volatility: next-5-day realised volatility (regression) vs a naive "current vol" baseline
  S  sanity: train labels shuffled -> test AUC must be ~0.5 (detects leakage)

Models: Logistic Regression and LightGBM, small search on walk-forward folds inside train (ROC-AUC),
chosen on validation, refit on train+val, scored once on test. Number of hypotheses tested is stated in
the output so results are read with multiple-comparison caution.
Market/relative features use only same-day (or earlier) information across the universe, so they are
available at the close of day t.
"""
from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from features import build_features_v2, feature_names
from ml_experiments import SEED, date_block_bootstrap_auc, metrics, wf_cv
from preprocessing import TrainOnlyScaler, chronological_split, prepare_panel, prune_correlated
from targets import make_targets

logger = logging.getLogger("tradevision.v3")
HORIZON = 5


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("timestamp")
    df["mkt_ret_1"] = g["ret_1"].transform("mean")
    df["mkt_roc_5"] = g["roc_5"].transform("mean")
    df["mkt_roc_20"] = g["roc_20"].transform("mean")
    df["mkt_breadth_sma50"] = g["sma_ratio_50"].transform(lambda s: (s > 0).mean())
    df["mkt_vol_20"] = g["vol_std_20"].transform("mean")
    df["rel_ret_1"] = df["ret_1"] - df["mkt_ret_1"]
    df["rel_roc_5"] = df["roc_5"] - df["mkt_roc_5"]
    df["rel_roc_20"] = df["roc_20"] - df["mkt_roc_20"]
    df["rel_vol"] = df["vol_std_20"] / df["mkt_vol_20"].replace(0, np.nan)
    for c in ("roc_5", "roc_20", "rsi_14", "vol_std_20", "vol_ma_ratio_20"):
        df[f"cs_rank_{c}"] = g[c].rank(pct=True)
    return df.replace([np.inf, -np.inf], np.nan)


MARKET_FEATURES = ["mkt_ret_1", "mkt_roc_5", "mkt_roc_20", "mkt_breadth_sma50", "mkt_vol_20", "rel_ret_1",
                   "rel_roc_5", "rel_roc_20", "rel_vol", "cs_rank_roc_5", "cs_rank_roc_20", "cs_rank_rsi_14",
                   "cs_rank_vol_std_20", "cs_rank_vol_ma_ratio_20"]


def add_targets_v3(df: pd.DataFrame) -> pd.DataFrame:
    df = make_targets(df)                                   # fwd_ret_1/5, y_dir_1d/5d, ...
    for h in (1, 5):
        med = df.groupby("timestamp")[f"fwd_ret_{h}"].transform("median")
        df[f"y_rel_{h}d"] = np.where(df[f"fwd_ret_{h}"].notna(), (df[f"fwd_ret_{h}"] > med).astype(float), np.nan)
    ret1 = df.groupby("Stock")["close"].pct_change()
    sq = pd.concat([(ret1.groupby(df["Stock"]).shift(-k)) ** 2 for k in range(1, 6)], axis=1)
    df["rv_5"] = np.sqrt(sq.mean(axis=1, skipna=False))
    df["y_logvol_5"] = np.log(df["rv_5"] + 1e-6)
    return df


def daily_rank_ic(dates, score, realised):
    d = pd.DataFrame({"d": dates, "s": score, "r": realised}).dropna()
    ics = d.groupby("d").apply(lambda g: spearmanr(g["s"], g["r"])[0] if len(g) > 10 else np.nan, include_groups=False).dropna()
    t = ics.mean() / (ics.std() / np.sqrt(len(ics))) if len(ics) > 1 else np.nan
    return float(ics.mean()), float(t), int(len(ics))


def quintile_spread_bps(dates, score, realised):
    d = pd.DataFrame({"d": dates, "s": score, "r": realised}).dropna()
    def f(g):
        if len(g) < 10:
            return np.nan
        q = g["s"].rank(pct=True)
        return g.loc[q > 0.8, "r"].mean() - g.loc[q <= 0.2, "r"].mean()
    return float(d.groupby("d").apply(f, include_groups=False).mean() * 1e4)


def classifier_specs(quick):
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED),
                                {"C": [0.0005, 0.005, 0.05, 0.5]}, "grid", None, True),
        "LightGBM": (LGBMClassifier(n_estimators=200, n_jobs=2, random_state=SEED, verbose=-1),
                     {"num_leaves": [4, 8, 16], "learning_rate": [0.01, 0.03, 0.05], "subsample": [0.7, 1.0],
                      "subsample_freq": [1], "colsample_bytree": [0.5, 0.8], "min_child_samples": [100, 300],
                      "reg_lambda": [1, 20]}, "random", 3 if quick else 8, False),
    }


def run_classification(df, feats_all, target, fwd_col, quick=False, shuffle=False):
    d = df.dropna(subset=[target]).sort_values(["timestamp", "Stock"]).reset_index(drop=True)
    tr_m, va_m, te_m, info = chronological_split(d, horizon=HORIZON)
    feats = prune_correlated(d.loc[tr_m, feats_all], 0.95)
    tr, va, te = d[tr_m], d[va_m], d[te_m]
    trva = pd.concat([tr, va])
    y_tr, y_va, y_te = (x[target].astype(int).values for x in (tr, va, te))
    y_trva = trva[target].astype(int).values
    if shuffle:
        rng = np.random.default_rng(SEED)
        y_tr, y_trva = rng.permutation(y_tr), rng.permutation(y_trva)
    sc_tr, sc_trva = TrainOnlyScaler().fit(tr[feats]), TrainOnlyScaler().fit(trva[feats])
    folds = wf_cv(tr, tr["timestamp"].values, n_splits=3)
    res = {"rows": {"train": len(tr), "val": len(va), "test": len(te)}, "n_features": len(feats),
           "test_up_rate": float(y_te.mean()), "majority_accuracy_test": float(max(y_te.mean(), 1 - y_te.mean())), "models": {}}
    for name, (est, space, kind, n_iter, scaled) in classifier_specs(quick).items():
        Xtr = sc_tr.transform(tr[feats]).values if scaled else tr[feats].values
        Xva = sc_tr.transform(va[feats]).values if scaled else va[feats].values
        s = (GridSearchCV(est, space, scoring="roc_auc", cv=folds, n_jobs=1) if kind == "grid" else
             RandomizedSearchCV(est, space, n_iter=n_iter, scoring="roc_auc", cv=folds, n_jobs=1, random_state=SEED))
        s.fit(Xtr, y_tr)
        va_auc = metrics(y_va, s.best_estimator_.predict_proba(Xva)[:, 1])["roc_auc"]
        m = est.set_params(**s.best_params_)
        Xa = sc_trva.transform(trva[feats]).values if scaled else trva[feats].values
        Xt = sc_trva.transform(te[feats]).values if scaled else te[feats].values
        m.fit(Xa, y_trva)
        p = m.predict_proba(Xt)[:, 1]
        r = {"val_roc_auc": va_auc, "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in s.best_params_.items()},
             "test": metrics(y_te, p),
             "test_roc_auc_ci95": date_block_bootstrap_auc(te["timestamp"].values, y_te, p, n=200)}
        ic, t, n = daily_rank_ic(te["timestamp"].values, p, te[fwd_col].values)
        r["test_rank_ic"], r["test_rank_ic_tstat"] = ic, t
        r["test_top_minus_bottom_quintile_bps_per_day_gross"] = quintile_spread_bps(te["timestamp"].values, p, te[fwd_col].values)
        res["models"][name] = r
    res["selected_on_validation"] = max(res["models"], key=lambda n: res["models"][n]["val_roc_auc"])
    return res


def run_permutation_null(df, feats_all, target, fwd_col, params, n=20):
    """Proper permutation test: refit with SHUFFLED training labels n times and score on the real test set.
    The spread of those results is what 'no signal' looks like for this exact model and data."""
    d = df.dropna(subset=[target]).sort_values(["timestamp", "Stock"]).reset_index(drop=True)
    tr_m, va_m, te_m, _ = chronological_split(d, horizon=HORIZON)
    feats = prune_correlated(d.loc[tr_m, feats_all], 0.95)
    trva, te = d[tr_m | va_m], d[te_m]
    y_trva, y_te = trva[target].astype(int).values, te[target].astype(int).values
    aucs, ics = [], []
    for i in range(n):
        y_sh = np.random.default_rng(1000 + i).permutation(y_trva)
        m = LGBMClassifier(n_estimators=200, n_jobs=2, random_state=SEED, verbose=-1, **params).fit(trva[feats].values, y_sh)
        p = m.predict_proba(te[feats].values)[:, 1]
        aucs.append(metrics(y_te, p)["roc_auc"]); ics.append(daily_rank_ic(te["timestamp"].values, p, te[fwd_col].values)[0])
    return {"n_shuffles": n, "null_auc_mean": float(np.mean(aucs)), "null_auc_sd": float(np.std(aucs)),
            "null_auc_min_max": [float(np.min(aucs)), float(np.max(aucs))], "null_rank_ic_mean": float(np.mean(ics)),
            "null_rank_ic_sd": float(np.std(ics)), "null_aucs": [float(a) for a in aucs], "null_ics": [float(x) for x in ics]}


def run_volatility(df, feats_all, quick=False):
    d = df.dropna(subset=["y_logvol_5"]).sort_values(["timestamp", "Stock"]).reset_index(drop=True)
    tr_m, va_m, te_m, _ = chronological_split(d, horizon=HORIZON)
    feats = prune_correlated(d.loc[tr_m, feats_all], 0.95)
    tr, va, te = d[tr_m], d[va_m], d[te_m]
    trva = pd.concat([tr, va])
    cand = [{"num_leaves": nl, "learning_rate": lr, "min_child_samples": 200} for nl in (8, 16) for lr in (0.03, 0.06)]
    best, best_r2 = None, -9
    for c in cand:
        m = LGBMRegressor(n_estimators=250, n_jobs=2, random_state=SEED, verbose=-1, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, **c).fit(tr[feats], tr["y_logvol_5"])
        r2 = r2_score(va["y_logvol_5"], m.predict(va[feats]))
        if r2 > best_r2:
            best, best_r2 = c, r2
    m = LGBMRegressor(n_estimators=250, n_jobs=2, random_state=SEED, verbose=-1, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.7, **best).fit(trva[feats], trva["y_logvol_5"])
    pred = m.predict(te[feats])
    naive = np.log(te["vol_std_20"].values + 1e-6)
    # naive baseline is scaled by a train-fitted linear map so R2 is a fair comparison
    a, b = np.polyfit(np.log(trva["vol_std_20"] + 1e-6), trva["y_logvol_5"], 1)
    naive_fit = a * naive + b
    y = te["y_logvol_5"].values
    return {"val_r2": best_r2, "params": best,
            "test_r2_model": float(r2_score(y, pred)), "test_r2_naive_current_vol": float(r2_score(y, naive_fit)),
            "test_spearman_model": float(spearmanr(y, pred)[0]), "test_spearman_naive": float(spearmanr(y, naive)[0]),
            "rows_test": len(te), "note": "Volatility is predictable (clustering); a good result here is expected and useful for risk sizing."}


def run(data_path, out_dir="models", quick=False):
    t0 = time.time()
    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = add_targets_v3(add_market_features(build_features_v2(prepare_panel(raw))))
    base, ext = feature_names(), feature_names() + MARKET_FEATURES
    out = {"hypotheses_tested": 7, "experiments": {}}
    plan = [("A_dir_1d_base_features", base, "y_dir_1d", "fwd_ret_1"),
            ("B_dir_1d_market_features", ext, "y_dir_1d", "fwd_ret_1"),
            ("C_rel_1d_market_features", ext, "y_rel_1d", "fwd_ret_1"),
            ("D_dir_5d_market_features", ext, "y_dir_5d", "fwd_ret_5"),
            ("E_rel_5d_market_features", ext, "y_rel_5d", "fwd_ret_5")]
    for name, feats, target, fwd in plan:
        out["experiments"][name] = run_classification(df, feats, target, fwd, quick)
        r = out["experiments"][name]; sel = r["models"][r["selected_on_validation"]]
        logger.info("%s selected=%s val_auc=%.4f test_auc=%.4f IC=%.4f", name, r["selected_on_validation"],
                    sel["val_roc_auc"], sel["test"]["roc_auc"], sel["test_rank_ic"])
    out["experiments"]["C0_rel_1d_base_features_only"] = run_classification(df, base, "y_rel_1d", "fwd_ret_1", quick)
    c = out["experiments"]["C_rel_1d_market_features"]
    null = run_permutation_null(df, ext, "y_rel_1d", "fwd_ret_1", c["models"]["LightGBM"]["best_params"], 5 if quick else 20)
    real_auc, real_ic = c["models"]["LightGBM"]["test"]["roc_auc"], c["models"]["LightGBM"]["test_rank_ic"]
    null["real_auc"], null["real_rank_ic"] = real_auc, real_ic
    null["p_value_auc"] = float((1 + sum(a >= real_auc for a in null["null_aucs"])) / (1 + len(null["null_aucs"])))
    null["p_value_rank_ic"] = float((1 + sum(x >= real_ic for x in null["null_ics"])) / (1 + len(null["null_ics"])))
    out["experiments"]["S_permutation_null_on_C"] = null
    out["experiments"]["V_volatility_5d"] = run_volatility(df, ext, quick)
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "experiments_v3.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def print_report(out):
    print(f"\nhypotheses tested: {out['hypotheses_tested']}\n")
    print(f"{'experiment':<30}{'model(sel on val)':<20}{'valAUC':>8}{'testAUC':>9}{'AUC 95% CI':>16}{'acc':>7}{'base':>7}{'rankIC':>8}{'IC t':>6}{'Q5-Q1 bps/d':>12}")
    for n, r in out["experiments"].items():
        if "models" not in r:
            continue
        s = r["models"][r["selected_on_validation"]]; ci = s["test_roc_auc_ci95"]
        print(f"{n:<30}{r['selected_on_validation']:<20}{s['val_roc_auc']:>8.4f}{s['test']['roc_auc']:>9.4f}  [{ci[0]:.3f},{ci[1]:.3f}]"
              f"{s['test']['accuracy']:>7.3f}{r['majority_accuracy_test']:>7.3f}{s['test_rank_ic']:>8.4f}{s['test_rank_ic_tstat']:>6.1f}"
              f"{s['test_top_minus_bottom_quintile_bps_per_day_gross']:>12.1f}")
    n = out["experiments"]["S_permutation_null_on_C"]
    print(f"\nPermutation null (C, LightGBM, {n['n_shuffles']} shuffles): AUC mean {n['null_auc_mean']:.4f} sd {n['null_auc_sd']:.4f} "
          f"range {n['null_auc_min_max'][0]:.4f}-{n['null_auc_min_max'][1]:.4f}; real AUC {n['real_auc']:.4f} (p={n['p_value_auc']:.3f}); "
          f"rank IC null {n['null_rank_ic_mean']:.4f} sd {n['null_rank_ic_sd']:.4f}, real {n['real_rank_ic']:.4f} (p={n['p_value_rank_ic']:.3f})")
    v = out["experiments"]["V_volatility_5d"]
    print(f"\nVolatility 5d: model R2={v['test_r2_model']:.3f} vs naive current-vol R2={v['test_r2_naive_current_vol']:.3f}; "
          f"Spearman {v['test_spearman_model']:.3f} vs {v['test_spearman_naive']:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/stocks.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    print_report(run(a.data, a.out, a.quick))

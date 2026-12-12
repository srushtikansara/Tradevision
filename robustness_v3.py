"""Robustness checks for the relative-return signal (experiment C of experiments_v3.py).

1. Yearly walk-forward: for each calendar year Y, train on all data before Y (5-day embargo) and test on Y.
   A real effect should show up with the same sign in most years, not just in one lucky period.
2. Cost-aware long-only backtest on the Phase-5 test period (2025-07 to 2026-11): hold the top-quintile
   stocks ranked by P(beats median), daily rebalanced, and a lower-turnover variant using a 5-day average
   of the probability. Same costs as backtest.py (10 bps + 5 bps slippage per side), 1/N capital slot per stock.
Both variants are reported; none is selected on test results. The long-only versions need no shorting.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from experiments_v3 import (SEED, HORIZON, MARKET_FEATURES, add_market_features, add_targets_v3, daily_rank_ic, quintile_spread_bps)
from features import build_features_v2, feature_names
from ml_experiments import metrics
from preprocessing import chronological_split, prepare_panel, prune_correlated
import backtest as bt


def run(data_path, params, out_dir="models"):
    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = add_targets_v3(add_market_features(build_features_v2(prepare_panel(raw))))
    feats_all = feature_names() + MARKET_FEATURES
    d = df.dropna(subset=["y_rel_1d"]).sort_values(["timestamp", "Stock"]).reset_index(drop=True)
    dates = np.sort(d["timestamp"].unique())
    out = {"yearly": []}
    for year in range(2020, 2027):
        start = pd.Timestamp(f"{year}-01-01")
        first_i = int(np.searchsorted(dates, np.datetime64(start)))
        if first_i - HORIZON - 1 < 200:
            continue
        train = d[d["timestamp"] <= dates[first_i - HORIZON - 1]]
        test = d[(d["timestamp"] >= start) & (d["timestamp"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(test) < 500:
            continue
        feats = prune_correlated(train[feats_all], 0.95)
        m = LGBMClassifier(n_estimators=200, n_jobs=2, random_state=SEED, verbose=-1, **params).fit(train[feats].values, train["y_rel_1d"].astype(int).values)
        p = m.predict_proba(test[feats].values)[:, 1]
        ic, t, n = daily_rank_ic(test["timestamp"].values, p, test["fwd_ret_1"].values)
        met = metrics(test["y_rel_1d"].astype(int).values, p)
        out["yearly"].append({"year": year, "test_rows": len(test), "roc_auc": met["roc_auc"], "accuracy": met["accuracy"],
                              "rank_ic": ic, "ic_tstat": t,
                              "q5_minus_q1_bps_per_day_gross": quintile_spread_bps(test["timestamp"].values, p, test["fwd_ret_1"].values)})
    out["yearly_summary"] = {"years_positive_ic": int(sum(y["rank_ic"] > 0 for y in out["yearly"])), "years": len(out["yearly"]),
                             "mean_ic": float(np.mean([y["rank_ic"] for y in out["yearly"]]))}

    # ---- cost-aware long-only on the Phase-5 test period
    tr_m, va_m, te_m, info = chronological_split(d, horizon=HORIZON)
    feats = prune_correlated(d.loc[tr_m, feats_all], 0.95)
    trva, te = d[tr_m | va_m], d[te_m]
    m = LGBMClassifier(n_estimators=200, n_jobs=2, random_state=SEED, verbose=-1, **params).fit(trva[feats].values, trva["y_rel_1d"].astype(int).values)
    te = te.assign(p=m.predict_proba(te[feats].values)[:, 1])
    P = te.pivot(index="timestamp", columns="Stock", values="p").sort_index()
    fwd = bt.wide(d, "fwd_ret_1").reindex(P.index).dropna(how="all")
    P = P.reindex(fwd.index)
    variants = {"top_quintile_daily": bt.top_quantile_signal(P, 0.2),
                "top_quintile_5d_avg_prob": bt.top_quantile_signal(P.rolling(5, min_periods=1).mean(), 0.2),
                "top_third_5d_avg_prob": bt.top_quantile_signal(P.rolling(5, min_periods=1).mean(), 1 / 3)}
    bh_d, bh_t = bt.buy_and_hold(fwd)
    out["backtest_period"] = [str(fwd.index.min().date()), str(fwd.index.max().date())]
    out["buy_and_hold"] = bt.summarize(bh_d, bh_t)
    out["long_only"] = {}
    for k, sig in variants.items():
        dd, tt = bt.simulate(sig, fwd)
        s = bt.summarize(dd, tt)
        s["null_shifted_signal"] = bt.random_baseline(sig, fwd, n=50)
        # same-exposure benchmark: equal-weight all stocks scaled to the same average exposure, no costs on exposure
        out["long_only"][k] = s
    os.makedirs(out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(out_dir, "robustness_v3.json"), "w"), indent=2, default=str)
    return out


if __name__ == "__main__":
    ex = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "models/experiments_v3.json"))
    params = ex["experiments"]["C_rel_1d_market_features"]["models"]["LightGBM"]["best_params"]
    r = run(sys.argv[1] if len(sys.argv) > 1 else "data/processed/stocks.csv", params)
    print(pd.DataFrame(r["yearly"]).round(4).to_string(index=False)); print(r["yearly_summary"])
    print("B&H", {k: round(v, 4) for k, v in r["buy_and_hold"].items() if isinstance(v, float)})
    for k, s in r["long_only"].items():
        print(k, {m: round(s[m], 4) for m in ("total_return", "gross_total_return", "total_cost_drag", "sharpe", "avg_exposure", "avg_daily_turnover")}, "null mean", round(s["null_shifted_signal"]["total_return_mean"], 4))

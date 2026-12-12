"""REST API for the TradeVision frontend (Lovable/React) and any other client.

Run:  uvicorn api:app --reload --port 8000        Docs: http://localhost:8000/docs
Data: first existing of $TRADEVISION_DATA, data/processed/stocks.csv, combined_stocks_fixed.csv,
      combined_stocks.csv.
Model artefacts are produced by: ml_experiments.py, dl_models.py, oos_predictions.py, backtest.py
"""
import json
import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import prediction_v2 as pv2
import relative_model as rm
from feature_engineering import build_features as legacy_features
from risk import risk_report, universe_risk
from tradevision_dataloading import load_stock_data

logger = logging.getLogger("tradevision.api")
DISCLAIMER = pv2.DISCLAIMER
MODELS_DIR = os.environ.get("TRADEVISION_MODELS", "models")

app = FastAPI(title="TradeVision AI API", version="0.4.0")
_origins = os.environ.get("ALLOWED_ORIGINS", "*").split(",")      # tighten to your frontend URL in production
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET"], allow_headers=["*"])


def data_path():
    for p in [os.environ.get("TRADEVISION_DATA"), "data/processed/stocks.csv",
              "combined_stocks_fixed.csv", "combined_stocks.csv"]:
        if p and os.path.exists(p):
            return p
    raise HTTPException(503, "No dataset found. Run: python data_collection.py")


def _stamp(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0


def _mp(name):
    return os.path.join(MODELS_DIR, name)


@lru_cache(maxsize=2)
def _data(path, stamp):
    raw = load_stock_data(path)
    return raw, legacy_features(raw)          # features used only for chart overlays (display)


@lru_cache(maxsize=2)
def _preds(path, dstamp, mstamp):
    raw, _ = _data(path, dstamp)
    prod = pv2.load_production(MODELS_DIR)
    return pv2.predict_latest(raw, prod, pv2.load_signal_config(_mp("signal_config.json")))


@lru_cache(maxsize=2)
def _rel(path, dstamp, mstamp):
    raw, _ = _data(path, dstamp)
    return rm.predict_latest_relative(raw, rm.load_bundle(MODELS_DIR))


@lru_cache(maxsize=2)
def _risk(path, dstamp):
    raw, _ = _data(path, dstamp)
    return universe_risk(raw)


def _load():
    p = data_path()
    return _data(p, _stamp(p)), p


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _records(df, cols):
    return [{c: _clean(r[c]) for c in cols} for _, r in df.iterrows()]


def _check_ticker(t, raw):
    t = t.upper()
    if t not in set(raw["Stock"]):
        raise HTTPException(404, f"Unknown ticker '{t}'")
    return t


def _json_file(name, hint):
    p = _mp(name)
    if not os.path.exists(p):
        raise HTTPException(503, f"{name} not found. {hint}")
    with open(p) as fh:
        return json.load(fh)


@app.get("/health")
def health():
    return {"status": "ok", "dataset": os.path.exists("data/processed/stocks.csv") or os.path.exists("combined_stocks.csv"),
            "production_model": os.path.exists(_mp("production_model.json")),
            "dl_results": os.path.exists(_mp("dl_results.json")),
            "backtest": os.path.exists(_mp("backtest_results.json")),
            "relative_model": os.path.exists(_mp(rm.BUNDLE))}


@app.get("/stocks")
def stocks():
    (raw, _), _p = _load()
    out = []
    for t, g in raw.groupby("Stock"):
        last, prev = g.iloc[-1], g.iloc[-2]
        out.append({"ticker": t, "last_close": _clean(last["close"]),
                    "day_change_pct": _clean((last["close"] / prev["close"] - 1) * 100),
                    "volume": _clean(last["volume"]), "as_of": _clean(last["timestamp"]), "rows": int(len(g))})
    return {"stocks": out}


@app.get("/stocks/{ticker}/history")
def history(ticker: str, days: int = 180):
    (raw, feat), _p = _load()
    ticker = _check_ticker(ticker, raw)
    df = feat[feat["Stock"] == ticker].tail(max(10, min(days, 2000)))
    cols = ["timestamp", "open", "high", "low", "close", "volume", "ma10", "ema_20", "rsi", "macd", "macd_signal"]
    return {"ticker": ticker, "candles": _records(df, cols)}


PRED_COLS = ["Stock", "timestamp", "close", "prob_up", "prob_down", "direction", "signal", "signal_strength",
             "annualized_volatility", "risk_category", "rsi_14", "horizon_days", "model_name", "model_version"]


def _pred_rows():
    p = data_path()
    if not os.path.exists(_mp("production_model.json")):
        raise HTTPException(503, "No production model. Run: python ml_experiments.py; python dl_models.py; python production.py")
    preds = _preds(p, _stamp(p), _stamp(_mp("production_model.json")))
    rows = _records(preds, PRED_COLS)
    for r in rows:
        r["ticker"] = r.pop("Stock"); r["as_of"] = r.pop("timestamp")
    return rows


@app.get("/predictions")
def predictions():
    return {"predictions": _pred_rows(), "model_edge": pv2.model_edge_summary(MODELS_DIR),
            "signal_config": pv2.load_signal_config(_mp("signal_config.json")), "disclaimer": DISCLAIMER}


@app.get("/predictions/{ticker}")
def prediction(ticker: str):
    (raw, _), _p = _load()
    ticker = _check_ticker(ticker, raw)
    m = [r for r in _pred_rows() if r["ticker"] == ticker]
    if not m:
        raise HTTPException(404, "No prediction available")
    return {**m[0], "model_edge": pv2.model_edge_summary(MODELS_DIR), "disclaimer": DISCLAIMER}


REL_COLS = ["Stock", "timestamp", "close", "prob_outperform", "rank", "rank_pct", "relative_signal",
            "pred_vol_5d_daily", "pred_vol_5d_annualized", "vol_vs_current"]


def _rel_rows():
    p = data_path()
    if not os.path.exists(_mp(rm.BUNDLE)):
        raise HTTPException(503, "relative_model.joblib not found. Run: python relative_model.py")
    preds, info = _rel(p, _stamp(p), _stamp(_mp(rm.BUNDLE)))
    rows = _records(preds, REL_COLS)
    for r in rows:
        r["ticker"] = r.pop("Stock"); r["as_of"] = r.pop("timestamp")
    return rows, info


@app.get("/relative")
def relative():
    """Cross-sectional ranking: probability each stock beats the same-day median stock next day + 5-day vol forecast."""
    rows, info = _rel_rows()
    return {"predictions": rows, "info": info,
            "meaning": "prob_outperform ranks stocks against each other; it is not a forecast that a stock goes up. "
                       "Held-out AUC is about 0.53: a small edge that did not survive costs in long-only backtests.",
            "disclaimer": rm.DISCLAIMER}


@app.get("/relative/{ticker}")
def relative_one(ticker: str):
    (raw, _), _p = _load()
    ticker = _check_ticker(ticker, raw)
    rows, info = _rel_rows()
    m = [r for r in rows if r["ticker"] == ticker]
    if not m:
        raise HTTPException(404, f"{ticker} is not scored for {info['as_of']} (latest bar is older; refresh the data)")
    return {**m[0], "info": info, "disclaimer": rm.DISCLAIMER}


@app.get("/risk")
def risk_all():
    p = data_path(); _load()
    r = _risk(p, _stamp(p))
    cols = ["Stock", "as_of", "annualized_volatility", "max_drawdown", "sharpe", "sortino", "var_95_1d",
            "expected_shortfall_95_1d", "total_return", "risk_category"]
    rows = _records(r, cols)
    for x in rows:
        x["ticker"] = x.pop("Stock")
    return {"risk": rows, "cutoffs": r.attrs.get("cutoffs"),
            "method": "Trailing 252-day metrics; LOW/MEDIUM/HIGH = terciles of annualised volatility across the "
                      "universe (relative, not absolute). VaR/ES are 95% one-day historical."}


@app.get("/risk/{ticker}")
def risk_one(ticker: str):
    (raw, _), _p = _load()
    ticker = _check_ticker(ticker, raw)
    rep = risk_report(raw[raw["Stock"] == ticker].sort_values("timestamp")["close"])
    cat = [x for x in risk_all()["risk"] if x["ticker"] == ticker][0]["risk_category"]
    return {"ticker": ticker, "risk_category": cat, **{k: _clean(v) for k, v in rep.items()}}


@app.get("/models/comparison")
def models_comparison():
    ml = _json_file("experiment_results.json", "Run: python ml_experiments.py")
    rows = [{"family": "ML", "model": n, "val_roc_auc": m["val"]["roc_auc"], "test_roc_auc": m["test"]["roc_auc"],
             "test_roc_auc_ci95": m["test_roc_auc_ci95_date_bootstrap"], "test_accuracy": m["test"]["accuracy"],
             "test_balanced_accuracy": m["test"]["balanced_accuracy"], "test_precision": m["test"]["precision"],
             "test_recall": m["test"]["recall"], "test_f1": m["test"]["f1"], "test_log_loss": m["test"]["log_loss"]}
            for n, m in ml["models"].items()]
    dl_path = _mp("dl_results.json")
    if os.path.exists(dl_path):
        with open(dl_path) as fh:
            for n, m in json.load(fh)["models"].items():
                rows.append({"family": "Deep Learning", "model": n, "seq_len": m["seq_len"], "val_roc_auc": m["val"]["roc_auc"],
                             "test_roc_auc": m["test"]["roc_auc"], "test_roc_auc_ci95": m["test_roc_auc_ci95_date_bootstrap"],
                             "test_accuracy": m["test"]["accuracy"], "test_balanced_accuracy": m["test"]["balanced_accuracy"],
                             "test_precision": m["test"]["precision"], "test_recall": m["test"]["recall"],
                             "test_f1": m["test"]["f1"], "test_log_loss": m["test"]["log_loss"]})
    return {"models": rows, "baselines": ml["baselines"], "split": ml["split"], "selected_ml": ml["selected_on_validation"],
            "note": "Held-out test segment, scored once. Classification metrics are not trading returns. "
                    "If the AUC interval includes 0.5, the model shows no demonstrated skill."}


@app.get("/backtest")
def backtest_results():
    res = _json_file("backtest_results.json", "Run: python oos_predictions.py && python backtest.py")
    curves = {}
    cp = _mp("backtest_returns.csv")
    if os.path.exists(cp):
        c = pd.read_csv(cp, index_col=0, parse_dates=True)
        eq = (1 + c.fillna(0)).cumprod()
        dd = eq / eq.cummax() - 1
        curves = {"dates": [d.date().isoformat() for d in c.index],
                  "equity": {k: [round(v, 5) for v in eq[k]] for k in eq},
                  "drawdown": {k: [round(v, 5) for v in dd[k]] for k in dd}}
    return {"results": res, "curves": curves,
            "note": "Out-of-sample test period only; costs and slippage included; long-only. Past results do not predict the future."}


@app.get("/screener")
def screener(mode: str = "momentum", limit: int = 10):
    (raw, _), p = _load()
    limit = max(1, min(limit, 50))
    rows = []
    for t, g in raw.groupby("Stock"):
        c = g["close"].values
        if len(c) < 130:
            continue
        r = pd.Series(c).pct_change().dropna()
        rows.append({"ticker": t, "return_20d": c[-1] / c[-21] - 1, "return_60d": c[-1] / c[-61] - 1,
                     "return_120d": c[-1] / c[-121] - 1, "annualized_volatility": r.tail(60).std() * np.sqrt(252),
                     "above_sma50": bool(c[-1] > c[-50:].mean())})
    df = pd.DataFrame(rows)
    if mode == "momentum":
        df = df.sort_values("return_60d", ascending=False)
    elif mode == "top_performers":
        df = df.sort_values("return_120d", ascending=False)
    elif mode == "volatile":
        df = df.sort_values("annualized_volatility", ascending=False)
    elif mode in ("bullish", "bearish"):
        preds = pd.DataFrame(_pred_rows())[["ticker", "prob_up", "signal"]]
        df = df.merge(preds, on="ticker").sort_values("prob_up", ascending=(mode == "bearish"))
    else:
        raise HTTPException(400, "mode must be momentum, top_performers, volatile, bullish or bearish")
    cols = [c for c in df.columns]
    return {"mode": mode, "stocks": _records(df.head(limit), cols),
            "note": "Descriptive screens. 'bullish'/'bearish' use model probabilities that show no demonstrated edge."
                    if mode in ("bullish", "bearish") else "Descriptive screen on historical prices."}


@app.get("/model/metrics")        # kept for backward compatibility with the earlier frontend prompt
def model_metrics():
    return models_comparison()

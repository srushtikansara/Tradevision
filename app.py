"""TradeVision AI - Streamlit dashboard.   Run: streamlit run app.py

Reads the artefacts made by the pipeline (see README_RUN.md). Every number comes from real files; if an
artefact is missing the tab says which command creates it. No placeholder data is ever shown.
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="TradeVision AI", page_icon="📈", layout="wide")

import prediction_v2 as pv2
import relative_model as rm
from feature_engineering import build_features as chart_features
from risk import risk_report, universe_risk
from tradevision_dataloading import load_stock_data

MODELS = "models"
DISCLAIMER = pv2.DISCLAIMER

st.markdown("""<style>
.main-title{font-size:2.2rem;font-weight:700;background:linear-gradient(135deg,#1f77b4,#17becf);
-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.box{background:linear-gradient(135deg,#0d47a1,#1565c0);border-radius:14px;padding:1.2rem;color:white;}
</style>""", unsafe_allow_html=True)


def stamp(p):
    return os.path.getmtime(p) if os.path.exists(p) else 0


def find_data():
    for p in ["data/processed/stocks.csv", "combined_stocks_fixed.csv", "combined_stocks.csv"]:
        if os.path.exists(p):
            return p
    return None


@st.cache_data
def load_data(path, s):
    raw = load_stock_data(path)
    return raw, chart_features(raw)


@st.cache_data
def load_preds(path, s, ms):
    raw = load_stock_data(path)
    return pv2.predict_latest(raw)


@st.cache_data
def load_rel(path, s, ms):
    return rm.predict_latest_relative(load_stock_data(path), rm.load_bundle(MODELS))


@st.cache_data
def load_risk(path, s):
    return universe_risk(load_stock_data(path))


def jload(name):
    p = os.path.join(MODELS, name)
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return None


def need(cmd):
    st.info(f"Not available yet. Run:  `{cmd}`")


def candle(df, title):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.55, 0.2, 0.25],
                        subplot_titles=(title, "Volume", "RSI / MACD"), vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(x=df["timestamp"], open=df["open"], high=df["high"], low=df["low"],
                                 close=df["close"], name="Price"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ma10"], name="SMA10", line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema_20"], name="EMA20", line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Bar(x=df["timestamp"], y=df["volume"], name="Volume"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["rsi"], name="RSI"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", row=3, col=1); fig.add_hline(y=30, line_dash="dot", row=3, col=1)
    fig.update_layout(template="plotly_dark", height=720, xaxis_rangeslider_visible=False)
    return fig


def macd_fig(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["macd"], name="MACD"))
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["macd_signal"], name="Signal"))
    fig.update_layout(template="plotly_dark", height=280, title="MACD")
    return fig


def main():
    st.markdown('<p class="main-title">📈 TradeVision AI</p>', unsafe_allow_html=True)
    st.caption(DISCLAIMER)
    path = find_data()
    if not path:
        st.error("No dataset found. Run `python data_collection.py`."); return
    raw, feat = load_data(path, stamp(path))
    tickers = sorted(raw["Stock"].unique())
    edge = pv2.model_edge_summary(MODELS)
    if edge["status"] == "no_demonstrated_edge":
        st.warning("Honest status: on held-out data the model's AUC interval includes 0.5, i.e. no demonstrated "
                   "predictive edge. Treat probabilities and signals as research output, not advice.")

    tabs = st.tabs(["Market", "Analysis", "AI Prediction", "Relative Rank", "Models", "Risk", "Backtest", "Screener", "Sentiment"])

    with tabs[0]:
        last = raw.sort_values("timestamp").groupby("Stock").tail(2)
        rows = []
        for t, g in last.groupby("Stock"):
            rows.append({"Stock": t, "Close": g["close"].iloc[-1], "Day %": (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100,
                         "Volume": g["volume"].iloc[-1], "As of": g["timestamp"].iloc[-1].date()})
        st.dataframe(pd.DataFrame(rows).sort_values("Day %", ascending=False), use_container_width=True, hide_index=True)

    with tabs[1]:
        t = st.selectbox("Stock", tickers, key="an")
        n = st.select_slider("Days", [60, 120, 180, 365, 730], 180)
        d = feat[feat["Stock"] == t].tail(n)
        st.plotly_chart(candle(d, t), use_container_width=True, key="c1")
        st.plotly_chart(macd_fig(d), use_container_width=True, key="c2")

    with tabs[2]:
        if not os.path.exists(os.path.join(MODELS, "production_model.json")):
            need("python production.py")
        else:
            p = load_preds(path, stamp(path), stamp(os.path.join(MODELS, "production_model.json")))
            cfg = pv2.load_signal_config(os.path.join(MODELS, "signal_config.json"))
            st.caption(f"Horizon: next trading day · model: {p['model_name'].iloc[0]} · BUY if P(up) ≥ "
                       f"{cfg['buy_threshold']:.3f}, SELL if ≤ {cfg['sell_threshold']:.3f} (chosen on: {cfg['chosen_on']}).")
            pick = st.selectbox("Stock", p["Stock"].tolist(), key="pr")
            r = p[p["Stock"] == pick].iloc[0]
            st.markdown(f"""<div class="box"><h2>{pick}: {r['signal']}</h2>
            <p>P(up next day) <b>{r['prob_up']*100:.1f}%</b> · P(down) {r['prob_down']*100:.1f}% · direction {r['direction']}</p>
            <p>Signal strength {r['signal_strength']:.2f} (distance from a coin flip; not accuracy) ·
            Risk {r['risk_category']} · ann. vol {r['annualized_volatility']*100:.1f}% · as of {r['timestamp'].date()}</p></div>""",
                        unsafe_allow_html=True)
            st.dataframe(p[["Stock", "prob_up", "prob_down", "signal", "signal_strength", "risk_category"]],
                         use_container_width=True, hide_index=True)

    with tabs[3]:
        if not os.path.exists(os.path.join(MODELS, rm.BUNDLE)):
            need("python relative_model.py")
        else:
            rel, info = load_rel(path, stamp(path), stamp(os.path.join(MODELS, rm.BUNDLE)))
            h = info["heldout"]
            st.caption(f"Question answered: which stocks are more likely to beat the median stock tomorrow? "
                       f"Scored on {info['as_of']} ({info['n_scored']} of {info['n_universe']} stocks).")
            if h:
                st.info(f"Held-out test: AUC {h['test_roc_auc']:.3f} (95% CI {h['test_roc_auc_ci95'][0]:.3f}-"
                        f"{h['test_roc_auc_ci95'][1]:.3f}), accuracy {h['test_accuracy']*100:.1f}% vs "
                        f"{h['majority_accuracy_test']*100:.1f}% baseline. A small edge that did not survive trading "
                        f"costs in long-only backtests. This is a ranking, not a price forecast.")
            if info["stale"]:
                st.caption("Not scored (latest bar older than the scoring date, refresh data): " + ", ".join(info["stale"]))
            show = rel[["rank", "Stock", "prob_outperform", "relative_signal", "pred_vol_5d_annualized", "vol_vs_current"]].copy()
            show["pred_vol_5d_annualized"] = show["pred_vol_5d_annualized"] * 100
            st.dataframe(show, use_container_width=True, hide_index=True, column_config={
                "prob_outperform": st.column_config.ProgressColumn("P(beats median)", min_value=0.4, max_value=0.6, format="%.3f"),
                "pred_vol_5d_annualized": st.column_config.NumberColumn("Forecast vol, ann. (%)", format="%.1f"),
                "vol_vs_current": st.column_config.NumberColumn("Vol vs current 20d", format="%.2f"),
            })
            pick = st.selectbox("Stock", rel["Stock"].tolist(), key="rel_pick")
            r = rel[rel["Stock"] == pick].iloc[0]
            st.markdown(f"""<div class="box"><h2>{pick}: {r['relative_signal']} (rank {int(r['rank'])} of {len(rel)})</h2>
            <p>P(beats median stock) <b>{r['prob_outperform']*100:.1f}%</b> · forecast next-5-day volatility
            <b>{r['pred_vol_5d_annualized']*100:.1f}%</b> annualised ({r['vol_vs_current']:.2f}x current 20-day)</p></div>""",
                        unsafe_allow_html=True)
            st.plotly_chart(go.Figure(go.Bar(x=rel["Stock"], y=rel["prob_outperform"] - 0.5, name="P - 0.5")).update_layout(
                height=320, yaxis_title="P(beats median) - 0.5", margin=dict(l=10, r=10, t=10, b=10)),
                use_container_width=True, key="rel_bar")

    with tabs[4]:
        ml, dl = jload("experiment_results.json"), jload("dl_results.json")
        if not ml:
            need("python ml_experiments.py")
        else:
            rows = [{"Family": "ML", "Model": n, "Val AUC": m["val"]["roc_auc"], "Test AUC": m["test"]["roc_auc"],
                     "AUC 95% CI": f"[{m['test_roc_auc_ci95_date_bootstrap'][0]:.3f}, {m['test_roc_auc_ci95_date_bootstrap'][1]:.3f}]",
                     "Accuracy": m["test"]["accuracy"], "Balanced acc": m["test"]["balanced_accuracy"],
                     "Precision": m["test"]["precision"], "Recall": m["test"]["recall"], "F1": m["test"]["f1"]}
                    for n, m in ml["models"].items()]
            if dl:
                rows += [{"Family": "Deep Learning", "Model": n, "Val AUC": m["val"]["roc_auc"], "Test AUC": m["test"]["roc_auc"],
                          "AUC 95% CI": f"[{m['test_roc_auc_ci95_date_bootstrap'][0]:.3f}, {m['test_roc_auc_ci95_date_bootstrap'][1]:.3f}]",
                          "Accuracy": m["test"]["accuracy"], "Balanced acc": m["test"]["balanced_accuracy"],
                          "Precision": m["test"]["precision"], "Recall": m["test"]["recall"], "F1": m["test"]["f1"]}
                         for n, m in dl["models"].items()]
            df = pd.DataFrame(rows)
            st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns if df[c].dtype == float}), use_container_width=True, hide_index=True)
            st.caption(f"Majority-class accuracy baseline on test: {ml['baselines']['majority_up_accuracy_test']:.4f}. "
                       "AUC 0.5 = coin flip. F1 is inflated when a model says 'up' on most days.")
            fig = go.Figure(go.Bar(x=df["Model"], y=df["Test AUC"], marker_color=["#1f77b4" if f == "ML" else "#ff7f0e" for f in df["Family"]]))
            fig.add_hline(y=0.5, line_dash="dash"); fig.update_layout(template="plotly_dark", height=350, yaxis=dict(range=[0.48, 0.55]), title="Test ROC-AUC (blue=ML, orange=DL)")
            st.plotly_chart(fig, use_container_width=True, key="auc")
            if dl:
                name = st.selectbox("Training curve", list(dl["models"]), key="hist")
                h = pd.DataFrame(dl["models"][name]["history"])
                f2 = go.Figure([go.Scatter(x=h.epoch, y=h.train_loss, name="train loss"), go.Scatter(x=h.epoch, y=h.val_loss, name="val loss")])
                f2.update_layout(template="plotly_dark", height=300, title=f"{name}: early stopping on validation loss"); st.plotly_chart(f2, use_container_width=True, key="hist_chart")
            else:
                need("python dl_models.py")

    with tabs[5]:
        r = load_risk(path, stamp(path))
        st.caption("Trailing 252 trading days. Risk category = tercile of annualised volatility across the universe (relative). VaR/ES: 95%, 1 day, historical.")
        show = r.rename(columns={"annualized_volatility": "Ann. vol", "max_drawdown": "Max DD", "var_95_1d": "VaR 95%",
                                 "expected_shortfall_95_1d": "ES 95%", "total_return": "1y return", "risk_category": "Risk"})
        st.dataframe(show[["Stock", "Risk", "Ann. vol", "Max DD", "sharpe", "sortino", "VaR 95%", "ES 95%", "1y return"]],
                     use_container_width=True, hide_index=True)

    with tabs[6]:
        bt = jload("backtest_results.json")
        if not bt:
            need("python oos_predictions.py && python backtest.py")
        else:
            a = bt["assumptions"]
            st.caption(f"Test period {a['test_period'][0]} to {a['test_period'][1]} · {a['stocks']} stocks · "
                       f"costs {a['cost_bps_per_side']}+{a['slippage_bps_per_side']} bps/side · {a['execution']}")
            rows = {k: bt[k] for k in ("buy_and_hold", "ml_strategy", "technical_strategy") if "total_return" in bt.get(k, {})}
            st.dataframe(pd.DataFrame(rows).T[["total_return", "annualized_return", "sharpe", "sortino", "max_drawdown",
                                               "win_rate", "num_trades", "avg_exposure"]].style.format(precision=3), use_container_width=True)
            cp = os.path.join(MODELS, "backtest_returns.csv")
            if os.path.exists(cp):
                c = pd.read_csv(cp, index_col=0, parse_dates=True).fillna(0)
                eq = (1 + c).cumprod(); dd = eq / eq.cummax() - 1
                f1 = go.Figure([go.Scatter(x=eq.index, y=eq[k], name=k) for k in eq]); f1.update_layout(template="plotly_dark", height=350, title="Equity curve (start = 1.0)")
                f2 = go.Figure([go.Scatter(x=dd.index, y=dd[k], name=k) for k in dd]); f2.update_layout(template="plotly_dark", height=280, title="Drawdown")
                st.plotly_chart(f1, use_container_width=True, key="eq"); st.plotly_chart(f2, use_container_width=True, key="dd")
            st.warning("Past performance does not predict future results. Survivorship bias (today's large caps) and a single test regime apply.")

    with tabs[7]:
        mode = st.selectbox("Screen", ["Momentum (60d)", "Top performers (120d)", "High volatility", "Bullish model signal", "Bearish model signal"])
        rows = []
        for t, g in raw.groupby("Stock"):
            c = g["close"].values
            if len(c) > 130:
                rows.append({"Stock": t, "20d": c[-1] / c[-21] - 1, "60d": c[-1] / c[-61] - 1, "120d": c[-1] / c[-121] - 1,
                             "Ann. vol (60d)": pd.Series(c).pct_change().tail(60).std() * np.sqrt(252)})
        df = pd.DataFrame(rows)
        if mode.startswith("Momentum"): df = df.sort_values("60d", ascending=False)
        elif mode.startswith("Top"): df = df.sort_values("120d", ascending=False)
        elif mode.startswith("High"): df = df.sort_values("Ann. vol (60d)", ascending=False)
        else:
            if os.path.exists(os.path.join(MODELS, "production_model.json")):
                p = load_preds(path, stamp(path), stamp(os.path.join(MODELS, "production_model.json")))[["Stock", "prob_up", "signal"]]
                df = df.merge(p, on="Stock").sort_values("prob_up", ascending=mode.startswith("Bear"))
                st.caption("Model probabilities show no demonstrated edge on held-out data.")
            else:
                need("python ml_experiments.py")
        st.dataframe(df.head(15), use_container_width=True, hide_index=True)

    with tabs[8]:
        sent = jload("sentiment_summary.json")
        if sent is None:
            st.info("News sentiment is not enabled. It needs a news source and a FinBERT download "
                    "(run `python sentiment.py` on a machine with internet access).")
        else:
            st.dataframe(pd.DataFrame(sent["stocks"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

import os
import logging
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Streamlit config
st.set_page_config(
    page_title="TradeVision AI",
    page_icon="📈",
    layout="wide",
)

# ── Imports
from tradevision_dataloading import load_stock_data
from feature_engineering import engineer_features
from prediction import predict_all_stocks, predict_best_stock

logging.basicConfig(level=logging.WARNING)


# ───────────────────────── CSS ─────────────────────────
st.markdown("""
<style>
.main-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #1f77b4, #17becf);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.recommendation-box {
    background: linear-gradient(135deg, #0d47a1 0%, #1565c0 100%);
    border-radius: 16px;
    padding: 1.5rem;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ───────────────────────── CACHE ─────────────────────────
@st.cache_data
def load_data(path):
    return load_stock_data(path)

@st.cache_data
def get_features(df):
    return engineer_features(df)

@st.cache_data
def get_preds(df):
    return predict_all_stocks(df)


# ───────────────────────── CHARTS ─────────────────────────
def price_chart(df, ticker):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3])

    fig.add_trace(go.Candlestick(
        x=df["timestamp"],
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="Price"
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=df["timestamp"],
        y=df["volume"],
        name="Volume"
    ), row=2, col=1)

    fig.update_layout(template="plotly_dark", height=500)
    return fig


def rsi_macd_chart(df):
    fig = make_subplots(rows=2, cols=1)

    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["rsi"], name="RSI"
        ), row=1, col=1)

    if "MACD" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["MACD"], name="MACD"
        ), row=2, col=1)

    fig.update_layout(template="plotly_dark", height=400)
    return fig


# ───────────────────────── MAIN ─────────────────────────
def main():

    st.markdown('<p class="main-title">📈 TradeVision AI</p>', unsafe_allow_html=True)

    data_path = st.sidebar.text_input("Dataset", "combined_stocks.csv")

    if not os.path.exists(data_path):
        st.error("Dataset not found")
        return

    df_raw = load_data(data_path)
    df_feat = get_features(df_raw)

    model_exists = os.path.exists("models/best_model.joblib")

    tab1, tab2, tab3 = st.tabs(["Best Pick", "Stock", "Predictions"])

    # ───────── TAB 1 ─────────
    with tab1:
        if not model_exists:
            st.warning("Train model first")
            return

        best = predict_best_stock(df_raw)

        st.markdown(f"""
        <div class="recommendation-box">
            <h2>{best['ticker']}</h2>
            <h3>{best['signal']}</h3>
            <p>Confidence: {best['confidence_pct']}%</p>
            <p>RSI: {best.get('rsi', 0)}</p>
            <p>Risk: {best.get('risk_tier', 'MEDIUM')}</p>
        </div>
        """, unsafe_allow_html=True)

        stock_df = df_feat[df_feat["Stock"] == best["ticker"]].tail(100)

        st.plotly_chart(price_chart(stock_df, best["ticker"]))
        st.plotly_chart(rsi_macd_chart(stock_df))

    # ───────── TAB 2 ─────────
    with tab2:
        ticker = st.selectbox("Stock", df_raw["Stock"].unique())
        stock_df = df_feat[df_feat["Stock"] == ticker].tail(120)

        st.plotly_chart(price_chart(stock_df, ticker))
        st.plotly_chart(rsi_macd_chart(stock_df))

    # ───────── TAB 3 ─────────
    with tab3:
        if model_exists:
            preds = get_preds(df_raw)
            st.dataframe(preds[[
                "Stock", "prob_up", "signal", "confidence_pct", "risk"
            ]])
        else:
            st.info("Train model first")


if __name__ == "__main__":
    main()
# TradeVision AI

TradeVision AI is a machine learning–based stock market prediction system that analyzes historical OHLCV data and technical indicators to forecast short-term price movements. It uses engineered financial features and classification models to generate buy/sell/hold signals and provides an interactive Streamlit dashboard for visualization.

**Status in one paragraph (honest summary).** The engineering is complete and tested: data collection for 47 NSE stocks, a leak-free
feature/target/split pipeline, 7 classical models and 4 deep-learning models (LSTM, GRU, CNN-LSTM, Transformer) evaluated
on the same chronological splits, a risk module, a cost-aware backtester, a REST API and a dashboard. **The measured result is
that next-day direction is essentially unpredictable from price/volume indicators on this data**: every model's held-out ROC-AUC is
0.505-0.516 and the best model's 95% interval still includes 0.5; the model-driven strategies do not beat buy-and-hold after
costs. That is reported as-is. The project's value is the evaluation protocol and the working system, not a trading edge.

## 1. Problem statement and objectives
Predict whether a stock's next-trading-day adjusted close will be higher than today's, quantify the uncertainty, convert it to
transparent BUY/SELL/HOLD signals, measure risk, and test the strategy honestly (out-of-sample, with costs). Objectives: correctness
over claims, no data leakage, reproducible results, a deployable app.

## 2. System architecture
```mermaid
flowchart LR
  Y[Yahoo Finance via yfinance] --> C[data_collection.py<br/>validate, adjust, incremental]
  C --> D[(data/raw + data/processed/stocks.csv)]
  D --> P[preprocessing.py + features.py + targets.py<br/>47 features, chronological split, embargo]
  P --> ML[ml_experiments.py<br/>7 classical models]
  P --> DL[dl_models.py<br/>LSTM GRU CNN-LSTM Transformer]
  ML --> S[production.py<br/>pick on validation AUC]
  DL --> S
  S --> PR[prediction_v2.py<br/>probabilities, signals, risk]
  PR --> BT[backtest.py<br/>costs, slippage, baselines]
  PR --> API[api.py FastAPI]
  PR --> APP[app.py Streamlit]
  RK[risk.py] --> PR
  SN[sentiment.py FinBERT] -.optional.-> APP
  API --> LV[Lovable / React frontend]
```
Workflow: `collect → features/targets → split (train | embargo | val | embargo | test) → tune on walk-forward CV inside train →
choose on validation → score test once → backtest → serve`.

## 3. Dataset
47 NSE large caps across 16 sectors (`data_collection.UNIVERSE`), daily OHLCV from Yahoo Finance, about 10 years (2016-11 to 2026-11),
106k labelled rows after the 200-day indicator warm-up. Prices are fully adjusted (splits and dividends). See `DATA_SOURCES.md`
for sources, licensing limits (personal use; do not redistribute) and known limitations (survivorship bias).

## 4. Features (47, `features.py`) and target (`targets.py`)
Scale-free trend (price/SMA 10-200, price/EMA 10-100, MACD, ADX), momentum (RSI, stochastic, Williams %R, ROC), volatility
(Bollinger %B/width, ATR%, rolling std, annualised vol), volume (volume/MA, volume change, OBV slope, MFI), returns, lags, candle shape.
Correlated features (|r| > 0.95, fit on train only) are pruned to 37. Raw price levels are never inputs.
**Target:** `y_dir_1d` = 1 if the next trading day's adjusted close > today's. Also built: 3-class (volatility band), 5-day direction,
future return, risk-adjusted return. Features at day t use only data up to day t (tested by perturbing the future).

## 5. Models and evaluation methodology
Classical: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, SVM (RBF), KNN. Deep learning (PyTorch): LSTM, GRU,
CNN-LSTM, Transformer on sliding windows (length 20 or 40 chosen on validation) with dropout, weight decay, gradient clipping and
early stopping. Protocol: one global chronological split (train to 2024-02, validation to 2025-06, test 2025-07 to 2026-11) with a
5-day embargo at each boundary; hyper-parameters by RandomizedSearchCV/GridSearchCV on 4 expanding-window walk-forward folds inside
train (ROC-AUC); model choice on validation only; test scored once; date-block bootstrap confidence intervals. Details and tables:
`EXPERIMENT_RESULTS.md`.

## 6. Results (held-out test, 16,016 rows; majority-class accuracy 0.506; coin-flip log loss 0.693)
| Model | Test ROC-AUC | 95% CI | Accuracy |
|---|---|---|---|
| Random Forest | 0.509 | 0.493-0.526 | 0.499 |
| XGBoost | 0.508 | 0.492-0.525 | 0.503 |
| Logistic Regression | 0.508 | 0.491-0.524 | 0.504 |
| LSTM | 0.508 | 0.493-0.525 | 0.508 |
| **GRU (selected: best validation AUC of 11)** | **0.515** | 0.498-0.534 | 0.512 |
| CNN-LSTM | 0.509 | 0.495-0.525 | 0.505 |
| Transformer | 0.516 | 0.503-0.530 | 0.503 |
Others (Decision Tree, LightGBM, SVM, KNN) 0.505-0.506. The selected model's interval includes 0.5. The Transformer's interval just
excludes 0.5, but it was not chosen on validation, its accuracy is below the baseline, and with 11 models tested one such result is
expected by chance; it is not treated as an edge.

### 6b. Can accuracy be increased? (tested)
Changing the target, not the model, is what helps. Predicting whether a stock **beats the median stock tomorrow** gives test AUC 0.530 (95% CI 0.521-0.539),
accuracy 52.6% vs a 51.2% baseline, daily rank-IC 0.051 (t=5.0), beating a 20-shuffle permutation null in every shuffle and with positive IC in 7 of 7 yearly
walk-forward tests (2020-2026). It is a real but small effect: long-only strategies built on it still lose to costs (best: -0.6% net, +6.7% gross).
Volatility is also predictable (R^2 0.17 vs 0.09 for the naive baseline). Details: `EXPERIMENT_RESULTS.md` (`python experiments_v3.py`, `python robustness_v3.py`).

### 6c. Relative-ranking model and volatility forecast (in the app and API)
`python relative_model.py` refits the experiment-C model ("beats the median stock tomorrow", LightGBM, held-out AUC 0.530, CI 0.521-0.539, rank-IC 0.051) and the 5-day volatility model on all labelled history. It scores the latest date that at least 70% of the universe has traded (cross-sectional features need the same date for every stock); stocks with an older last bar are listed as not scored. Shown in the dashboard tab **Relative Rank** and the API endpoints `/relative` and `/relative/{ticker}`. It is a ranking, not a price forecast, and long-only backtests of this signal were net negative after costs.

## 7. Backtest (test period 2025-07-07 to 2026-11-20, 47 stocks, long-only, 15 bps/side costs+slippage)
| Strategy | Total return | Annualised | Sharpe | Max drawdown | Win rate | Trades | Avg exposure |
|---|---|---|---|---|---|---|---|
| Buy & hold (equal weight) | 7.3% | 5.4% | -0.04 | -12.1% | 68% | 47 | 100% |
| Model signal, validated threshold 0.50 | -4.1% | -3.1% | -1.08 | -10.2% | 54% | 1668 | 50% |
| Model signal, BUY at P(up) >= 0.55 | -0.2% | -0.1% | -6.27 | -1.1% | 51% | 94 | 1% |
| Technical rule (price > SMA50 and MACD hist > 0) | 1.4% | 1.0% | -1.26 | -3.6% | 29% | 625 | 32% |

The 0.50-threshold model strategy earned +6.6% before costs but paid 10.6% in costs. A null model (same signal shifted randomly in
time, same exposure and turnover) averages -5.7% (5th-95th percentile -9.2% to -2.8%), so the model's -4.1% is not distinguishable from
luck. F1 and AUC are classification metrics, not profitability.

## 8. Limitations
Single 16-month test regime; survivorship bias (today's large caps); free Yahoo data (errors possible, personal-use licence); cost
assumptions are generic (edit `backtest.py`); modest hyper-parameter search on a 2-core CPU; deep learning trained on train only
(early stopping needs validation) while classical models were refit on train+val; sentiment is context only (no historical news archive).

## 9. Future improvements
Cross-sectional targets (outperform the median stock), market-regime features, longer horizons, intraday data, licensed news archive
for historical sentiment, probability calibration, walk-forward retraining, position sizing and a risk-parity portfolio layer.

## 10. Install and run
```
python -m venv venv && venv\Scripts\activate          (Windows)   |   source venv/bin/activate (macOS/Linux)
pip install -r requirements.txt
python run_pipeline.py                                 # collect, ML, DL, selection, export, backtest (~1 h)
streamlit run app.py                                   # dashboard
uvicorn api:app --reload                               # REST API (docs at /docs), used by the Lovable frontend
python -m pytest -q tests                              # 77 tests
```
Stages can be skipped: `python run_pipeline.py --skip collect ml`. Optional sentiment: `pip install transformers` then `python sentiment.py`.

## 11. Repository map
`data_collection.py` data · `preprocessing.py` `features.py` `targets.py` pipeline · `ml_experiments.py` `dl_models.py` models ·
`production.py` selection · `prediction_v2.py` inference and signals · `risk.py` · `backtest.py` · `sentiment.py` · `api.py` · `app.py` ·
`AUDIT_REPORT.md` original problems · `EXPERIMENT_RESULTS.md` · `DATA_SOURCES.md` · `LOVABLE_PROMPT.md` · `tests/`.
Legacy Phase 1-2 files (`feature_engineering.py`, `model_training.py`, `prediction.py`, `main.py`) are kept for the original baseline.

*Research and education only. Not financial advice. No guarantee of profit.*

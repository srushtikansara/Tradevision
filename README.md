# TradeVision AI

TradeVision AI is a machine learning–based stock market prediction system that analyzes historical OHLCV data and technical indicators to forecast short-term price movements. It uses engineered financial features and classification models to generate buy/sell/hold signals and provides an interactive Streamlit dashboard for visualization.

**Status in one paragraph (honest summary).** The engineering is complete and tested: data collection for 47 NSE stocks, a leak-free
feature/target/split pipeline, 7 classical models and 4 deep-learning models (LSTM, GRU, CNN-LSTM, Transformer) evaluated
on the same chronological splits, a risk module, a cost-aware backtester, a REST API and a dashboard. **The measured result is
that next-day direction is essentially unpredictable from price/volume indicators on this data**: every model's held-out ROC-AUC is
0.502-0.513 and every model's 95% interval includes 0.5; the model-driven strategies do not beat buy-and-hold after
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
47 NSE large caps across 16 sectors (`data_collection.UNIVERSE`), daily OHLCV from Yahoo Finance, about 10 years (2016-11 to 2026-12),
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
early stopping. Protocol: one global chronological split (train to 2024-02, validation to 2025-07, test 2025-07 to 2026-12) with a
5-day embargo at each boundary; hyper-parameters by RandomizedSearchCV/GridSearchCV on 4 expanding-window walk-forward folds inside
train (ROC-AUC); model choice on validation only; test scored once; date-block bootstrap confidence intervals. Details and tables:
`EXPERIMENT_RESULTS.md`.

## 6. Results (held-out test, 16,121 rows; majority-class accuracy 0.505; coin-flip log loss 0.693)
| Model | Test ROC-AUC | 95% CI | Accuracy |
|---|---|---|---|
| Random Forest | 0.512 | 0.495-0.527 | 0.506 |
| XGBoost | 0.512 | 0.495-0.526 | 0.502 |
| LightGBM | 0.513 | 0.495-0.527 | 0.504 |
| Logistic Regression | 0.508 | 0.492-0.525 | 0.503 |
| LSTM | 0.510 | 0.494-0.528 | 0.501 |
| **GRU (selected: best validation AUC of 11)** | 0.507 | 0.492-0.523 | 0.503 |
| CNN-LSTM | 0.511 | 0.497-0.527 | 0.500 |
| Transformer | 0.505 | 0.493-0.519 | 0.504 |
Others (Decision Tree, SVM (RBF), KNN) 0.502-0.510. Every 95% interval includes 0.5, so no model shows a demonstrated edge on next-day direction. Accuracy across all 11 models is 49.5%-50.9% against a 50.5% majority baseline. Re-running on fresher data moved individual models by up to about 0.01 AUC, which is the noise level.

### 6b. Can accuracy be increased? (tested)
Changing the target, not the model, is what helps. Predicting whether a stock **beats the median stock tomorrow** gives test AUC 0.531 (95% CI 0.521-0.540),
accuracy 52.7% vs a 51.2% baseline, daily rank-IC 0.054 (t=5.4), beating a 20-shuffle permutation null in every shuffle and with positive IC in 7 of 7 yearly
walk-forward tests (2020-2026). It is a real but small effect: long-only strategies built on it still lose to costs (best: -1.4% net, 6.0% gross).
Volatility is also predictable (R^2 0.17 vs 0.09 for the naive baseline). Details: `EXPERIMENT_RESULTS.md` (`python experiments_v3.py`, `python robustness_v3.py`).
### 6c. Relative-ranking model and volatility forecast (in the app and API)
`python relative_model.py` refits the experiment-C model ("beats the median stock tomorrow", LightGBM, held-out AUC 0.531, CI 0.521-0.540, rank-IC 0.054) and the 5-day volatility model on all labelled history. It scores the latest date that at least 70% of the universe has traded (cross-sectional features need the same date for every stock); stocks with an older last bar are listed as not scored. Shown in the dashboard tab **Relative Rank** and the API endpoints `/relative` and `/relative/{ticker}`. It is a ranking, not a price forecast, and long-only backtests of this signal were net negative after costs.

## 7. Backtest (test period 2025-07-21 to 2026-12-09, 47 stocks, long-only, 15 bps/side costs+slippage)
| Strategy | Total return | Annualised | Sharpe | Max drawdown | Win rate | Trades | Avg exposure |
|---|---|---|---|---|---|---|---|
| Buy & hold (equal weight) | 8.8% | 6.4% | 0.04 | -12.1% | 64% | 47 | 100% |
| Model signal, validated threshold 0.50 | -0.9% | -0.6% | -0.64 | -12.7% | 61% | 1043 | 73% |
| Model signal, BUY at P(up) >= 0.55 | -2.8% | -2.1% | -3.34 | -4.5% | 50% | 445 | 6% |
| Technical rule (price > SMA50 and MACD hist > 0) | 1.6% | 1.2% | -1.12 | -3.6% | 30% | 616 | 33% |

The 0.50-threshold model strategy earned 5.9% before costs but paid 6.6% in costs. A null model (same signal shifted randomly in
time, same exposure and turnover) averages 1.5% (5th-95th percentile -1.4% to 4.3%), so the model's -0.9% is not distinguishable from
luck and is below buy & hold. F1 and AUC are classification metrics, not profitability.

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

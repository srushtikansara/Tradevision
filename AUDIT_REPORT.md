# TradeVision AI: Phase 1 Audit Report

Scope: read-only audit. No project code was modified. All numbers below were reproduced by running your code on `combined_stocks.csv` (pandas, scikit-learn, XGBoost; Random Forest seeded with `random_state=0` for the check, since the project doesn't set one).

## 1. Existing architecture

```
combined_stocks.csv ──> tradevision_dataloading.load_stock_data()
                              │
                              v
                  feature_engineering.engineer_features()   (features + target)
                              │
             ┌────────────────┴────────────────┐
             v                                 v
   model_training.train_models()      prediction.predict_all_stocks()
   (RF vs XGB, picks best by F1,      (loads models/best_model.joblib,
    dumps models/best_model.joblib)    latest row per stock -> prob_up -> signal/risk)
                                               │
                                               v
                                   app.py (Streamlit, 3 tabs)   main.py (CLI)
```

| File | Purpose |
|---|---|
| `tradevision_dataloading.py` | Load CSV, validate columns, coerce numerics, dedupe, sort |
| `feature_engineering.py` | 12 features and the target, built per stock with `groupby` |
| `model_training.py` | 80/20 split per stock, trains RF and XGB, saves best by F1 |
| `prediction.py` | Loads model, predicts latest row per stock, Buy/Sell/Hold, percentile risk |
| `app.py` | Streamlit: Best Pick, Stock, Predictions tabs |
| `main.py` | CLI wrapper for train and predict |

Repo state: git repo with 3 commits, GitHub remote, `README.md` modified and uncommitted. There is no `requirements.txt`, no tests and no `config`. The `models/` folder holds both `best_model.joblib` and a stale `best_model.pkl`. A `venv/` sits inside the project folder.

## 2. Identified bugs

| # | Severity | File | Bug | Root cause |
|---|---|---|---|---|
| B1 | High | `main.py:40` | `--predict-only` crashes with `KeyError: 'confidence'` | The column is `confidence_pct`, not `confidence` |
| B2 | High | `app.py:120-122` | If no model exists, `return` inside the first tab stops `main()`, so the Stock tab never renders either | `return` inside a `with tab:` block exits the whole function |
| B3 | High | `model_training.py:45-57` | If every model scores F1 = 0, `best_model` stays `None` and `joblib.dump` saves `None`, which crashes prediction later | `best_score = 0` with strict `>` means a model scoring exactly 0 never wins. This nearly happened: Random Forest scored exactly 0.0000 |
| B4 | High | `prediction.py:64` | The "latest" prediction is for a stale date: 2025-06-30, not 2025-07-04, so the last 3 trading days are never scored | `engineer_features` calls `dropna()`, which removes the final 3 rows per stock because the target is NaN there. Inference reuses the training function |
| B5 | Medium | `app.py:91` | The MACD panel never shows | The code looks for a `MACD` column that `feature_engineering.py` never creates. RSI also draws without its 30/70 reference lines |
| B6 | Medium | `app.py:46-56` | Dashboard cache can be stale or slow | `st.cache_data` hashes whole DataFrames. Nothing is cached on the model file's mtime, so retraining doesn't refresh predictions |
| B7 | Low | `app.py:138,146` | Same chart key and no `use_container_width` | Cosmetic. May raise duplicate-element warnings |
| B8 | Low | `prediction.py:117` | `print()` inside library code | Should use `logging` |
| B9 | Low | `prediction.py:86` and `app.py` | Streamlit and `prediction.py` don't set `risk_tier` consistently (`risk` vs `risk_tier`) | Two names for one field |

I have not yet run `app.py` in a browser. B2 and B5 are confirmed from the code. B1 is confirmed from the code. Dashboard runtime checks will happen at the start of Phase 2.

## 3. Data quality issues

- **Only 3 stocks, 855 rows each** (2022-01-23 to 2025-07-04, about 3.5 years). Far short of the 5-10 years requested.
- **Timestamps are shifted by one day.** 2,562 of 2,565 rows are stamped `18:30:00`, which is midnight IST expressed in UTC. Rows therefore land on the *previous* calendar day: Sunday appears 507 times and Friday only 15. Every date is off by one day. Date-based joins (news sentiment, benchmark, calendars) will be wrong until this is fixed.
- **The last row per stock is a different kind of record.** It is stamped `2025-07-04 03:45:00`, not `18:30`, with roughly one third of normal volume. It is probably an intraday snapshot, not a daily bar, and is inconsistent with the rest of the series. It is also the row the model never sees (B4).
- **Prices are not documented as adjusted.** The file has no `adj_close` column, and no provenance, source, or licence note. Splits and dividends cannot be verified. (Checked: no daily move above 9.4% and no invalid OHLC rows, so no obvious unadjusted split in these 3 names. That check doesn't generalise to new stocks.)
- Clean on the basics: no nulls, no duplicates, no OHLC violations, max gap 5 calendar days (weekends and holidays).
- `dropna(subset=["close","volume","timestamp"])` ignores `open`, `high`, `low`. There is no outlier detection, no calendar validation and no symbol validation.

## 4. ML pipeline issues

| # | Issue | Evidence |
|---|---|---|
| P1 | **Target is not "next-day direction".** It is `future_return(3 days) > +1.5%`, so "0" mixes flat and down moves. This is a skewed "big rise" detector, not an up/down classifier | Positive rate 26.6% overall, 27.3% in train, **23.6% in test** |
| P2 | **No validation set; model chosen on the test set.** `train_models` picks the winner by test F1 | `model_training.py:49-57`. This is the selection-on-test problem the brief prohibits |
| P3 | **Overlapping labels leak across the split.** Each label looks 3 days ahead, and there is no embargo or purge at the train/test boundary | Last 3 training labels per stock overlap the first test rows |
| P4 | **Features are non-stationary raw price levels.** `ma5`, `ma10`, `ema_10`, `ema_20`, `momentum`, `volume_ma5` are absolute values | Mean `ma5` 1855, std 913: the model can mostly learn "which stock is this and how high is its price" |
| P5 | **Heavy redundancy.** `ma5`, `ma10`, `ema_10`, `ema_20` correlate at 0.999-1.0 with each other | Computed on the training split. `returns_3` and `price_to_ma5` also at 0.95 |
| P6 | **Per-stock chronological split but pooled training with no stock identifier handling.** Fine for ordering, but the cross-sectional price scales differ widely (INFY about 1600, ASIANPAINT about 2400, AXISBANK about 1100) | See P4 |
| P7 | `fillna(0)` applied after `dropna()` on training, and again at inference, hiding any inference-time missing data | `model_training.py:22`, `prediction.py:71`. At inference, missing features are silently set to 0, or created as all-0 columns |
| P8 | No seeds (`random_state`), so results change between runs | My XGBoost rerun gave F1 0.288 vs your reported 0.2533 |
| P9 | One split, one metric (F1), no walk-forward validation, no cross-validation | |
| P10 | The dataset's last 3 rows can never be a training or inference row | See B4 |
| P11 | No class weighting, no probability calibration, no threshold tuning | |

The features themselves use only information up to and including the current row (rolling windows, `pct_change`, `shift` with positive lag), so there is **no look-ahead in the features**. The target is the only forward-looking column and is correctly excluded from `FEATURES`. The leakage problems are the overlapping labels (P3) and model selection on the test set (P2), not the features.

## 5. Model performance: why it is poor

Reproduced on the existing split (2,010 train rows, 504 test rows, test period 2024-10-27 to 2025-06-30 for every stock):

| Model | F1 | Accuracy | Precision | Recall | ROC-AUC | Share predicted positive |
|---|---|---|---|---|---|---|
| Random Forest (100, depth 10) | **0.0000** (matches your report) | 0.756 | 0.000 | 0.000 | 0.543 | 0.8% |
| XGBoost (150, depth 5, lr 0.1) | 0.288 (you reported 0.2533; unseeded) | 0.677 | 0.300 | 0.277 | 0.569 | 21.8% |
| Always predict "0" | n/a | **0.764** | n/a | n/a | n/a | 0% |

Interpretation, honestly:

1. **Neither model shows convincing skill.** ROC-AUC of 0.54 and 0.57 on a 504-row test set is close to chance. XGBoost's accuracy (0.677) is *below* the trivial "never predict a rise" baseline (0.764).
2. **Random Forest F1 = 0 is a threshold and imbalance effect.** It predicts a rise on only 0.8% of rows, so it almost never fires. Its AUC (0.543) is not zero skill, so the F1 of 0 mostly reflects an uncalibrated 0.5 cutoff on a 26% positive class, not a broken model.
3. **XGBoost is overfit.** Training accuracy is 92.4% against 67.7% on test, from depth 5 with 150 trees on 2,010 rows and non-stationary price-level features.
4. **The target is hard.** Predicting a >1.5% gain in 3 days is a rare-event problem. Noise dominates at daily horizons, so modest AUC is expected even for a correct pipeline. Gains will come from stationary features, more stocks and history, calibration, and honest evaluation, not mainly from fancier models.
5. **The test set is small and covers one regime** (8 months). Differences between models here are within noise.

## 6. Prediction and confidence issues

- `confidence_pct = prob_up * 100`. That is *not* confidence. A prob_up of 5% would be reported as "5% confidence" for a strong SELL. Probability of up, confidence in the call, and model accuracy are three different things.
- `prob_down = 1 - prob_up` ignores the "flat" outcome; because the target is `>1.5%`, "not up" includes flat days.
- Thresholds (0.70 / 0.60 / 0.40) are hard-coded and not validated. With a 26% base rate the model's probabilities cluster low: on the test set 67% of rows have prob_up < 0.40 and would be labelled SELL, while only 12% exceed 0.60. The signal mix is driven by the base rate, not by market view.
- "STRONG BUY" and "SELL" semantics don't match the target (SELL on "not a >1.5% rise" is not a short-sell signal).
- Risk tier compares current volatility to the stock's *entire* history, including future data, so it is look-ahead in the explanation layer, and tiers are percentile cutoffs (40/75) with no stated rationale.
- "Best stock" is just the highest `prob_up` among 3 names, which is an uncalibrated cross-sectional ranking.

## 7. Recommended improvements (mapped to your phases)

**Phase 2: restore working functionality (small, safe fixes)**
1. Fix B1-B5, B8, B9.
2. Split `engineer_features` into `build_features` (no target, keeps the latest rows) and `make_target` (labels only), so inference scores the real latest bar.
3. Fix the `best_model is None` path; seed all models; add `requirements.txt`; remove stale `best_model.pkl` (with your OK).
4. Run the Streamlit app end to end and record what works.

**Phase 3: data**
5. Build a `yfinance` collector with retries, incremental updates, de-duplication, symbol/date validation, and adjusted prices stored alongside raw OHLCV; document the source and licence limits.
6. Normalise timestamps to IST trading dates and drop or flag the 03:45 intraday row. Expand to 20-30 stocks and 5-10 years.

**Phase 4-5: features and models**
7. Replace price-level features with stationary ones (returns, ratios to moving averages, z-scores); drop redundant MAs.
8. Define the target explicitly (next-day direction as the primary one, 3-class and multi-day as experiments); add a purge/embargo equal to the horizon.
9. Train/validation/test chronological split, with walk-forward `TimeSeriesSplit` for tuning; select on validation, report once on test.
10. Report AUC, balanced accuracy and PR-AUC against the majority-class and naive baselines; calibrate probabilities; tune the signal thresholds on validation.

**Later phases** (deep learning, sentiment, risk, backtesting, dashboard, tests, deployment, docs) follow your order and only start once the core pipeline above is reliable.

## 8. What I will not claim

Current results are weak and I will keep them as the documented baseline. Nothing in this project shows trading profitability; F1 and accuracy on 504 rows are not returns. Any improvement I report later will be measured on the same held-out period with the same baselines.

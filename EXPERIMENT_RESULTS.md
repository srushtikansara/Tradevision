# Phase 5 results: classical ML on next-day direction

Produced by `python ml_experiments.py` (seeded, protocol in the script's docstring). Raw numbers:
`experiment_results.json`. Run on 2026-11-24 on the 47-stock Yahoo Finance dataset.

## Setup
| Item | Value |
|---|---|
| Stocks / rows | 47 NSE large caps, 106,315 labelled rows (2017-09 to 2026-11) |
| Target | `y_dir_1d`: next trading day's adjusted close > today's |
| Features | 47 scale-free indicators, 37 after train-only correlation pruning (|r| > 0.95) |
| Train / Val / Test | 73,990 / 15,792 / 16,016 rows |
| Dates | train to 2024-02-08, val 2024-02-16 to 2025-06-27, test 2025-07-07 to 2026-11-20 (5-day embargo at each boundary) |
| Tuning | RandomizedSearchCV / GridSearchCV, ROC-AUC, 4 expanding-window walk-forward folds inside train only |
| Model selection | validation ROC-AUC only |
| Test | models refit on train+val, scored once |

## Results
Majority-class baseline accuracy on test: **0.5064** (test "up" rate 49.4%). Coin-flip log loss: 0.6931.

| Model | CV AUC | Val AUC | **Test AUC** | Test AUC 95% CI (date bootstrap) | Test accuracy | Balanced acc. | Share predicted "up" |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.522 | 0.510 | 0.508 | 0.491-0.524 | 0.504 | 0.506 | 72% |
| Decision Tree | 0.516 | 0.513 | 0.506 | 0.494-0.517 | 0.504 | 0.504 | 52% |
| **Random Forest** (selected on val) | 0.522 | **0.523** | 0.509 | 0.493-0.526 | 0.499 | 0.501 | 68% |
| XGBoost | 0.522 | 0.520 | 0.508 | 0.492-0.525 | 0.503 | 0.505 | 65% |
| LightGBM | 0.520 | 0.517 | 0.505 | 0.490-0.520 | 0.504 | 0.506 | 62% |
| SVM (RBF, 12k-row subsample) | 0.535 | 0.515 | 0.506 | 0.489-0.523 | 0.493 | 0.499 | 98% |
| KNN | 0.510 | 0.516 | 0.505 | 0.493-0.518 | 0.502 | 0.503 | 59% |

## What this means
1. **No model shows predictive skill on next-day direction.** Every test AUC is 0.505-0.509 and every
   confidence interval includes 0.5. Accuracy is at or below the 50.6% majority baseline, and log loss
   (about 0.694) is no better than a coin flip (0.693).
2. **Do not read the F1 column as skill.** The SVM's high F1 (0.655) and Logistic Regression's (0.59) come from
   predicting "up" for 98% and 72% of rows. When about half the days are up, always saying "up" gives
   F1 about 0.66. Balanced accuracy and AUC are the honest metrics here.
3. **Validation and walk-forward AUC (0.51-0.53) shrink to about 0.505-0.509 on test.** That drop is what
   selection noise looks like: small differences between models are not real.
4. **The model choice barely matters.** Random Forest won on validation by 0.003 AUC, well inside the noise.
5. This matches the broad empirical picture: next-day returns of liquid large caps are very hard to
   predict from price and volume indicators. Improvement from the old baseline (F1 0.25, AUC 0.57 on
   504 rows) is not demonstrated: that earlier AUC came from a tiny test set and a different target.
6. A classification metric is not trading profit. Phase 9 (backtesting) will test the strategy with costs,
   and with these AUCs it should not be expected to beat buy-and-hold.

## Limitations
* Single test period (about 16 months, one market regime). Rows on the same day are correlated, hence the date-block bootstrap.
* Survivorship bias: only today's large caps. Free Yahoo data. The SVM saw only 12,000 training rows (O(n^2) cost).
* Hyper-parameter search was modest (12 random draws for tree ensembles) and used a CPU with 2 cores.

## Ideas that could matter more than a different algorithm (untested)
* Cross-sectional targets (outperform the median stock tomorrow) and market-relative features.
* Longer horizons (5-day target already built), regime/market-level features, sentiment (Phase 7).
* Honest negative results are valid portfolio content: the evaluation protocol is the contribution.

---

# Phase 6: deep learning (same data, target, features and splits)

`python dl_models.py`. Sliding windows of one stock's last 20 or 40 trading days, label = next-day direction after the window.
Scaler fit on train only; early stopping (patience 5) and the sequence length are chosen on validation; test scored once.
Trained on the train segment only (classical models were refit on train+val, a small advantage to them).

| Model | Seq len | Params | Best epoch / run | Val AUC | Test AUC | 95% CI | Test acc | Balanced acc | Log loss |
|---|---|---|---|---|---|---|---|---|---|
| LSTM | 20 | 59,713 | 3 / 8 | 0.519 | 0.508 | 0.493-0.525 | 0.508 | 0.509 | 0.6937 |
| **GRU** | 40 | 44,801 | 1 / 6 | **0.523** | 0.515 | 0.498-0.534 | 0.512 | 0.512 | 0.6929 |
| CNN-LSTM | 20 | 40,513 | 2 / 7 | 0.518 | 0.509 | 0.495-0.525 | 0.505 | 0.508 | 0.6938 |
| Transformer | 20 | 70,849 | 5 / 10 | 0.512 | 0.516 | 0.503-0.530 | 0.503 | 0.506 | 0.6931 |

Reading it honestly:
* **GRU was selected for production** (highest validation AUC of all 11 models, 0.5229, versus Random Forest 0.5226: a tie within noise).
* The best epoch is 1-5: the networks start to overfit almost immediately, which is what a very weak signal looks like.
* Test AUCs of 0.508-0.516 are slightly above the classical models (0.505-0.509) but the intervals overlap heavily. The Transformer's
  interval narrowly excludes 0.5, yet it was not chosen on validation, its accuracy (0.503) is below the 0.506 majority baseline and its
  log loss is a coin flip (0.6931); with 11 models tested, one such result is expected by chance (about 0.5 expected at the 5% level).
* Deep learning did not demonstrate a clear advantage over gradient boosting or logistic regression on this problem.

# Backtest (`python backtest.py`)
Out-of-sample test period 2025-07-21 to 2026-12-09 (data refreshed 2026-12-12; GRU not retrained), 47 stocks, long-only, 1/N capital slot per stock, market-on-close execution with
10 bps costs + 5 bps slippage per side. Buy threshold chosen on validation (net Sharpe) among thresholds >= 0.50 (best: 0.50, with a
negative validation Sharpe of -0.20, i.e. no threshold made money net of costs on validation either).

| Strategy | Total return | Annualised | Sharpe | Max DD | Win rate | Trades |
|---|---|---|---|---|---|---|
| Buy & hold | 8.8% | 6.4% | 0.04 | -12.1% | 64% | 47 |
| Model, threshold 0.50 | -3.2% | -2.3% | -0.99 | -10.2% | 54% | 1703 |
| Model, BUY at P(up) >= 0.55 | -0.3% | -0.2% | -6.31 | -1.1% | 51% | 100 |
| Technical rule | 1.6% | 1.2% | -1.12 | -3.6% | 30% | 616 |

The 0.50 strategy earned +7.9% gross but paid 10.8% in costs. Null model (real signal circularly shifted in time: same exposure and
turnover): mean -4.7%, 90% of runs between -7.6% and -1.9%. The model's -3.2% sits inside that range, so no timing skill is demonstrated.
Caveats: survivorship bias, one regime, generic cost assumptions, Sharpe ratios computed over a short 343-day window.

---

# Phase 7b: can we increase accuracy? (`experiments_v3.py`, `robustness_v3.py`)

Protocol fixed before running; 7 hypotheses tested, all reported; same chronological split, 5-day embargo, tuning on walk-forward folds
inside train, choice on validation, test scored once. Market/relative features (same-day equal-weight market return, breadth,
relative strength, cross-sectional ranks) use only information available at the close of day t.

| Experiment | Test ROC-AUC | 95% CI | Accuracy | Majority baseline | Daily rank-IC (t) |
|---|---|---|---|---|---|
| A. next-day direction, base features | 0.508 | 0.490-0.524 | 0.502 | 0.506 | 0.014 (1.3) |
| B. next-day direction + market features | 0.522 | 0.499-0.553 | 0.501 | 0.506 | 0.043 (3.7) |
| **C. beats the median stock tomorrow + market features** | **0.530** | **0.521-0.539** | **0.526** | 0.512 | **0.051 (5.0)** |
| C0. same target, base features only | 0.522 | 0.513-0.532 | 0.518 | 0.512 | 0.046 (4.4) |
| D. 5-day direction + market features | 0.490 | 0.464-0.517 | 0.489 | 0.503 | 0.009 (0.9) |
| E. beats the median stock over 5 days | 0.516 | 0.505-0.525 | 0.508 | 0.511 | 0.031 (3.4) |
| V. 5-day volatility forecast (R^2) | model 0.170 vs naive "current vol" 0.091 | | | | Spearman 0.41 vs 0.32 |

What this shows
* **Changing the question helps, changing the model does not.** Predicting relative performance (C) is the first setup with a
  signal that is clearly separated from chance. The relative target alone (C0, no market features) already reaches AUC 0.522; market
  features add about 0.008.
* **Permutation test** (20 refits with shuffled training labels): null AUC mean 0.5014, sd 0.0061, max 0.5162; the real 0.5297
  exceeds every shuffle (p < 0.05, the minimum possible with 20 shuffles), and the real rank-IC 0.051 compares with a null of 0.001 +- 0.012.
  (An earlier one-shot "shuffle check" was invalid: a single shuffled model is just a random function of the features. The
  permutation distribution is the right null.)
* **Year-by-year walk-forward (train on everything before year Y, test on Y), experiment C:** AUC 0.510, 0.513, 0.529, 0.513, 0.519, 0.538
  and 0.515 for 2020-2026; rank-IC positive in **7 of 7 years** (mean 0.036). This is a small but consistent cross-sectional effect, not a single lucky period.
* **Volatility is genuinely predictable**, roughly doubling R^2 over the naive baseline: useful for risk sizing and risk categories.
* **Accuracy in realistic terms:** 52.6% vs a 51.2% baseline (+1.4 points). That is the kind of gain that exists here; accuracy above
  55-60% on this problem would indicate leakage.

Is it tradable? Not at the assumed costs (long-only, daily rebalanced, 10 bps cost + 5 bps slippage per side, 2025-07 to 2026-11):

| Long-only variant (rank by P(beats median)) | Gross return | Costs | Net return | Same-signal null (net) |
|---|---|---|---|---|
| top 20%, daily | +7.6% | 14.7% | -7.1% | -11.6% |
| top 20%, 5-day average probability | +2.9% | 5.5% | -2.6% | -3.6% |
| top 33%, 5-day average probability | +6.7% | 7.1% | -0.6% | -3.8% |
Buy & hold over the same period: +7.3%. The signal beats its null by 1-11 points but costs consume the edge; shorting (not
available for retail delivery trades) and higher costs make a long-short version impractical. Lower turnover or lower costs might
change this; that is untested. Caveats: survivorship bias in the stock list, hyper-parameters chosen with data up to 2025, and
the 7 hypotheses tested (the rank-IC t-statistics of 4-5 and the 7-of-7 years consistency are strong enough to survive that correction, but
the AUC itself is modest).

## Integration (relative model)
`relative_model.py` refits experiment C (LightGBM, hyper-parameters chosen in `experiments_v3.py`) and the volatility model (V) on all labelled rows and serves them through `/relative` and the dashboard tab "Relative Rank". The held-out numbers shown there are the ones measured before the refit (test AUC 0.530, 95% CI 0.521-0.539; volatility R2 0.17 vs 0.09 naive). The refit model has no held-out score of its own. Unit tests check that scoring a past date with truncated history equals scoring it with later data present.

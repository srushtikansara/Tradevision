# Phase 5 results: classical ML on next-day direction

Produced by `python ml_experiments.py` (seeded, protocol in the script's docstring). Raw numbers:
`experiment_results.json`. Re-run on 2026-12-17 on the refreshed 47-stock Yahoo Finance dataset (data to 2026-12-10).

## Setup
| Item | Value |
|---|---|
| Stocks / rows | 47 NSE large caps, 106,361 labelled rows (2017-09 to 2026-12) |
| Target | `y_dir_1d`: next trading day's adjusted close > today's |
| Features | 47 scale-free indicators, 37 after train-only correlation pruning (|r| > 0.95) |
| Train / Val / Test | 74,401 / 15,839 / 16,121 rows |
| Dates | train to 2024-02-21, val 2024-02-29 to 2025-07-11, test 2025-07-21 to 2026-12-09 (5-day embargo at each boundary) |
| Tuning | RandomizedSearchCV / GridSearchCV, ROC-AUC, 4 expanding-window walk-forward folds inside train only |
| Model selection | validation ROC-AUC only |
| Test | models refit on train+val, scored once |

## Results
Majority-class baseline accuracy on test: **0.5054** (test "up" rate 49.5%). Coin-flip log loss: 0.6931.

| Model | CV AUC | Val AUC | **Test AUC** | Test AUC 95% CI (date bootstrap) | Test accuracy | Balanced acc. | Share predicted "up" |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.524 | 0.508 | 0.508 | 0.492-0.525 | 0.503 | 0.505 | 71% |
| Decision Tree | 0.517 | 0.512 | 0.510 | 0.497-0.523 | 0.509 | 0.508 | 40% |
| Random Forest (selected within ML on val) | 0.525 | 0.519 | 0.512 | 0.495-0.527 | 0.506 | 0.508 | 68% |
| XGBoost | 0.524 | 0.517 | 0.512 | 0.495-0.526 | 0.502 | 0.504 | 66% |
| LightGBM | 0.523 | 0.517 | 0.513 | 0.495-0.527 | 0.504 | 0.506 | 67% |
| SVM (RBF) | 0.523 | 0.496 | 0.502 | 0.490-0.515 | 0.495 | 0.500 | 97% |
| KNN | 0.511 | 0.518 | 0.505 | 0.493-0.516 | 0.501 | 0.502 | 58% |

## What this means
1. **No classical model shows predictive skill on next-day direction.** Every test AUC is 0.502-0.513 and every
   confidence interval includes 0.5. Test accuracy (49.5%-50.9%) is within about one point of the 50.5% majority baseline, and log loss
   (0.693-0.696) is no better than a coin flip (0.693).
2. **Do not read the F1 column as skill.** Models that predict "up" for most rows (see the last column) get a high F1 because, when about half the
   days are up, always saying "up" gives F1 about 0.66. Balanced accuracy and AUC are the honest metrics here.
3. **Walk-forward and validation AUC (0.50-0.53) shrink to about 0.502-0.513 on test.** That drop is what
   selection noise looks like: small differences between models are not real.
4. **The model choice barely matters.** Differences between models are inside the noise.
5. This matches the broad empirical picture: next-day returns of liquid large caps are very hard to
   predict from price and volume indicators. Improvement from the old baseline (F1 0.25, AUC 0.57 on
   504 rows) is not demonstrated: that earlier AUC came from a tiny test set and a different target.
6. A classification metric is not trading profit; see the backtest below.
7. **Run-to-run noise is visible.** An earlier run on data ending 2026-11-23 gave slightly different numbers (for example the GRU's test AUC was 0.515
   and the Transformer's interval narrowly excluded 0.5). After the data refresh the same code gave GRU 0.507 and every interval includes 0.5.
   Differences of this size are noise, which is why no single model is claimed to be better.

## Limitations
* Single test period (about 17 months, one market regime). Rows on the same day are correlated, hence the date-block bootstrap.
* Survivorship bias: only today's large caps. Free Yahoo data. The SVM saw only 12,000 training rows (O(n^2) cost).
* Hyper-parameter search was modest (12 random draws for tree ensembles) and used a CPU with 2 cores.

---

# Phase 6: deep learning (same data, target, features and splits)

`python dl_models.py`. Sliding windows of one stock's last 20 or 40 trading days, label = next-day direction after the window.
Scaler fit on train only; early stopping (patience 5) and the sequence length are chosen on validation; test scored once.
Trained on the train segment only (classical models were refit on train+val, a small advantage to them).

| Model | Seq len | Params | Best epoch / run | Val AUC | Test AUC | 95% CI | Test acc | Balanced acc | Log loss |
|---|---|---|---|---|---|---|---|---|---|
| LSTM | 20 | 59,713 | 1 / 6 | 0.523 | 0.510 | 0.494-0.528 | 0.501 | 0.504 | 0.6935 |
| **GRU** | 20 | 44,801 | 1 / 6 | 0.529 | 0.507 | 0.492-0.523 | 0.503 | 0.506 | 0.6945 |
| CNN-LSTM | 20 | 40,513 | 1 / 6 | 0.523 | 0.511 | 0.497-0.527 | 0.500 | 0.502 | 0.6933 |
| Transformer | 20 | 70,849 | 3 / 8 | 0.510 | 0.505 | 0.493-0.519 | 0.504 | 0.506 | 0.6932 |

Reading it honestly:
* **GRU was selected for production** (highest validation AUC of all 11 models, 0.5290). Its test AUC is 0.507 (95% CI 0.492-0.523), which includes 0.5.
* The best epoch is 1-3: the networks start to overfit almost immediately, which is what a very weak signal looks like.
* Test AUCs of 0.505-0.511 are in the same range as the classical models (0.502-0.513) and every interval includes 0.5.
* Test accuracy across all 11 models is 49.5%-50.9% against a 50.5% majority baseline; only Decision Tree 50.9%, Random Forest 50.6% sit above it, by 0.1 to 0.3 points, well inside noise.
* Deep learning did not demonstrate a clear advantage over gradient boosting or logistic regression on this problem.

---

# Backtest (`python backtest.py`)
Out-of-sample test period 2025-07-21 to 2026-12-09, 47 stocks, long-only, 1/N capital slot per stock, market-on-close execution with
10 bps costs + 5 bps slippage per side. Buy threshold chosen on validation (net Sharpe) among thresholds >= 0.50 (best: 0.50, validation Sharpe 0.30); the same threshold on the untouched test period had a negative net Sharpe (-0.64).

| Strategy | Total return | Annualised | Sharpe | Max DD | Win rate | Trades | Avg exposure |
|---|---|---|---|---|---|---|---|
| Buy & hold | 8.8% | 6.4% | 0.04 | -12.1% | 64% | 47 | 100% |
| Model, threshold 0.50 | -0.9% | -0.6% | -0.64 | -12.7% | 61% | 1043 | 73% |
| Model, BUY at P(up) >= 0.55 | -2.8% | -2.1% | -3.34 | -4.5% | 50% | 445 | 6% |
| Technical rule | 1.6% | 1.2% | -1.12 | -3.6% | 30% | 616 | 33% |

The 0.50 strategy earned 5.9% gross but paid 6.6% in costs. Null model (real signal circularly shifted in time: same exposure and
turnover): mean 1.5%, 90% of runs between -1.4% and 4.3%. The model's -0.9% sits inside that range, so no timing skill is demonstrated,
and it is below buy & hold (8.8%).
Caveats: survivorship bias, one regime, generic cost assumptions, Sharpe ratios computed over a short 343-day window.

---

# Phase 7b: can we increase accuracy? (`experiments_v3.py`, `robustness_v3.py`)

Protocol fixed before running; 7 hypotheses tested, all reported; same chronological split, 5-day embargo, tuning on walk-forward folds
inside train, choice on validation, test scored once. Market/relative features (same-day equal-weight market return, breadth,
relative strength, cross-sectional ranks) use only information available at the close of day t.

| Experiment | Test ROC-AUC | 95% CI | Accuracy | Majority baseline | Daily rank-IC (t) |
|---|---|---|---|---|---|
| A. next-day direction, base features | 0.515 | 0.498-0.530 | 0.503 | 0.505 | 0.022 (2.0) |
| B. next-day direction + market features | 0.526 | 0.503-0.553 | 0.512 | 0.505 | 0.049 (4.2) |
| **C. beats the median stock tomorrow + market features** | 0.531 | 0.521-0.540 | 0.527 | 0.512 | 0.054 (5.4) |
| C0. same target, base features only | 0.524 | 0.513-0.532 | 0.517 | 0.512 | 0.050 (4.4) |
| D. 5-day direction + market features | 0.497 | 0.474-0.519 | 0.495 | 0.501 | 0.022 (2.1) |
| E. beats the median stock over 5 days | 0.515 | 0.507-0.524 | 0.510 | 0.511 | 0.025 (3.0) |
| V. 5-day volatility forecast (R^2) | model 0.167 vs naive "current vol" 0.089 | | | | Spearman 0.41 vs 0.32 |

What this shows
* **Changing the question helps more than changing the model.** Predicting relative performance (C) is the setup with the clearest
  separation from chance (AUC 0.531, interval 0.521-0.540). The relative target alone (C0, no market features) already reaches AUC 0.524.
  Adding market features to plain next-day direction (B) lifts AUC to 0.526 (interval 0.503-0.553, just excluding 0.5) with accuracy 51.2% vs 50.5%: a small effect, not a trading edge.
* **Permutation test** (20 refits with shuffled training labels): null AUC mean 0.5027, sd 0.0056, max 0.5136; the real 0.5306
  exceeds every shuffle (p < 0.05, the minimum possible with 20 shuffles), and the real rank-IC 0.054 compares with a null of 0.006 +- 0.010.
* **Year-by-year walk-forward (train on everything before year Y, test on Y), experiment C:** AUC 0.513, 0.511, 0.514, 0.529, 0.516, 0.518, 0.538
  for 2020-2026; rank-IC positive in **7 of 7 years** (mean 0.037). A small but consistent cross-sectional effect, not a single lucky period.
* **Volatility is genuinely predictable**, roughly doubling R^2 over the naive baseline: useful for risk sizing and risk categories.
* **Accuracy in realistic terms:** 52.7% vs a 51.2% baseline (+1.5 points). That is the kind of gain that exists here; accuracy above
  55-60% on this problem would indicate leakage.

Is it tradable? Not at the assumed costs (long-only, daily rebalanced, 10 bps cost + 5 bps slippage per side, 2025-07 to 2026-12):

| Long-only variant (rank by P(beats median)) | Gross return | Costs | Net return | Same-signal null (net) |
|---|---|---|---|---|
| top 20%, daily | 8.5% | 14.7% | -6.3% | -11.1% |
| top 20%, 5-day average probability | 3.9% | 5.5% | -1.6% | -2.8% |
| top 33%, 5-day average probability | 6.0% | 7.2% | -1.4% | -3.0% |
Buy & hold over the same period: 8.8%. The signal beats its null by 1-5 points but costs consume the edge; shorting (not
available for retail delivery trades) and higher costs make a long-short version impractical. Lower turnover or lower costs might
change this; that is untested. Caveats: survivorship bias in the stock list, hyper-parameters chosen with data up to 2025, and
the 7 hypotheses tested (the rank-IC t-statistics of 4-5 and the 7-of-7 years consistency hold up under that correction, but
the AUC itself is modest).

## Integration (relative model)
`relative_model.py` refits experiment C (LightGBM, hyper-parameters chosen in `experiments_v3.py`) and the volatility model (V) on all labelled rows and serves them through `/relative` and the dashboard tab "Relative Rank". The held-out numbers shown there are the ones measured before the refit (test AUC 0.531, 95% CI 0.521-0.540; volatility R2 0.17 vs 0.09 naive). The refit model has no held-out score of its own. Unit tests check that scoring a past date with truncated history equals scoring it with later data present.

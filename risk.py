"""Quantitative risk analysis (Phase 8).

All metrics use DAILY simple returns of adjusted close, and only data up to the as-of date.

Definitions
* Annualised volatility  = std(daily returns) * sqrt(252)
* Max drawdown           = min over time of (equity / running max of equity - 1)
* Sharpe ratio           = mean(excess daily return) / std * sqrt(252); risk-free rate = RISK_FREE_ANNUAL
                           (default 6.5%, approximately the Indian 10-year yield; configurable)
* Sortino ratio          = mean(excess) / downside deviation * sqrt(252)
* VaR (historical, 95%)  = -(5th percentile of daily returns): loss exceeded on 5% of days
* Expected shortfall     = -(mean of returns at or below that 5th percentile)

Risk category (LOW / MEDIUM / HIGH)
  A stock's annualised volatility over the trailing window is compared with the SAME-DAY cross-section
  of all stocks in the universe: bottom third = LOW, middle third = MEDIUM, top third = HIGH
  (tercile cutoffs recomputed at each as-of date from the universe, so they adapt to the market regime
  and are not arbitrary fixed numbers). Cutoffs are documented and returned with every result.
  Limitation: categories are RELATIVE to the universe (47 large caps), not absolute risk levels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE_ANNUAL = 0.065
VAR_LEVEL = 0.95


def daily_returns(close: pd.Series) -> pd.Series:
    return close.pct_change().dropna()


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min()) if len(equity) else float("nan")


def sharpe(returns: pd.Series, rf_annual: float = RISK_FREE_ANNUAL) -> float:
    ex = returns - rf_annual / TRADING_DAYS
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd and sd > 0 else float("nan")


def sortino(returns: pd.Series, rf_annual: float = RISK_FREE_ANNUAL) -> float:
    ex = returns - rf_annual / TRADING_DAYS
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return float(ex.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else float("nan")


def var_es(returns: pd.Series, level: float = VAR_LEVEL):
    q = returns.quantile(1 - level)
    tail = returns[returns <= q]
    return float(-q), float(-tail.mean()) if len(tail) else float("nan")


def risk_report(close: pd.Series, window: int = 252) -> dict:
    """Risk metrics for one price series over its trailing `window` days."""
    r = daily_returns(close).tail(window)
    var, es = var_es(r)
    return {
        "window_days": int(len(r)),
        "daily_return_mean": float(r.mean()),
        "daily_volatility": float(r.std()),
        "annualized_volatility": float(r.std() * np.sqrt(TRADING_DAYS)),
        "max_drawdown": max_drawdown(r),
        "sharpe": sharpe(r), "sortino": sortino(r),
        "var_95_1d": var, "expected_shortfall_95_1d": es,
        "total_return": float((1 + r).prod() - 1),
    }


def universe_risk(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Per-stock risk metrics + LOW/MEDIUM/HIGH category from universe terciles of annualised vol."""
    rows = []
    for stock, g in df.sort_values("timestamp").groupby("Stock"):
        if len(g) > window // 2:
            rows.append({"Stock": stock, "as_of": g["timestamp"].iloc[-1], **risk_report(g["close"], window)})
    out = pd.DataFrame(rows)
    lo, hi = out["annualized_volatility"].quantile([1 / 3, 2 / 3])
    out["risk_category"] = np.where(out["annualized_volatility"] <= lo, "LOW",
                                    np.where(out["annualized_volatility"] <= hi, "MEDIUM", "HIGH"))
    out.attrs["cutoffs"] = {"low_max_annual_vol": float(lo), "medium_max_annual_vol": float(hi)}
    return out.sort_values("annualized_volatility").reset_index(drop=True)

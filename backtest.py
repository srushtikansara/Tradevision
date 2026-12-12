"""Backtesting engine (Phase 9). Out-of-sample only; costs and slippage included.

Timing (no look-ahead)
* A signal for day t uses a probability computed from features available at the CLOSE of day t.
* The position it creates earns the NEXT day's close-to-close return (fwd_ret_1 = close[t+1]/close[t]-1),
  i.e. execution is assumed at the close of day t (market-on-close) with slippage added as a cost.
* Thresholds are chosen on VALIDATION predictions only, then applied once to the test period.

Portfolio rules
* Capital is split into one equal slot per stock (1/N). A stock is either LONG (uses its slot) or FLAT
  (slot stays in cash, return 0). Long-only; a SELL/HOLD signal means "be flat". No leverage, no shorting.
* Costs per unit of traded weight: COST_BPS (brokerage + exchange/transaction charges + taxes, per side)
  plus SLIPPAGE_BPS (per side). Defaults are ASSUMPTIONS for Indian delivery trades, not broker quotes;
  edit them for your broker.
* Buy & hold: equal weight in all stocks, bought once at the start of the test period (one entry cost)
  and left to drift.

Known biases: survivorship (today's large caps only), single test regime, no market-impact model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from risk import max_drawdown, sharpe, sortino

TRADING_DAYS = 252
COST_BPS = 10.0
SLIPPAGE_BPS = 5.0


# ───────────────────────── signals ─────────────────────────
def ml_signal(proba: pd.DataFrame, buy_threshold: float) -> pd.DataFrame:
    """wide (date x stock) 0/1 matrix: long when P(up) >= buy_threshold."""
    return (proba >= buy_threshold).astype(float)


def top_quantile_signal(proba: pd.DataFrame, q: float) -> pd.DataFrame:
    """Long the top-q fraction of stocks by P(up) each day (cross-sectional ranking)."""
    rank = proba.rank(axis=1, pct=True, ascending=True)
    return (rank > 1 - q).astype(float)


def technical_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based benchmark: long when price is above its 50-day SMA AND MACD histogram is positive."""
    flag = ((df["sma_ratio_50"] > 0) & (df["macd_hist_norm"] > 0)).astype(float)
    return flag.groupby([df["timestamp"], df["Stock"]]).first().unstack("Stock")


# ───────────────────────── engine ─────────────────────────
def wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="timestamp", columns="Stock", values=col).sort_index()


def simulate(position: pd.DataFrame, fwd_ret: pd.DataFrame, cost_bps=COST_BPS, slippage_bps=SLIPPAGE_BPS):
    """Run a long/flat strategy. position/fwd_ret are date x stock; returns (daily DataFrame, trades list)."""
    position, fwd_ret = position.align(fwd_ret, join="inner")
    n = position.shape[1]
    w = position.fillna(0.0) / n                                # fixed 1/N slot per stock
    r = fwd_ret.fillna(0.0)
    gross = (w * r).sum(axis=1)
    prev = w.shift(1).fillna(0.0)                               # start from all cash
    turnover = (w - prev).abs().sum(axis=1)
    cost = turnover * (cost_bps + slippage_bps) / 1e4
    daily = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover,
                          "exposure": w.sum(axis=1)})
    return daily, _trades(position.fillna(0.0), r, cost_bps, slippage_bps)


def _trades(position: pd.DataFrame, ret: pd.DataFrame, cost_bps, slippage_bps) -> list:
    """Per-stock trade list: a trade = consecutive days long. Net return includes entry+exit costs."""
    side_cost = (cost_bps + slippage_bps) / 1e4
    trades = []
    for s in position.columns:
        p, r = position[s].values, ret[s].values
        i = 0
        while i < len(p):
            if p[i] > 0:
                j = i
                while j + 1 < len(p) and p[j + 1] > 0:
                    j += 1
                gross = np.prod(1 + r[i:j + 1]) - 1
                trades.append({"stock": s, "entry": position.index[i], "exit": position.index[j],
                               "days": j - i + 1, "net_return": (1 + gross) * (1 - side_cost) ** 2 - 1})
                i = j + 1
            else:
                i += 1
    return trades


def buy_and_hold(fwd_ret: pd.DataFrame, cost_bps=COST_BPS, slippage_bps=SLIPPAGE_BPS):
    r = fwd_ret.fillna(0.0)
    equity = (1 + r).cumprod().mean(axis=1) * (1 - (cost_bps + slippage_bps) / 1e4)   # one entry cost
    daily = equity.pct_change().fillna(equity.iloc[0] - 1)
    out = pd.DataFrame({"net": daily, "turnover": 0.0, "exposure": 1.0})
    out.iloc[0, out.columns.get_loc("turnover")] = 1.0
    trades = [{"stock": s, "entry": r.index[0], "exit": r.index[-1], "days": len(r),
               "net_return": float((1 + r[s]).prod() * (1 - (cost_bps + slippage_bps) / 1e4) - 1)} for s in r.columns]
    return out, trades


def summarize(daily: pd.DataFrame, trades: list, rf_annual: float = 0.065) -> dict:
    net = daily["net"]
    n = len(net)
    equity = (1 + net).prod()
    wins = [t["net_return"] > 0 for t in trades]
    return {
        "total_return": float(equity - 1),
        "annualized_return": float(equity ** (TRADING_DAYS / n) - 1) if n else float("nan"),
        "annualized_volatility": float(net.std() * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(net, rf_annual), "sortino": sortino(net, rf_annual),
        "max_drawdown": max_drawdown(net),
        "win_rate": float(np.mean(wins)) if wins else float("nan"),
        "num_trades": len(trades),
        "avg_exposure": float(daily["exposure"].mean()),
        "avg_daily_turnover": float(daily["turnover"].mean()),
        "days": int(n),
        "gross_total_return": float((1 + daily["gross"]).prod() - 1) if "gross" in daily else None,
        "total_cost_drag": float(daily["cost"].sum()) if "cost" in daily else None,
    }


def random_baseline(position: pd.DataFrame, fwd_ret: pd.DataFrame, n: int = 100, seed: int = 0) -> dict:
    """Null model: circularly shift each stock's REAL position series by a random number of days.
    Exposure, persistence and turnover are preserved (so costs are comparable), but any link between the
    signal and the following return is destroyed. A signal with timing skill should beat this null."""
    rng = np.random.default_rng(seed)
    pos, ret = position.align(fwd_ret, join="inner")
    tot, sh = [], []
    for _ in range(n):
        shifted = pd.DataFrame({c: np.roll(pos[c].values, int(rng.integers(20, len(pos) - 20))) for c in pos.columns},
                               index=pos.index)
        d, _ = simulate(shifted, ret)
        tot.append((1 + d["net"]).prod() - 1); sh.append(sharpe(d["net"]))
    return {"runs": n, "method": "circular time-shift of the real signal (same exposure and turnover)",
            "total_return_mean": float(np.mean(tot)), "total_return_p5_p95": [float(np.percentile(tot, 5)), float(np.percentile(tot, 95))],
            "sharpe_mean": float(np.mean(sh))}


def choose_threshold(val_proba: pd.DataFrame, val_ret: pd.DataFrame, grid=None) -> dict:
    """Pick the buy threshold with the best NET Sharpe on the VALIDATION segment (never the test set)."""
    # A BUY must mean P(up) > 0.5. Thresholds at or below 0.5 would just be 'always long' with extra trading costs.
    grid = grid if grid is not None else np.round(np.arange(0.50, 0.60, 0.005), 3)
    rows = []
    for thr in grid:
        sig = ml_signal(val_proba, thr)
        if sig.values.sum() < 20:                      # too few trades to evaluate
            continue
        daily, trades = simulate(sig, val_ret)
        rows.append({"threshold": float(thr), "val_sharpe": sharpe(daily["net"]), "val_trades": len(trades),
                     "val_total_return": float((1 + daily["net"]).prod() - 1)})
    table = pd.DataFrame(rows)
    if table.empty:
        return {"threshold": None, "table": table}
    best = table.loc[table["val_sharpe"].idxmax()]
    return {"threshold": float(best["threshold"]), "table": table}


def run_backtest(df: pd.DataFrame, preds: pd.DataFrame, proba_col="proba") -> dict:
    """df: feature+target panel (needs fwd_ret_1, sma_ratio_50, macd_hist_norm). preds: Stock, timestamp,
    segment ('val'/'test'), proba. Returns summaries for B&H, ML and technical strategies on TEST."""
    fwd = wide(df, "fwd_ret_1")
    out, curves = {}, {}
    seg = {s: preds[preds["segment"] == s].pivot(index="timestamp", columns="Stock", values=proba_col).sort_index()
           for s in ("val", "test")}
    chosen = choose_threshold(seg["val"], fwd.reindex(seg["val"].index))
    thr = chosen["threshold"]
    out["chosen_threshold_on_validation"] = thr
    out["threshold_table_validation"] = chosen["table"].to_dict("records")

    test_idx = seg["test"].index
    fwd_t = fwd.reindex(test_idx).dropna(how="all")
    bh_d, bh_t = buy_and_hold(fwd_t)
    out["buy_and_hold"] = summarize(bh_d, bh_t); curves["buy_and_hold"] = bh_d["net"]

    if thr is not None:
        d, t = simulate(ml_signal(seg["test"], thr), fwd_t)
        out["ml_strategy"] = summarize(d, t); curves["ml_strategy"] = d["net"]
        out["null_baseline_shifted_signal"] = random_baseline(ml_signal(seg["test"], thr), fwd_t)
    else:
        out["ml_strategy"] = {"note": "no threshold produced enough trades on validation; strategy stays flat"}

    BAND_BUY = 0.55          # thresholds the prediction engine / dashboard show (documented defaults)
    d, t = simulate(ml_signal(seg["test"], BAND_BUY), fwd_t)
    out["ml_strategy_signal_bands"] = summarize(d, t); curves["ml_strategy_signal_bands"] = d["net"]
    out["signal_band_buy_threshold"] = BAND_BUY

    tech = technical_signal(df).reindex(fwd_t.index)
    d, t = simulate(tech, fwd_t)
    out["technical_strategy"] = summarize(d, t); curves["technical_strategy"] = d["net"]
    out["assumptions"] = {"cost_bps_per_side": COST_BPS, "slippage_bps_per_side": SLIPPAGE_BPS,
                          "execution": "market-on-close at signal day; long-only; 1/N capital slot per stock",
                          "test_period": [str(fwd_t.index.min().date()), str(fwd_t.index.max().date())],
                          "stocks": int(fwd_t.shape[1])}
    return {"results": out, "curves": pd.DataFrame(curves)}


def main():
    import argparse, json, os
    from ml_experiments import load_dataset
    ap = argparse.ArgumentParser(description="Backtest on out-of-sample predictions (see oos_predictions.py)")
    ap.add_argument("--data", default="data/processed/stocks.csv")
    ap.add_argument("--preds", default="models/oos_predictions.csv")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    df = load_dataset(a.data)
    preds = pd.read_csv(a.preds, parse_dates=["timestamp"])
    res = run_backtest(df, preds)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "backtest_results.json"), "w") as fh:
        json.dump(res["results"], fh, indent=2, default=str)
    res["curves"].to_csv(os.path.join(a.out, "backtest_returns.csv"))
    thr = res["results"]["chosen_threshold_on_validation"]
    with open(os.path.join(a.out, "signal_config.json"), "w") as fh:
        json.dump({"buy_threshold": 0.55, "sell_threshold": 0.45,
                   "chosen_on": "documented default band (configurable)",
                   "validated_backtest_threshold": thr,
                   "validation_note": "Best threshold >= 0.50 by net Sharpe on the validation segment; see backtest_results.json. "
                                      "Check whether it achieved a positive net Sharpe before trusting any signal."}, fh, indent=2)
    for k in ("buy_and_hold", "ml_strategy", "ml_strategy_signal_bands", "technical_strategy"):
        s = res["results"][k]
        print(f"{k:<20}", {m: round(v, 4) if isinstance(v, float) else v for m, v in s.items()})


if __name__ == "__main__":
    main()

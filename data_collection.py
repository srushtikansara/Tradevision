"""Automated OHLCV collection for Indian equities (NSE via Yahoo Finance / yfinance).

Features
* Universe of ~24 NSE tickers in config (UNIVERSE); extendable to 50+ by adding symbols.
* Retries with backoff; per-symbol failures are logged and skipped, never fatal.
* Incremental updates: only downloads from (last stored date - OVERLAP_DAYS) onward.
* Corporate actions: downloads UNADJUSTED prices plus Adj Close, then stores
  raw_close and split/dividend-ADJUSTED open/high/low/close (adjustment factor = Adj Close / Close).
* Validation: ticker format, trading dates, duplicates, non-positive prices, OHLC consistency,
  extreme-move flags (flagged in the report, not silently removed).
* Output: data/raw/<TICKER>.csv (one file per stock) and data/processed/stocks.csv (combined,
  columns compatible with tradevision_dataloading.load_stock_data).

Usage:
    python data_collection.py                       # update all, ~10 years history
    python data_collection.py --symbols INFY TCS    # subset
    python data_collection.py --years 5 --rebuild   # re-download from scratch
    python data_collection.py --fix-legacy combined_stocks.csv   # repair the old CSV's dates

Data source & licensing: see DATA_SOURCES.md. No data is ever synthesised by this module.
"""
from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("tradevision.data")

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/stocks.csv")
OVERLAP_DAYS = 7          # re-download a small window so late corrections/adjustments are picked up
MAX_RETRIES = 3
EXTREME_MOVE = 0.20       # flag (not drop) daily moves beyond +/-20%
IST = "Asia/Kolkata"
COLUMNS = ["Stock", "timestamp", "open", "high", "low", "close", "volume", "raw_close", "adj_factor"]

# Sector map doubles as the default universe (Yahoo symbol = ticker + ".NS"). ~50 large caps
# (mostly Nifty 50). Add any NSE ticker here to extend it; the code has no hard limit.
UNIVERSE = {
    # Banking & financials
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "AXISBANK": "Banking", "SBIN": "Banking",
    "KOTAKBANK": "Banking", "INDUSINDBK": "Banking",
    "BAJFINANCE": "Financials", "BAJAJFINSV": "Financials", "SHRIRAMFIN": "Financials",
    "HDFCLIFE": "Financials", "SBILIFE": "Financials",
    # IT
    "INFY": "IT", "TCS": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
    # Automobile
    "MARUTI": "Automobile", "M&M": "Automobile", "BAJAJ-AUTO": "Automobile",
    "EICHERMOT": "Automobile", "HEROMOTOCO": "Automobile",
    # TATAMOTORS removed: demerged in 2025, symbol no longer exists on Yahoo (404).
    # FMCG & consumer
    "ITC": "FMCG", "HINDUNILVR": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "TATACONSUM": "FMCG", "TITAN": "Consumer",
    # Energy & utilities
    "RELIANCE": "Energy", "ONGC": "Energy", "BPCL": "Energy", "COALINDIA": "Energy",
    "NTPC": "Utilities", "POWERGRID": "Utilities",
    # Materials, metals, cement
    "ASIANPAINT": "Materials", "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "GRASIM": "Materials", "ULTRACEMCO": "Cement",
    # Pharma & healthcare
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "DRREDDY": "Pharma", "APOLLOHOSP": "Healthcare",
    # Infrastructure, telecom, conglomerates
    "LT": "Infrastructure", "ADANIPORTS": "Infrastructure", "ADANIENT": "Conglomerate",
    "BHARTIARTL": "Telecom",
}

_TICKER_RE = re.compile(r"^[A-Z0-9&\-]{1,20}$")


# ───────────────────────── validation / cleaning ─────────────────────────
def validate_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.endswith(".NS"):
        s = s[:-3]
    if not _TICKER_RE.match(s):
        raise ValueError(f"Invalid NSE ticker: {symbol!r}")
    return s


def clean_ohlcv(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Validate and clean one stock's frame (columns: timestamp, open, high, low, close, volume,
    raw_close, adj_factor). Returns cleaned frame; logs everything it drops or flags."""
    df = df.copy()
    n0 = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    for c in ["open", "high", "low", "close", "volume", "raw_close", "adj_factor"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close", "raw_close"])
    df = df[(df[["open", "high", "low", "close", "raw_close"]] > 0).all(axis=1)]
    df["volume"] = df["volume"].fillna(0)
    df = df[df["volume"] >= 0]

    # NOTE: weekend rows are NOT dropped. NSE holds special sessions (Diwali Muhurat trading,
    # occasional Saturday sessions, Budget day), and the provider only returns real trading days.
    df = df[df["timestamp"] <= pd.Timestamp.now().normalize()]

    bad_ohlc = (df["high"] < df[["open", "close"]].max(axis=1) - 1e-6) | \
               (df["low"] > df[["open", "close"]].min(axis=1) + 1e-6)
    if bad_ohlc.any():
        logger.warning("%s: dropping %d rows with inconsistent OHLC", symbol, int(bad_ohlc.sum()))
        df = df[~bad_ohlc]

    df = df.drop_duplicates(subset="timestamp", keep="last").sort_values("timestamp")

    moves = df["close"].pct_change().abs()
    if (moves > EXTREME_MOVE).any():
        days = df.loc[moves > EXTREME_MOVE, "timestamp"].dt.date.tolist()
        logger.warning("%s: extreme daily moves (>%.0f%%) on %s - verify adjustments",
                       symbol, EXTREME_MOVE * 100, days)

    df.insert(0, "Stock", symbol)
    df = df.reset_index(drop=True)
    if n0 - len(df):
        logger.info("%s: cleaning removed %d of %d rows", symbol, n0 - len(df), n0)
    return df[COLUMNS]


def to_adjusted(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a yfinance frame (unadjusted OHLC + 'Adj Close') into adjusted OHLC columns.

    adj_factor = Adj Close / Close covers BOTH splits and dividends, so open/high/low/close are
    scaled consistently and returns computed from `close` are total-return style.
    """
    factor = raw["Adj Close"] / raw["Close"]
    out = pd.DataFrame({
        "timestamp": raw.index,
        "open": (raw["Open"] * factor).values,
        "high": (raw["High"] * factor).values,
        "low": (raw["Low"] * factor).values,
        "close": raw["Adj Close"].values,
        "volume": raw["Volume"].values,
        "raw_close": raw["Close"].values,
        "adj_factor": factor.values,
    })
    return out


# ───────────────────────── download ─────────────────────────
def _normalise_yf(frame: pd.DataFrame) -> pd.DataFrame:
    """yfinance may return MultiIndex columns and tz-aware indexes depending on version."""
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    idx = pd.to_datetime(frame.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(IST).tz_localize(None)
    frame = frame.copy()
    frame.index = idx.normalize()
    return frame


def download_symbol(symbol: str, start: str, end: str | None = None, downloader=None,
                    sleep=None) -> pd.DataFrame:
    """Download one symbol with retries. `downloader` and `sleep` are injectable for tests."""
    if downloader is None:
        import yfinance as yf  # imported lazily so tests/offline use don't need network libs working

        def downloader(sym, start, end):
            return yf.download(sym, start=start, end=end, auto_adjust=False,
                               progress=False, actions=False, threads=False)

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            frame = downloader(f"{symbol}.NS", start, end)
            if frame is None or len(frame) == 0:
                raise ValueError("empty response (symbol delisted/renamed, or blocked/rate-limited)")
            frame = _normalise_yf(frame)
            missing = {"Open", "High", "Low", "Close", "Adj Close", "Volume"} - set(frame.columns)
            if missing:
                raise ValueError(f"missing columns from provider: {missing}")
            return to_adjusted(frame)
        except Exception as exc:  # noqa: BLE001 - provider errors are varied; we retry then give up
            last_err = exc
            logger.warning("%s: attempt %d/%d failed: %s", symbol, attempt, MAX_RETRIES, exc)
            (sleep or time.sleep)(min(2 ** attempt, 10))
    raise RuntimeError(f"{symbol}: download failed after {MAX_RETRIES} attempts: {last_err}")


# ───────────────────────── storage / incremental update ─────────────────────────
def _raw_path(symbol, raw_dir=RAW_DIR):
    return Path(raw_dir) / f"{symbol.replace('&', 'and')}.csv"


def load_stored(symbol: str, raw_dir=RAW_DIR) -> pd.DataFrame | None:
    p = _raw_path(symbol, raw_dir)
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=["timestamp"])


def update_symbol(symbol: str, years: int = 10, rebuild: bool = False, raw_dir=RAW_DIR,
                  downloader=None) -> dict:
    """Download (incrementally) and persist one symbol. Returns a status dict."""
    symbol = validate_symbol(symbol)
    stored = None if rebuild else load_stored(symbol, raw_dir)
    if stored is not None and len(stored):
        start = (stored["timestamp"].max() - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
        mode = "incremental"
    else:
        start = (pd.Timestamp.now() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
        mode = "full"

    fresh = clean_ohlcv(download_symbol(symbol, start, downloader=downloader), symbol)
    if stored is not None and len(stored):
        # A new adjustment factor (after a split/dividend) changes ALL history, so if the overlap
        # window disagrees with stored data, re-download everything for consistency.
        overlap = fresh.merge(stored, on="timestamp", suffixes=("_new", "_old"))
        if len(overlap) and not np.allclose(overlap["close_new"], overlap["close_old"], rtol=1e-4):
            logger.info("%s: adjusted prices changed (corporate action?) - full refresh", symbol)
            start = (pd.Timestamp.now() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
            fresh = clean_ohlcv(download_symbol(symbol, start, downloader=downloader), symbol)
            combined, mode = fresh, "full-refresh"
        else:
            combined = pd.concat([stored.assign(Stock=symbol), fresh]).drop_duplicates(
                subset="timestamp", keep="last").sort_values("timestamp")
    else:
        combined = fresh

    combined = combined[COLUMNS].reset_index(drop=True)
    _raw_path(symbol, raw_dir).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(_raw_path(symbol, raw_dir), index=False)
    return {"symbol": symbol, "mode": mode, "rows": len(combined),
            "first": combined["timestamp"].min().date(), "last": combined["timestamp"].max().date()}


def build_combined(raw_dir=RAW_DIR, out_path=PROCESSED_PATH) -> pd.DataFrame:
    frames = [pd.read_csv(p, parse_dates=["timestamp"]) for p in sorted(Path(raw_dir).glob("*.csv"))]
    if not frames:
        raise RuntimeError("No raw files to combine. Run the collector first.")
    df = pd.concat(frames).sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def update_universe(symbols=None, years: int = 10, rebuild: bool = False, raw_dir=RAW_DIR,
                    downloader=None) -> pd.DataFrame:
    symbols = symbols or list(UNIVERSE)
    results, failed = [], []
    for s in symbols:
        try:
            results.append(update_symbol(s, years, rebuild, raw_dir, downloader))
            logger.info("%s", results[-1])
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the batch
            logger.error("%s skipped: %s", s, exc)
            failed.append(s)
    if failed:
        logger.error("Failed symbols (%d): %s", len(failed), failed)
    return pd.DataFrame(results)


# ───────────────────────── legacy CSV repair ─────────────────────────
def fix_legacy_csv(path: str, out_path: str = "combined_stocks_fixed.csv") -> pd.DataFrame:
    """Repair the original combined_stocks.csv (Phase 1 audit findings).

    * Timestamps were UTC 18:30 = 00:00 IST of the NEXT day -> convert to IST trading dates.
    * Rows not at that daily stamp (the 2025-07-04 03:45 UTC rows, 09:15 IST) are partial intraday
      snapshots, not complete daily bars -> dropped.
    Prices are NOT adjusted here (the source file has no adjustment info); use the collector for that.
    """
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC").dt.tz_convert(IST)
    is_daily = (ts.dt.hour == 0) & (ts.dt.minute == 0)
    dropped = int((~is_daily).sum())
    df = df[is_daily.values].copy()
    df["timestamp"] = ts[is_daily].dt.tz_localize(None).dt.normalize().values
    df = df.sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    logger.info("legacy fix: converted to IST dates, dropped %d partial intraday rows", dropped)
    df.to_csv(out_path, index=False)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="*", help="NSE tickers (default: full universe)")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--rebuild", action="store_true", help="ignore stored data, re-download")
    p.add_argument("--fix-legacy", metavar="CSV", help="repair the old combined_stocks.csv and exit")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.fix_legacy:
        df = fix_legacy_csv(args.fix_legacy)
        print(f"Wrote combined_stocks_fixed.csv ({len(df)} rows)")
        return
    summary = update_universe(args.symbols, args.years, args.rebuild)
    if len(summary):
        print(summary.to_string(index=False))
        combined = build_combined()
        print(f"\nCombined: {len(combined):,} rows, {combined['Stock'].nunique()} stocks -> {PROCESSED_PATH}")
    else:
        print("No symbols downloaded. Check your internet connection / Yahoo Finance access.")


if __name__ == "__main__":
    main()

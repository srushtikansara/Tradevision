# Data sources and licensing

## Current sources
| Data | Source | How |
|---|---|---|
| Daily OHLCV, adjusted close for NSE equities | Yahoo Finance via the open-source `yfinance` library (symbol = NSE ticker + `.NS`) | `python data_collection.py` |
| Original 3-stock file (`combined_stocks.csv`) | Provenance not recorded in the project; treat as unverified | repaired with `--fix-legacy` |

## Licensing limits (read before publishing or deploying)
* `yfinance` is an unofficial, community library. It is not affiliated with Yahoo, and it relies on
  Yahoo's public endpoints. Yahoo's terms generally restrict the data to **personal / non-commercial use**
  and **redistribution of the data is not permitted**.
* Therefore: do **not** commit `data/` to a public GitHub repo, and do not serve the raw price
  history to the public from a hosted API without checking the current terms. Showing your own model's
  outputs and charts for a portfolio demo is a lower-risk use, but verify the terms yourself.
* Yahoo may rate-limit or change endpoints without notice. The collector retries and skips failing symbols.
* For anything commercial, use a licensed provider (e.g. NSE data products, or a paid vendor).

## Data handling rules implemented
* Yahoo's `Close` is already adjusted for SPLITS; `Adj Close` additionally adjusts for DIVIDENDS.
  `raw_close` therefore means "split-adjusted, dividend-unadjusted", and `adj_factor` = Adj Close / Close
  captures dividends only (verified on the 47-stock download: factor 0.44-1.0, no unadjusted split
  jumps). `open/high/low/close` are fully adjusted (total-return style). Models use those columns.
* Incremental updates re-download a 7-day overlap. If overlapping adjusted prices disagree with stored
  data (a new split/dividend re-adjusts history), the symbol is fully refreshed.
* Rows are dropped only for missing/non-positive prices, inconsistent OHLC, or duplicates. Extreme daily
  moves (> 20%) are flagged in the log, not removed.
* Weekend rows are kept: NSE holds special sessions (Diwali Muhurat, some Saturdays, Budget day).
* Dates are IST trading dates (tz-naive, midnight).

## Known limitations
* Survivorship bias: the ticker list is today's large caps, so delisted/failed companies are absent.
* TATAMOTORS was demerged in 2025; the old symbol may return no data or a partial history.
* Free data can contain errors; check the collector's warnings after each run.

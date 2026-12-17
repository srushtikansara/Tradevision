# Lovable frontend for TradeVision AI (Graphite & Emerald)

## How it fits together

```
Lovable (React) ──HTTPS/JSON──> FastAPI (api.py) ──> existing Python pipeline + models/
```

Lovable runs in the cloud, so it cannot reach `localhost`. Pick one:

1. **Quick demo (recommended to start):** in the project folder, with the venv active, run
   `uvicorn api:app --port 8000`, and in a second terminal expose it with a tunnel
   (`cloudflared tunnel --url http://localhost:8000` or `ngrok http 8000`). Use the public `https://...` URL as the API base URL.
   The tunnel URL changes each time you restart it; update it in the Lovable settings dialog.
2. **Permanent:** deploy the backend (Render / Railway / Fly.io) with start command
   `uvicorn api:app --host 0.0.0.0 --port $PORT`. The server needs the `models/` folder and a dataset
   (`data/processed/stocks.csv` is git-ignored because of the data licence; generate it with `python data_collection.py` on the server,
   or upload it privately). Set `ALLOWED_ORIGINS` to your Lovable URL.

Never put secrets in the Lovable project; this API needs none.

## Staged prompts (use fewer credits: send one at a time, check the result, then send the next)

Tips: each prompt is a separate message. Do not ask Lovable to "fix everything"; give one specific correction at a time. Do not paste the API URL
until Prompt 1 is done and the tunnel is running, so no credits are spent on error states.

### Prompt 1: app shell, theme and Dashboard
> Build **TradeVision AI**, a premium, institutional-style stock analytics dashboard in React + TypeScript + Tailwind + shadcn/ui, with Recharts for charts and TanStack Query for data. Style: minimal, sophisticated, data-focused, like a quantitative trading terminal. Read the API base URL from `VITE_API_BASE_URL`, also editable in a settings dialog and stored in localStorage; if it is empty show a "Backend not configured" state. Use loading skeletons and clear error states, including "Backend unreachable" and 503 responses, whose JSON `detail` tells the user which command to run. **Never invent or hard-code financial data or mock data: if an endpoint fails, show the error.** Create exactly 5 sidebar pages: Dashboard, Stock Analysis, Signals, Risk, Model Performance. Only build the Dashboard now; the other four are placeholder pages ("coming next") that I will request later.
>
> ## Design system: "Graphite & Emerald"
> Define every color as a CSS variable in one theme file and switch themes by toggling a `dark` / `light` class on the root. **Dark is the default.** Add a Dark/Light toggle in the header, persist the choice in localStorage across navigation and refresh, and apply it to charts, tables, sidebar, cards, forms, buttons and tooltips. Charts must read their colors from the same variables.
>
> | Token | Dark | Light |
> |---|---|---|
> | background | #101418 | #F5F7F6 |
> | card surface | #1D262B | #FFFFFF |
> | secondary surface | #263238 | #E9EFEC |
> | primary accent (emerald) | #10B981 | #059669 |
> | secondary accent (lime) | #A3E635 | #65A30D |
> | text | #F3F4F6 | #17221F |
> | muted text | #9CA3AF | #64748B |
> | border | #37474F | #DCE5DF |
>
> **Signal colors (same meaning in both themes):**
>
> | Meaning | Dark | Light |
> |---|---|---|
> | BUY / profit / positive change | #4ADE80 | #15803D |
> | SELL / loss / negative change | #FB7185 | #BE123C |
> | HOLD / neutral / warnings | #FBBF24 | #B45309 |
> | Information | #38BDF8 | #0284C7 |
>
> Use these for BUY/SELL/HOLD badges (and OUTPERFORM/NEUTRAL/UNDERPERFORM), positive and negative percentages, gains and losses, chart legends and status messages. Candles: green up, rose down. Risk badges: LOW = green, MEDIUM = amber, HIGH = rose.
> **Typography:** Inter for headings, labels and body; JetBrains Mono for prices, percentages and every financial figure (use tabular numbers, right-aligned in tables). Subtle 1px borders, restrained shadows, small corner radius (6-8px), no neon, no heavy gradients, no unnecessary animation.
> **Layout:** left sidebar with the TradeVision AI wordmark at the top, a clean icon per page, and an emerald active-page indicator; it collapses to a drawer on mobile. Content in consistent cards with even spacing. Fully responsive; accessible contrast in both themes and visible keyboard focus.
>
> **Persistent header:** page title, stock selector, theme toggle, settings (API URL), and a slim banner: "Research tool. Probabilities are model outputs, not guarantees or financial advice." If `GET /predictions` returns `model_edge.status == "no_demonstrated_edge"`, show a visible amber (HOLD color) notice with `model_edge.note` and the model's test AUC with its 95% interval.
>
> **Persistent header:** page title, stock selector, theme toggle, settings (API URL), and a slim banner: "Research tool. Probabilities are model outputs, not guarantees or financial advice." If `GET /predictions` returns `model_edge.status == "no_demonstrated_edge"`, show a visible amber notice with `model_edge.note` and the model's test AUC with its 95% interval.
>
> **Dashboard page:** top row of cards from real endpoints only: stocks tracked and data as-of date (`GET /stocks`), BUY/HOLD/SELL counts (`GET /predictions`), and the honest-status card from `model_edge`. Below: top 5 gainers and top 5 losers by `day_change_pct`, then a searchable, sortable market table: ticker, last close, day change % (signal colors), volume, as-of date. Clicking a row will later open Stock Analysis for that ticker.
>
> Format percentages with 1-2 decimals, prices with 2 decimals and thousands separators.

### Prompt 2: Stock Analysis
> Build the **Stock Analysis** page. Stock selector, then for the chosen ticker: candlestick from `GET /stocks/{ticker}/history?days=180` (timestamp, open, high, low, close) with `ma10` and `ema_20` overlays, volume bars, RSI with 30/70 lines, MACD with `macd_signal`, range switch 60/120/180/365 days, and an OHLCV readout for the hovered candle. Next to the chart, three cards: **AI signal** from `GET /predictions/{ticker}` (large BUY/SELL/HOLD badge, "P(up next trading day)", P(down), `signal_strength` described as distance from a coin flip, never as confidence or accuracy), **Relative rank** from `GET /relative/{ticker}` (rank, `prob_outperform`, OUTPERFORM/NEUTRAL/UNDERPERFORM badge, forecast volatility `pred_vol_5d_annualized` as a percent; if it returns 404 show "not scored for this date"), and **Risk** from `GET /risk/{ticker}` (risk badge, annualised volatility, max drawdown, Sharpe, Sortino, VaR 95%, expected shortfall). Keep model performance from `model_edge` visually separate from the per-stock probability. Make Dashboard table rows open this page for that ticker. No mock data.

### Prompt 3: Signals
> Build the **Signals** page with two tabs. *AI Prediction*: `GET /predictions` sortable table (ticker, as-of, P(up) bar, P(down), direction, signal badge, signal_strength, risk badge, model_name) plus `signal_config` thresholds and `disclaimer`. *Relative Rank*: `GET /relative` ranked table (rank, ticker, `prob_outperform` bar centered on 0.5, `relative_signal` badge, `pred_vol_5d_annualized` as a percent, `vol_vs_current`), a card with `info.heldout` (test AUC with 95% interval, accuracy vs `majority_accuracy_test`, rank-IC) and `info.heldout_vol` (R-squared model vs naive), `info.as_of`, `n_scored` of `n_universe`, the `info.stale` tickers listed as "not scored", and always the `meaning` and `disclaimer` text. No mock data.

### Prompt 4: Risk
> Build the **Risk** page: `GET /risk` table with ticker, risk badge (LOW green, MEDIUM amber, HIGH rose), annualised volatility, max drawdown, Sharpe, Sortino, VaR 95%, expected shortfall, 1y return, with `cutoffs` and `method` as help text, and a volatility-vs-drawdown scatter colored by risk category. No mock data.

### Prompt 5: Model Performance
> Build the **Model Performance** page with two tabs. *Models*: `GET /models/comparison` table and bar chart of `test_roc_auc` per model grouped by `family` ("ML" vs "Deep Learning"), error bars from `test_roc_auc_ci95`, a dashed line at 0.5, plus accuracy, balanced accuracy, precision, recall, F1 and log loss; show `baselines.majority_up_accuracy_test` and the `note`. *Backtest*: `GET /backtest` metrics table for buy_and_hold, ml_strategy, ml_strategy_signal_bands and technical_strategy (total_return, annualized_return, sharpe, max_drawdown, win_rate, num_trades, avg_exposure, gross_total_return, total_cost_drag), equity-curve and drawdown charts from `curves` (buy-and-hold as the benchmark), the `assumptions` block, the null-baseline range from `results.null_baseline_shifted_signal`, and the `note`. No mock data, no extra pages.

## API contract

| Endpoint | Returns |
|---|---|
| `GET /health` | `{status, dataset, production_model, dl_results, backtest, relative_model}` |
| `GET /stocks` | `{stocks:[{ticker,last_close,day_change_pct,volume,as_of,rows}]}` |
| `GET /stocks/{ticker}/history?days=N` | `{ticker, candles:[{timestamp,open,high,low,close,volume,ma10,ema_20,rsi,macd,macd_signal}]}` |
| `GET /predictions` | `{predictions:[{ticker,as_of,close,prob_up,prob_down,direction,signal,signal_strength,annualized_volatility,risk_category,rsi_14,horizon_days,model_name,model_version}], model_edge, signal_config, disclaimer}` |
| `GET /predictions/{ticker}` | one prediction + `model_edge` + `disclaimer` |
| `GET /relative` | `{predictions:[{ticker,as_of,close,prob_outperform,rank,rank_pct,relative_signal,pred_vol_5d_daily,pred_vol_5d_annualized,vol_vs_current}], info:{as_of,n_scored,n_universe,stale,trained_through,heldout,heldout_vol,quantile}, meaning, disclaimer}` |
| `GET /relative/{ticker}` | one relative row + `info` + `disclaimer` (404 if the stock is not scored for `info.as_of`) |
| `GET /risk`, `GET /risk/{ticker}` | per-stock risk metrics and category, `cutoffs`, `method` |
| `GET /models/comparison` | `{models:[{family,model,val_roc_auc,test_roc_auc,test_roc_auc_ci95,test_accuracy,...}], baselines, split, note}` |
| `GET /backtest` | `{results:{buy_and_hold,ml_strategy,...,assumptions}, curves:{dates,equity,drawdown}, note}` |
| `GET /screener?mode=&limit=` | `{mode, stocks:[...], note}` |

Interactive docs: `http://localhost:8000/docs`. Start the API from the project folder: `uvicorn api:app --reload`.

## Data note

The collector stores IST trading dates (the old `combined_stocks.csv` had dates one day early; `data/processed/stocks.csv` is correct).

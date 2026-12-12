# Lovable frontend for TradeVision AI

## How it fits together

```
Lovable (React) ──HTTPS/JSON──> FastAPI (api.py) ──> existing Python pipeline + models/
```

Lovable runs in the cloud, so it cannot reach `localhost`. Pick one:

1. **Quick demo:** run `uvicorn api:app --port 8000` and expose it with a tunnel (`ngrok http 8000` or
   `cloudflared tunnel --url http://localhost:8000`). Use the public URL as the API base URL.
2. **Permanent:** deploy the backend (Render / Railway / Fly.io) with start command
   `uvicorn api:app --host 0.0.0.0 --port $PORT`. Commit `models/best_model.joblib`,
   `models/metrics.json` and `combined_stocks.csv`, or retrain on build.
   Set `ALLOWED_ORIGINS` to your Lovable URL.

Never put secrets in the Lovable project; this API needs none.

## Prompt to paste into Lovable

> Build "TradeVision AI", a dark, professional financial analytics dashboard in React + TypeScript + Tailwind + shadcn/ui, with Recharts (or TradingView lightweight-charts). Read the API base URL from one `VITE_API_BASE_URL` setting that can be changed in a settings dialog. Use TanStack Query, loading skeletons and clear error states (including "Backend unreachable" and 503 messages, which carry a `detail` string telling the user which command to run). Never invent data: if an endpoint fails, show the error.
>
> **Persistent header:** logo, stock selector, and a banner: "Research tool. Probabilities are model outputs, not guarantees or financial advice." If `GET /predictions` returns `model_edge.status == "no_demonstrated_edge"`, show a visible amber notice with `model_edge.note` and the model's test AUC and its 95% interval.
>
> **Tabs**
> 1. **Market**: `GET /stocks` → cards or table: ticker, last close, day change % (green/red), volume, as-of date.
> 2. **Analysis**: `GET /stocks/{ticker}/history?days=180` → candlestick (timestamp, open, high, low, close) with `ma10` and `ema_20` overlays, volume bars, RSI with 30/70 lines, MACD with `macd_signal`. Range switch 60/120/180/365 days.
> 3. **AI Prediction**: `GET /predictions` → sortable table: ticker, as-of, P(up) bar, P(down), direction, signal badge (BUY/SELL/HOLD), signal_strength, risk badge (LOW/MEDIUM/HIGH), horizon_days, model_name. Detail panel from `GET /predictions/{ticker}`. Label it "P(up next trading day)"; `signal_strength` is distance from a coin flip, never call it confidence or accuracy. Show `signal_config` thresholds and the `disclaimer`.
> 4. **Models**: `GET /models/comparison` → table and bar chart of `test_roc_auc` per model, grouped by `family` ("ML" vs "Deep Learning"), error bars from `test_roc_auc_ci95`, a dashed line at 0.5, and accuracy, balanced accuracy, precision, recall, F1, log loss columns. Show `baselines.majority_up_accuracy_test` and the `note`.
> 5. **Risk**: `GET /risk` → table: ticker, risk category badge, annualised volatility, max drawdown, Sharpe, Sortino, VaR 95%, expected shortfall, 1y return; show `cutoffs` and `method` as help text.
> 6. **Backtest**: `GET /backtest` → metrics table for buy_and_hold, ml_strategy, ml_strategy_signal_bands and technical_strategy (total_return, annualized_return, sharpe, sortino, max_drawdown, win_rate, num_trades, avg_exposure, gross_total_return, total_cost_drag), equity-curve and drawdown line charts from `curves` (one line per strategy), the `assumptions` block, and the null-baseline range from `results.null_baseline_shifted_signal`. Show the `note`.
> 7. **Screener**: `GET /screener?mode=` with a mode dropdown (momentum, top_performers, volatile, bullish, bearish) → table.
> 8. **Sentiment**: "Coming soon" card (the backend has no sentiment endpoint yet).
>
> Responsive, accessible (contrast, keyboard focus), consistent formatting (percentages with 1-2 decimals).

## API contract

| Endpoint | Returns |
|---|---|
| `GET /health` | `{status, dataset, production_model, dl_results, backtest}` |
| `GET /stocks` | `{stocks:[{ticker,last_close,day_change_pct,volume,as_of,rows}]}` |
| `GET /stocks/{ticker}/history?days=N` | `{ticker, candles:[{timestamp,open,high,low,close,volume,ma10,ema_20,rsi,macd,macd_signal}]}` |
| `GET /predictions` | `{predictions:[{ticker,as_of,close,prob_up,prob_down,direction,signal,signal_strength,annualized_volatility,risk_category,rsi_14,horizon_days,model_name,model_version}], model_edge, signal_config, disclaimer}` |
| `GET /predictions/{ticker}` | one prediction + `model_edge` + `disclaimer` |
| `GET /risk`, `GET /risk/{ticker}` | per-stock risk metrics and category, `cutoffs`, `method` |
| `GET /models/comparison` | `{models:[{family,model,val_roc_auc,test_roc_auc,test_roc_auc_ci95,test_accuracy,...}], baselines, split, note}` |
| `GET /backtest` | `{results:{buy_and_hold,ml_strategy,...,assumptions}, curves:{dates,equity,drawdown}, note}` |
| `GET /screener?mode=&limit=` | `{mode, stocks:[...], note}` |

Interactive docs: `http://localhost:8000/docs`. Start the API from the project folder: `uvicorn api:app --reload`.

## Data note

The collector stores IST trading dates (the old `combined_stocks.csv` had dates one day early; `combined_stocks_fixed.csv` and `data/processed/stocks.csv` are correct).

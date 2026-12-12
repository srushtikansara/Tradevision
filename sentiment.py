"""News sentiment (Phase 7): headlines -> FinBERT -> per-stock daily sentiment summary.

STATUS: logic is unit-tested with fake news/scorer objects. The LIVE parts (Yahoo Finance news via yfinance and
the FinBERT download from Hugging Face) could not be run in the build environment (no internet access), so run
`python sentiment.py` yourself and check the output before relying on it.

Design / limits
* Source: `yfinance.Ticker("<SYM>.NS").news` (free, unofficial, recent headlines only; subject to Yahoo's terms).
  Swap `fetch_news` for a licensed provider (NewsAPI, GDELT, Alpha Vantage News) if you need more.
* Model: ProsusAI/finbert (positive / negative / neutral). Score = P(positive) - P(negative) in [-1, 1].
* No look-ahead: every headline is assigned to the trading DATE it was published; a prediction for day t may only
  use headlines published on or before the close of day t (`aggregate_daily(..., as_of=...)`).
* Free feeds only return recent headlines, so there is NO historical sentiment series and sentiment is NOT used as
  a model feature here (that would require years of archived, timestamped news). It is displayed as context only.
* Missing news is reported as n_headlines = 0 and a null score, never as 0 (neutral).
* Positive sentiment does not imply the price will rise.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

import pandas as pd

logger = logging.getLogger("tradevision.sentiment")
MODEL_NAME = "ProsusAI/finbert"


def fetch_news(ticker: str, fetcher=None) -> list[dict]:
    """Return [{'title', 'published' (UTC Timestamp)}]. Handles old and new yfinance item layouts."""
    if fetcher is None:
        import yfinance as yf
        fetcher = lambda t: yf.Ticker(f"{t}.NS").news
    items = []
    for it in fetcher(ticker) or []:
        content = it.get("content", it)
        title = content.get("title")
        ts = content.get("pubDate") or content.get("providerPublishTime")
        if not title or ts is None:
            continue
        published = pd.to_datetime(ts, unit="s", utc=True) if isinstance(ts, (int, float)) else pd.to_datetime(ts, utc=True)
        items.append({"title": title.strip(), "published": published})
    return items


def finbert_scorer():
    """Lazy-load FinBERT. Returns f(list[str]) -> list[dict(label, positive, negative, neutral)]."""
    from transformers import pipeline
    pipe = pipeline("text-classification", model=MODEL_NAME, top_k=None, truncation=True, max_length=128)

    def score(texts):
        out = []
        for res in pipe(list(texts)):
            probs = {r["label"].lower(): r["score"] for r in res}
            out.append({"label": max(probs, key=probs.get), "positive": probs.get("positive", 0.0),
                        "negative": probs.get("negative", 0.0), "neutral": probs.get("neutral", 0.0)})
        return out
    return score


def score_news(items: list[dict], scorer) -> pd.DataFrame:
    if not items:
        return pd.DataFrame(columns=["title", "published", "label", "positive", "negative", "neutral", "score"])
    df = pd.DataFrame(items)
    s = pd.DataFrame(scorer(df["title"].tolist()))
    df = pd.concat([df, s], axis=1)
    df["score"] = df["positive"] - df["negative"]
    return df


def aggregate_daily(scored: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Mean sentiment per publication date. With `as_of`, headlines published after it are excluded (no look-ahead)."""
    if scored.empty:
        return pd.DataFrame(columns=["date", "sentiment", "n_headlines"])
    df = scored.copy()
    if as_of is not None:
        df = df[df["published"] <= pd.Timestamp(as_of, tz="UTC") if pd.Timestamp(as_of).tzinfo is None else df["published"] <= as_of]
    df["date"] = df["published"].dt.tz_convert("Asia/Kolkata").dt.date
    return (df.groupby("date").agg(sentiment=("score", "mean"), n_headlines=("score", "size")).reset_index())


def summarize_stock(ticker: str, scored: pd.DataFrame) -> dict:
    if scored.empty:
        return {"ticker": ticker, "n_headlines": 0, "sentiment_score": None, "positive": None, "negative": None,
                "neutral": None, "latest_headlines": []}
    counts = scored["label"].value_counts()
    top = scored.sort_values("published", ascending=False).head(5)
    return {"ticker": ticker, "n_headlines": int(len(scored)), "sentiment_score": round(float(scored["score"].mean()), 4),
            "positive": int(counts.get("positive", 0)), "negative": int(counts.get("negative", 0)),
            "neutral": int(counts.get("neutral", 0)),
            "latest_headlines": [{"title": r.title, "label": r.label, "score": round(float(r.score), 3),
                                  "published": r.published.isoformat()} for r in top.itertuples()]}


def run(tickers: list[str], out_path: str = "models/sentiment_summary.json", fetcher=None, scorer=None) -> dict:
    scorer = scorer or finbert_scorer()
    stocks = []
    for t in tickers:
        try:
            stocks.append(summarize_stock(t, score_news(fetch_news(t, fetcher), scorer)))
        except Exception as exc:  # noqa: BLE001 - one failing ticker must not stop the run
            logger.error("%s: sentiment failed: %s", t, exc)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": MODEL_NAME, "stocks": stocks,
           "note": "Recent headlines only; context, not a trading signal. Positive sentiment does not guarantee price increases."}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    import argparse
    from data_collection import UNIVERSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(UNIVERSE)[:10])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    res = run(a.symbols)
    for s in res["stocks"]:
        print(s["ticker"], s["n_headlines"], s["sentiment_score"])

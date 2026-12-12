"""Sentiment logic with FAKE news and a FAKE scorer (the live FinBERT/Yahoo path is not tested here)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pandas as pd, pytest
import sentiment as sm

def fake_fetch(t):
    return [{"content": {"title": "Profit beats estimates", "pubDate": "2026-11-20T04:00:00Z"}},
            {"content": {"title": "Regulator probes firm", "pubDate": "2026-11-21T04:00:00Z"}},
            {"title": "Old format headline", "providerPublishTime": 1763600000},
            {"content": {"title": None, "pubDate": "2026-11-20T04:00:00Z"}}]      # dropped (no title)

def fake_scorer(texts):
    out = []
    for t in texts:
        if "beats" in t: out.append({"label": "positive", "positive": .9, "negative": .05, "neutral": .05})
        elif "probes" in t: out.append({"label": "negative", "positive": .05, "negative": .9, "neutral": .05})
        else: out.append({"label": "neutral", "positive": .1, "negative": .1, "neutral": .8})
    return out

def test_fetch_handles_both_layouts_and_drops_incomplete():
    items = sm.fetch_news("INFY", fake_fetch)
    assert len(items) == 3 and all(i["published"].tzinfo is not None for i in items)

def test_scores_in_range_and_summary():
    s = sm.score_news(sm.fetch_news("INFY", fake_fetch), fake_scorer)
    assert s["score"].between(-1, 1).all()
    summ = sm.summarize_stock("INFY", s)
    assert summ["n_headlines"] == 3 and summ["positive"] == 1 and summ["negative"] == 1

def test_no_lookahead_in_daily_aggregation():
    s = sm.score_news(sm.fetch_news("INFY", fake_fetch), fake_scorer)
    cut = pd.Timestamp("2026-11-20 23:59:59", tz="UTC")
    d = sm.aggregate_daily(s, as_of=cut)
    assert d["n_headlines"].sum() == 2                                     # 2025 headline + 11-20 headline
    assert "2026-11-21" not in set(d["date"].astype(str))                  # the later headline is excluded

def test_missing_news_is_null_not_zero():
    summ = sm.summarize_stock("TCS", sm.score_news([], fake_scorer))
    assert summ["n_headlines"] == 0 and summ["sentiment_score"] is None

def test_run_writes_file_and_survives_failures(tmp_path):
    def flaky(t):
        if t == "BAD": raise RuntimeError("blocked")
        return fake_fetch(t)
    out = sm.run(["INFY", "BAD"], str(tmp_path / "s.json"), fetcher=flaky, scorer=fake_scorer)
    assert [s["ticker"] for s in out["stocks"]] == ["INFY"] and json.load(open(tmp_path / "s.json"))["model"] == sm.MODEL_NAME

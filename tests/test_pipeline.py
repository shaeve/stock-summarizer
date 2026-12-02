"""End-to-end pipeline with the two models stubbed out (fast, no downloads)."""
import pipeline
from daily_summary import generate_daily_summary
from fetch_news import MOCK_ARTICLES


def test_pipeline_with_fake_models(monkeypatch):
    monkeypatch.setattr(pipeline, "summarize_articles",
                        lambda texts, progress=None: [(t.split(". ")[0] + ".", "bart") for t in texts])
    monkeypatch.setattr(pipeline, "analyze_all_sentiments",
                        lambda arts: [{"label": "POSITIVE", "score": 0.5, "confidence": 0.7,
                                       "probs": {}} for _ in arts])

    report = pipeline.run_pipeline(articles=[dict(a) for a in MOCK_ARTICLES])

    assert report["filter_stats"]["fetched"] == len(MOCK_ARTICLES)
    assert len(report["articles"]) >= 8  # sample articles are all market news
    a = report["articles"][0]
    assert a["title"] and a["summary"] and a["sentiment"]["label"] == "POSITIVE"
    assert report["insight"]["mood"] == "positive"
    md = generate_daily_summary(report)
    assert "DAILY STOCK MARKET REPORT" in md and a["title"] in md

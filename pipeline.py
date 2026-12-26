# pipeline.py
"""The one end-to-end pipeline, shared by the CLI (main.py), the scheduler and
the Streamlit app, so the three can never drift apart.

fetch -> filter -> BART summaries -> RoBERTa tone -> insight -> evaluation
"""
import time
from datetime import datetime

import config
from evaluation import evaluate_all
from fetch_news import clean_topic, get_news_articles
from insight import detect_sectors, generate_market_insight
from preprocess import filter_articles
from sentiment import analyze_all_sentiments
from summarizer import summarize_articles


def run_pipeline(num_articles: int = config.DEFAULT_NUM_ARTICLES, topic: str | None = None,
                 use_mock: bool = False, articles: list | None = None, progress=None,
                 max_stories: int = config.MAX_STORIES) -> dict:
    """Run everything and return a report dict (see save_output.py for the on-disk form).

    progress(stage: str, fraction: float) is called as work advances, if given.
    Pass `articles` to skip fetching (used by the cached Streamlit fetch and by tests).
    """
    def step(stage, frac):
        print(f"\n== {stage}")
        if progress:
            progress(stage, frac)

    topic = clean_topic(topic)  # once, so that the search, the title and the history agree
    timings = {}
    t0 = time.perf_counter()

    problems = []
    if articles is None:
        step("Fetching news" + (" (company searches can take a minute)" if topic else ""), 0.02)
        articles = get_news_articles(num_articles, topic=topic, use_mock=use_mock, problems=problems)
    timings["fetch_s"] = time.perf_counter() - t0

    step("Filtering articles", 0.15)
    clean, stats = filter_articles(articles)
    stats["over_limit"] = max(0, len(clean) - max_stories)
    clean = clean[:max_stories]
    stats["kept"] = len(clean)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "topic": topic,
        "data_source": " + ".join(dict.fromkeys(a.get("via", "NewsAPI") for a in articles)) or "none",
        # Reasons why "nothing found" may be wrong. A whole-market report falls back to samples instead.
        "search_busy": bool(topic) and "search busy" in problems,
        "pages_unreadable": "pages unreadable" in problems,
        "models": {"summarizer": config.SUMMARIZER_MODEL, "sentiment": config.SENTIMENT_MODEL},
        "filter_stats": stats,
        "articles": [],
        "insight": generate_market_insight([], []),
        "evaluation": None,
        "timings": timings,
    }
    if not clean:
        return report

    t = time.perf_counter()
    step(f"Summarising {len(clean)} articles with BART", 0.2)
    texts = [a["text"] for a in clean]
    summaries = summarize_articles(
        texts, progress=(lambda i, n: progress(f"Summarising {i}/{n}", 0.2 + 0.6 * i / n)) if progress else None
    )
    timings["summarize_s"] = time.perf_counter() - t

    t = time.perf_counter()
    step("Scoring the tone of each story", 0.82)
    sentiments = analyze_all_sentiments(clean)
    timings["sentiment_s"] = time.perf_counter() - t

    step("Evaluating summaries", 0.95)
    ev = evaluate_all(texts, [s for s, _ in summaries])

    for a, (summ, method), sent, m in zip(clean, summaries, sentiments, ev["per_article"]):
        a.update(summary=summ, summary_method=method, sentiment=sent,
                 sectors=detect_sectors(f"{a.get('title', '')} {a['text']}"), eval=m)

    report["articles"] = clean
    report["insight"] = generate_market_insight(clean, sentiments)
    report["evaluation"] = {"avg": ev["avg"], "flagged": ev["flagged"]}
    timings["total_s"] = time.perf_counter() - t0
    step("Done", 1.0)
    return report

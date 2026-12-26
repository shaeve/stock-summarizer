"""Runs the real Streamlit page without a browser, with the models stubbed out."""
import os
import sys
import threading
import time

import pytest
from streamlit.testing.v1 import AppTest

import fetch_news
import pipeline
import refresh
import save_output
import sentiment
import summarizer

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(sys, "stockn_version", refresh.version(), raising=False)  # keep the stubbed modules below
    monkeypatch.setattr(save_output.config, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer, "load_summarizer", lambda: None)
    monkeypatch.setattr(sentiment, "load_sentiment_model", lambda: None)
    monkeypatch.setattr(pipeline, "summarize_articles",
                        lambda texts, progress=None: [(t.split(". ")[0] + ".", "bart") for t in texts])
    monkeypatch.setattr(pipeline, "analyze_all_sentiments",
                        lambda arts: [{"label": "POSITIVE", "score": 0.5, "confidence": 0.7, "probs": {}} for _ in arts])
    monkeypatch.setattr(fetch_news.config, "get_api_key", lambda: None)
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda *a: [])
    return AppTest.from_file(APP, default_timeout=30).run()


def _press(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def _generate(app):
    return _press(app, "Get the briefing")


def _html(page):
    return " ".join(e.proto.body for e in page.get("html"))


def test_page_loads_without_a_key(app):
    assert not app.exception and "Get the briefing" in _html(app)


def test_how_to_use_guide_is_there_before_any_report(app):
    assert "Know its limits" in _html(app)


def test_sample_report(app):
    app.text_input[0].set_value("Nvidia")  # ignored: the samples are always the same ten stories
    page = _press(app, "Show a sample briefing")
    assert not page.exception and not page.error and "not live news" in page.warning[0].value
    assert '<p class="sn-mood">Positive</p>' in _html(page) and "$116" in _html(page)
    assert "Before you decide" in _html(page)


def test_story_filter_keeps_numbers_and_handles_none(app):
    page = _press(app, "Show a sample briefing")
    page = page.button_group[0].set_value([]).run()
    assert not page.exception and any("No stories match" in i.value for i in page.info)


def test_says_so_when_live_news_is_down(app):
    assert "could not be reached" in _generate(app).warning[0].value


def test_an_update_while_waiting_does_not_lose_the_request(app, monkeypatch):
    import streamlit as st

    runs, real, restarts, rerun = [], pipeline.run_pipeline, [], st.rerun
    monkeypatch.setattr(st, "rerun", lambda: (restarts.append(1), rerun()))
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: runs.append(sys.stockn_version) or real(*a, **k))
    file = os.path.join(refresh.ROOT, "config.py")
    before, pages = os.stat(file), []
    press = threading.Thread(target=lambda: pages.append(_press(app, "Show a sample briefing")))
    try:
        with refresh.one_at_a_time():  # another visitor's report is being built
            press.start()
            time.sleep(2)
            os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
            sys.stockn_version = refresh.version()  # as if the new code was loaded, but keep the stubs
        press.join(20)
    finally:
        os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    page = pages[0]
    assert not page.exception and not page.error and '<p class="sn-mood">Positive</p>' in _html(page)
    assert "again" not in page.session_state and len(runs) == 1
    assert restarts == [1]  # it did not carry on with the old code


def test_unknown_company_shows_no_samples(app):
    app.text_input[0].set_value("Reliance")
    page = _generate(app)
    assert "No recent stories" in page.error[0].value and "sn-mood\"" not in _html(page)


def test_busy_search_does_not_claim_there_is_no_news(app, monkeypatch):
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda n, t, problems: problems.append("search busy") or [])
    app.text_input[0].set_value("Tesla")
    page = _generate(app)
    assert "busy" in page.error[0].value and "No recent stories" not in page.error[0].value


def test_busy_search_is_mentioned_when_only_some_stories_were_found(app, monkeypatch):
    some = [dict(a, mock=False, via="RSS feeds") for a in fetch_news.MOCK_ARTICLES[:4]]
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda n, t, problems: problems.append("search busy") or some)
    app.text_input[0].set_value("Nvidia")
    page = _generate(app)
    assert "sn-mood" in _html(page) and "may be missing" in page.warning[0].value


def test_crash_shows_a_message_not_a_traceback(app, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(pipeline, "filter_articles", boom)
    page = _generate(app)
    assert not page.exception and "secret" not in page.error[0].value


def _live(monkeypatch, problem=None):
    def fetch(n, t, problems):
        if problem:
            problems.append(problem)
        return [dict(a, mock=False, via="RSS feeds") for a in fetch_news.MOCK_ARTICLES[:4]]
    monkeypatch.setattr(fetch_news, "fetch_free_news", fetch)


def test_a_failed_search_removes_the_last_company(app, monkeypatch):
    _live(monkeypatch)
    app.text_input[0].set_value("Nvidia")
    page = _generate(app)
    assert "Briefing: Nvidia" in _html(page) and "UTC" in _html(page)

    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda *a: 1 / 0)
    page.text_input[0].set_value("Tesla")
    page = _generate(page)
    assert "could not be built" in page.error[0].value and "sn-mood\"" not in _html(page)


def test_a_full_disk_does_not_hide_the_briefing(app, monkeypatch):
    def full(*a):
        raise OSError("No space left")
    monkeypatch.setattr(save_output, "save_report", full)
    page = _press(app, "Show a sample briefing")
    assert not page.error and "sn-mood" in _html(page)


def test_an_incomplete_briefing_is_not_reused(app, monkeypatch):
    _live(monkeypatch, "search busy")
    app.text_input[0].set_value("Nvidia")
    assert "may be missing" in _generate(app).warning[0].value
    _live(monkeypatch)
    assert not _generate(app).warning


def test_symbols_mean_the_whole_market(app, monkeypatch):
    _live(monkeypatch)
    app.text_input[0].set_value("???")
    assert "Briefing: whole market" in _html(_generate(app))


def test_unreadable_pages_have_their_own_message(app, monkeypatch):
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda n, t, problems: problems.append("pages unreadable") or [])
    app.text_input[0].set_value("Tesla")
    assert "There are recent stories" in _generate(app).error[0].value

"""Runs the real Streamlit page without a browser, with the models stubbed out."""
import os

import pytest
from streamlit.testing.v1 import AppTest

import fetch_news
import pipeline
import save_output
import sentiment
import summarizer

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(save_output.config, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer, "load_summarizer", lambda: None)
    monkeypatch.setattr(sentiment, "load_sentiment_model", lambda: None)
    monkeypatch.setattr(pipeline, "summarize_articles",
                        lambda texts, progress=None: [(t.split(". ")[0] + ".", "bart") for t in texts])
    monkeypatch.setattr(pipeline, "analyze_all_sentiments",
                        lambda arts: [{"label": "POSITIVE", "score": 0.5, "confidence": 0.7, "probs": {}} for _ in arts])
    monkeypatch.setattr(fetch_news.config, "get_api_key", lambda: None)
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda n, t=None: [])
    return AppTest.from_file(APP, default_timeout=30).run()


def _generate(app):
    return app.sidebar.button[0].click().run()


def test_page_loads_without_a_key(app):
    assert not app.exception and "Generate report" in app.info[0].value


def test_sample_report(app):
    app.sidebar.toggle[0].set_value(True)
    page = _generate(app)
    assert not page.exception and not page.error
    assert page.subheader[0].value == "Market mood: positive"
    assert any(r"\$116" in m.value for m in page.markdown)  # shown as money, not maths


def test_says_so_when_live_news_is_down(app):
    assert "could not be reached" in _generate(app).warning[0].value


def test_unknown_company_shows_no_samples(app):
    app.sidebar.text_input[0].set_value("Reliance")
    page = _generate(app)
    assert "No recent stories" in page.error[0].value and not page.metric


def test_crash_shows_a_message_not_a_traceback(app, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(pipeline, "filter_articles", boom)
    page = _generate(app)
    assert not page.exception and "secret" not in page.error[0].value

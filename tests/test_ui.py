"""The page's HTML pieces and charts, checked without a browser."""
import os
import re

import ui

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _article(score=0.5, label="POSITIVE", **extra):
    return {"title": "Shares rise", "url": "https://example.com/a", "source": "Example", "published_at": "2026-12-24",
            "sectors": ["Technology"], "summary": "Shares rose.", "summary_method": "bart",
            "sentiment": {"label": label, "score": score, "confidence": 0.7, "low": -0.1, "high": 0.9},
            "eval": {"unsupported_numbers": []}, **extra}


def test_web_text_cannot_inject_html():
    page = ui.story(1, _article(title="<script>alert(1)</script>", summary="<img src=x>", source="<b>x</b>",
                                url='https://example.com/"onclick="x'))
    assert "<script" not in page and "<img" not in page and "<b>x" not in page and '"onclick' not in page
    assert "<a " not in ui.story(1, _article(url="javascript:alert(1)"))


def test_decide_box_escapes_article_text():
    box = ui.decide({"good": [{"text": "<script>x</script>", "source": "<i>s", "story": 1}], "bad": [], "checks": ["a"]})
    assert "<script" not in box and "<i>s" not in box and "Nothing clear" in box


def test_story_shows_its_warnings():
    page = ui.story(1, _article(summary_method="lead", eval={"unsupported_numbers": ["12%"]}))
    assert "first sentences" in page and "12%" in page


def test_candles_are_ranked_and_keep_the_sentence_range():
    rows = ui.candle_rows([_article(0.1), _article(-0.8, "NEGATIVE")])
    assert list(rows["tone"]) == [-0.8, 0.1] and list(rows["story"]) == [1, 2]
    assert rows["lowest"][1] == -0.1 and rows["highest"][1] == 0.9
    ui.tone_candles(rows).to_dict()  # raises if the chart is invalid


def test_no_emojis_anywhere():
    emoji = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")
    names = [n for n in os.listdir(ROOT) if n.endswith((".py", ".md", ".toml"))]
    found = [n for n in names if emoji.search(open(os.path.join(ROOT, n), encoding="utf-8").read())]
    assert not found

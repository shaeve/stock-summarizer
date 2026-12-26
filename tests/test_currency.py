import pytest

import summarizer
import ui
from evaluation import wrong_currencies
from tests.test_ui import _article

AMD = "Shares were mixed. Advanced Micro Devices (AMD) also ended lower, declining 1.34% to $481.10. Trading was thin."


def test_a_swapped_sign_is_caught():
    assert wrong_currencies(AMD, "AMD declined 1.34% to £481.10.") == ["£481.10"]
    assert wrong_currencies("Revenue was Rs 1,200 crore.", "Revenue was $1,200 crore.") == ["$1,200 crore"]
    assert wrong_currencies("It paid HK$50 a share.", "It paid $50 a share.") == ["$50"]


@pytest.mark.parametrize("source, summary", [
    (AMD, "AMD fell to $481.10."),
    ("The deal is worth 2.5 billion dollars.", "The $2.5 billion deal"),
    ("Profit rose to ₹1,200 crore.", "Profit rose to Rs. 1,200 crore."),
    ("It paid US$50.00.", "It paid $50."),
    ("The fine is £100m ($127m).", "The fine is $127 million, or £100 million."),
    ("Shares closed at 481.10.", "Shares closed at $481.10."),  # the article gives no currency, so nothing to compare
    ("Shares rose 5% to $20.", "Shares rose 5%."),
    ("Profit was $5.", "Profit was £7."),  # a figure that isn't there at all is the other check's job
])
def test_correct_amounts_are_left_alone(source, summary):
    assert wrong_currencies(source, summary) == []


def test_the_reader_gets_the_article_instead(monkeypatch):
    bart = type("Bart", (), {"generate": lambda self, text: "AMD declined 1.34% to £481.10."})()
    monkeypatch.setattr(summarizer, "load_summarizer", lambda: bart)
    text, method = summarizer.summarize_article(AMD)
    assert "$481.10" in text and "£" not in text
    assert "wrong currency" in ui.story(1, _article(summary_method=method))

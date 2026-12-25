import pytest

from benchmark_tone import accuracy_range, report

TRUTH = ["positive", "positive", "negative", "neutral", "neutral", "neutral"]
GUESS = ["positive", "negative", "negative", "neutral", "neutral", "positive"]


def test_report_by_hand():
    r = report(TRUTH, GUESS)
    assert r["accuracy"] == pytest.approx(4 / 6) and r["always_most_common"] == pytest.approx(3 / 6)
    assert r["opposite"] == pytest.approx(1 / 6)  # one good story called bad
    assert r["per_label"]["positive"]["precision"] == pytest.approx(1 / 2)
    assert r["per_label"]["neutral"]["recall"] == pytest.approx(2 / 3)
    assert r["macro_f1"] == pytest.approx((0.5 + 2 / 3 + 0.8) / 3)


def test_label_that_is_never_predicted_scores_zero():
    assert report(["positive", "neutral"], ["neutral", "neutral"])["per_label"]["positive"]["f1"] == 0


def test_accuracy_range_contains_the_accuracy():
    low, high = accuracy_range(TRUTH * 20, GUESS * 20)
    assert low < 4 / 6 < high

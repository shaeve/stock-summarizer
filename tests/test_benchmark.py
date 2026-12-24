"""The benchmark's statistics (no models or downloads needed)."""
from benchmark import bootstrap_range, compare, score_all


def test_range_brackets_the_mean_and_is_repeatable():
    d = [0.1, 0.05, -0.02, 0.08, 0.12, 0.03, 0.07, -0.01]
    low, high = bootstrap_range(d)
    assert low < sum(d) / len(d) < high
    assert (low, high) == bootstrap_range(d)


def test_clear_lead_stays_above_zero_and_no_lead_does_not():
    assert bootstrap_range([0.05, 0.06, 0.04, 0.07] * 5)[0] > 0
    low, high = bootstrap_range([0.1, -0.1] * 10)
    assert low < 0 < high


def test_identical_differences_have_no_spread():
    low, high = bootstrap_range([0.5] * 10)
    assert low == high == 0.5


def test_compare_counts_wins():
    ref = "shares rose 8% after earnings"
    good, bad = score_all([(ref, ref)] * 3), score_all([(ref, "nothing in common here")] * 3)
    c = compare(good, bad)["rouge1"]
    assert c["difference"] == 1.0 and c["bart_better_on"] == 3

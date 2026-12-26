import random

from benchmark_tone import normalise, start_of, unseen
from train_tone import batches, clean_split


def test_copies_of_a_post_look_the_same():
    assert normalise("Apple FALLS 2%! https://t.co/abc") == normalise("apple falls 2%")
    # A real pair: the ticker in front once hid 59 copies from the check.
    assert normalise("$TAP - Barclays cools on Molson Coors https://t.co/F") == normalise("Barclays cools on Molson Coors")
    assert "2.5%" in normalise("Profit up $5 and 2.5%.")  # an amount is not a ticker


def test_posts_seen_in_training_are_not_scored():
    texts, labels = unseen(["$TAP - Barclays cools on Molson Coors", "Gold is flat"], ["negative", "neutral"],
                           ["Barclays cools on Molson Coors https://t.co/x"])
    assert (texts, labels) == (["Gold is flat"], ["neutral"])


def test_nothing_from_the_test_set_is_trained_on():
    posts = ["Oil rises 3% today https://t.co/1", "Oil rises 3% today", "Fed holds rates steady again this week, says A",
             "Gold is flat", "Banks gain", "Tech slips"]
    test = ["oil rises 3% today!", "Fed holds rates steady again this month, says B"]
    train, dev = clean_split(posts, ["neutral"] * 6, test)
    left = {t for t, _ in train + dev}
    assert left == {"Gold is flat", "Banks gain", "Tech slips"}


def test_repeats_and_lookalikes_never_sit_on_both_sides():
    posts = [f"Company {i // 2} says that profit rose {i % 2} percent" for i in range(80)]
    train, dev = clean_split(posts + posts[:5], ["positive"] * 85, [])
    assert len(train) + len(dev) == 80 and dev
    assert not {start_of(t) for t, _ in train} & {start_of(t) for t, _ in dev}


def test_batches_use_every_item_once():
    items = [[0] * n for n in (5, 1, 9, 3, 7)]
    assert sorted(i for g in batches(items, 2, random.Random(0)) for i in g) == [0, 1, 2, 3, 4]

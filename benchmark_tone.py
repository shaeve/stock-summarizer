# benchmark_tone.py
"""How often does FinBERT get the tone right?

Compares its label with a human label on 2,388 short finance posts, the validation
split of zeroshot/twitter-financial-news-sentiment (MIT licence). train_tone.py never
trains on these posts or on near-copies of them.

It scores one short text at a time, so it tests the model, not the app's
whole-article score (several sentences averaged, headline counted twice).

    pip install -r requirements-dev.txt
    python benchmark_tone.py       # one to two minutes on a laptop

That tests the app's fine-tuned model. To test the original FinBERT, set
SENTIMENT_LAYERS=none first. Results go to outputs/benchmark_tone_<model>.json.
"""
import json
import os
import random

import config

DATASET, FILE = "zeroshot/twitter-financial-news-sentiment", "sent_valid.csv"
LABELS = ("negative", "positive", "neutral")  # the dataset's 0 (bearish), 1 (bullish), 2 (neutral)


def load_samples():
    from datasets import load_dataset

    ds = load_dataset(DATASET, data_files={"validation": FILE}, split="validation")
    return [row["text"] for row in ds], [LABELS[row["label"]] for row in ds]


def report(truth: list, predicted: list) -> dict:
    """Accuracy, precision/recall/F1 per label, their plain average (macro F1), and the error table."""
    table = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(truth, predicted):
        table[t][p] += 1
    per_label = {}
    for k in LABELS:
        hit, said, real = table[k][k], sum(table[t][k] for t in LABELS), sum(table[k].values())
        precision, recall = hit / said if said else 0.0, hit / real if real else 0.0
        f1 = 2 * precision * recall / (precision + recall) if hit else 0.0
        per_label[k] = {"precision": precision, "recall": recall, "f1": f1, "count": real}
    n = len(truth)
    return {
        "n": n,
        "accuracy": sum(table[k][k] for k in LABELS) / n,
        "macro_f1": sum(v["f1"] for v in per_label.values()) / len(LABELS),
        # What you'd score by always answering with the most common label.
        "always_most_common": max(v["count"] for v in per_label.values()) / n,
        # The costly mistake: good news called bad, or bad called good.
        "opposite": (table["positive"]["negative"] + table["negative"]["positive"]) / n,
        "per_label": per_label,
        "table": table,
    }


def accuracy_range(truth: list, predicted: list, rounds: int = 2000, seed: int = 0) -> tuple:
    """95% bootstrap range for the accuracy (see benchmark.py for the idea)."""
    rng = random.Random(seed)
    right = [t == p for t, p in zip(truth, predicted)]
    n = len(right)
    means = sorted(sum(rng.choices(right, k=n)) / n for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def main():
    from sentiment import score_sentences

    texts, truth = load_samples()
    print(f"Scoring {len(texts)} labelled posts...")
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: much faster
    predicted, sure = [None] * len(texts), [0.0] * len(texts)
    for i, row in zip(order, score_sentences([texts[i] for i in order], batch_size=32)):
        predicted[i] = max(LABELS, key=lambda k: row[k])
        sure[i] = row[predicted[i]]
    name = "finbert-original" if config.SENTIMENT_LAYERS == "none" else "finbert-tuned"
    if config.SENTIMENT_MODEL != config.FINBERT:
        name = os.path.basename(config.SENTIMENT_MODEL)
    result = {"model": name, **report(truth, predicted)}
    result["accuracy_range_95"] = accuracy_range(truth, predicted)

    low, high = result["accuracy_range_95"]
    print(f"\nAccuracy {result['accuracy']:.1%} (95% range {low:.1%} to {high:.1%}), macro F1 {result['macro_f1']:.3f}")
    print(f"Always answering the most common label: {result['always_most_common']:.1%}")
    high = [t == p for t, p, s in zip(truth, predicted, sure) if s >= 0.9]
    result["when_over_90_sure"] = {"posts": len(high), "accuracy": sum(high) / max(len(high), 1)}
    print(f"Good and bad swapped: {result['opposite']:.1%}")
    print(f"When over 90% sure ({len(high)} posts): right {result['when_over_90_sure']['accuracy']:.1%}\n")
    print(f"{'':10}{'precision':>10}{'recall':>8}{'F1':>7}{'posts':>7}")
    for k, v in result["per_label"].items():
        print(f"{k:10}{v['precision']:10.3f}{v['recall']:8.3f}{v['f1']:7.3f}{v['count']:7}")
    print("\nHuman label (row) against FinBERT's label (column)")
    print(f"{'':10}" + "".join(f"{k:>10}" for k in LABELS))
    for t in LABELS:
        print(f"{t:10}" + "".join(f"{result['table'][t][p]:10}" for p in LABELS))
    os.makedirs("outputs", exist_ok=True)
    # The guesses are kept so two models can be compared post by post.
    with open(f"outputs/benchmark_tone_{name}.json", "w", encoding="utf-8") as f:
        json.dump({**result, "predicted": predicted}, f)


if __name__ == "__main__":
    main()

# benchmark.py
"""Reference-based ROUGE: the evaluation the app's live scores can't give.

Scores BART against human-written highlights from the CNN/DailyMail test set
(business/market stories only, by keyword) and compares it with a Lead-3
baseline (first three sentences), the standard extractive baseline in the
summarisation literature.

The averages alone can't say whether a lead is real or luck, so each metric also
gets a 95% range from a paired bootstrap (see bootstrap_range).

    pip install datasets
    python benchmark.py            # all 63 matching articles
    python benchmark.py --n 10     # quick look

Results are written to outputs/benchmark.json.
"""
import argparse
import json
import os
import random

import config
from evaluation import evaluate_summary
from preprocess import financial_keyword_hits, split_sentences
from summarizer import summarize_article


def load_samples(n: int, min_fin_hits: int = 3):
    from datasets import load_dataset

    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
    out = []
    for row in ds:
        if financial_keyword_hits(row["article"][:3000]) >= min_fin_hits:
            out.append((row["article"], row["highlights"]))
            if len(out) >= n:
                break
    return out


METRICS = ("rouge1", "rouge2", "rougeL")


def score_all(pairs):
    """{metric: [F1 of each article]} for (reference, summary) pairs."""
    scores = [evaluate_summary(ref, hyp) for ref, hyp in pairs]
    return {k: [s[k].fmeasure for s in scores] for k in METRICS}


def mean(values):
    return sum(values) / len(values)


def mean_scores(pairs):
    return {k: round(mean(v), 4) for k, v in score_all(pairs).items()}


def bootstrap_range(differences, rounds=5000, seed=0):
    """95% range for the average of per-article differences (BART minus Lead-3).

    Would the lead survive a different set of articles? We can't collect new
    ones, so we imitate it: draw the same number of articles at random from the
    ones we have, allowing repeats, and average their differences. Repeat 5000
    times and keep the middle 95% of the averages. If that range stays above 0,
    the lead is unlikely to be luck. "Paired" means both systems are always
    compared on the same article.
    """
    rng = random.Random(seed)  # fixed seed: same scores in, same range out
    n = len(differences)
    means = sorted(mean(rng.choices(differences, k=n)) for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def compare(bart_scores, lead_scores):
    """Average lead of BART over Lead-3 per metric, its 95% range, and the win count."""
    out = {}
    for k in METRICS:
        diff = [b - l for b, l in zip(bart_scores[k], lead_scores[k])]
        low, high = bootstrap_range(diff)
        out[k] = {"difference": round(mean(diff), 4), "range_95": [round(low, 4), round(high, 4)],
                  "bart_better_on": sum(d > 0 for d in diff)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=63,
                   help="articles to score (only 63 in the test set match; default %(default)s)")
    a = p.parse_args()

    samples = load_samples(a.n)
    print(f"Loaded {len(samples)} finance-related CNN/DailyMail test articles.")
    bart, lead, fallbacks = [], [], 0
    for i, (article, ref) in enumerate(samples, 1):
        print(f"  {i}/{len(samples)}")
        summary, method = summarize_article(article)
        bart.append((ref, summary))
        fallbacks += method != "bart"  # then the article's own sentences are scored, not BART's
        lead.append((ref, " ".join(split_sentences(article)[:3])))

    b, l = score_all(bart), score_all(lead)
    result = {
        "n": len(samples),
        "model": config.SUMMARIZER_MODEL,
        "backend": config.SUMMARIZER_BACKEND,
        "not_by_bart": fallbacks,
        "bart": {k: round(mean(b[k]), 4) for k in METRICS},
        "lead3": {k: round(mean(l[k]), 4) for k in METRICS},
        "bart_minus_lead3": compare(b, l),
    }
    print(f"\nSummaries BART didn't write itself: {fallbacks} of {len(samples)}")
    print(f"\n{'':8}{'BART':>8}{'Lead-3':>8}{'lead':>9}   95% range           BART better on")
    for k in METRICS:
        c = result["bart_minus_lead3"][k]
        print(f"{k:8}{result['bart'][k]:8.3f}{result['lead3'][k]:8.3f}{c['difference']:+9.3f}   "
              f"{c['range_95'][0]:+.3f} to {c['range_95'][1]:+.3f}    {c['bart_better_on']} of {len(samples)}")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/benchmark.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

# benchmark.py
"""Reference-based ROUGE: the evaluation the app's live scores can't give.

Scores BART against human-written highlights from the CNN/DailyMail test set
(business/market stories only, by keyword) and compares it with a Lead-3
baseline (first three sentences), the standard extractive baseline in the
summarisation literature.

    pip install datasets
    python benchmark.py --n 50

Results are written to outputs/benchmark.json.
"""
import argparse
import json
import os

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


def mean_scores(pairs):
    keys = ("rouge1", "rouge2", "rougeL")
    tot = {k: 0.0 for k in keys}
    for ref, hyp in pairs:
        s = evaluate_summary(ref, hyp)
        for k in keys:
            tot[k] += s[k].fmeasure
    return {k: round(v / len(pairs), 4) for k, v in tot.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    a = p.parse_args()

    samples = load_samples(a.n)
    print(f"Loaded {len(samples)} finance-related CNN/DailyMail test articles.")
    bart, lead = [], []
    for i, (article, ref) in enumerate(samples, 1):
        print(f"  {i}/{len(samples)}")
        bart.append((ref, summarize_article(article)[0]))
        lead.append((ref, " ".join(split_sentences(article)[:3])))

    result = {"n": len(samples), "bart": mean_scores(bart), "lead3": mean_scores(lead)}
    print(json.dumps(result, indent=2))
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/benchmark.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

# evaluation.py
"""Summary quality checks.

Live news has no human-written reference summary, so these scores compare each
summary against its own source article:

* ROUGE-1/2/L (source overlap): how much of the summary's wording comes from
  the article. Useful as a sanity check, but NOT the benchmark ROUGE reported
  in papers, which needs reference summaries. For that, run benchmark.py.
* Number faithfulness: share of figures in the summary (prices, %, counts)
  that also appear in the article. A financial summary with an invented number
  is worse than useless, and this catches the most damaging kind of
  hallucination.
* Novel bigrams: share of summary bigrams not in the article, i.e. how
  abstractive (rewritten rather than copied) the summary is.
* Compression: summary length / article length.
"""
import re

from rouge_score import rouge_scorer

_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def evaluate_summary(original: str, summary: str) -> dict:
    """ROUGE scores (rouge_score Score tuples) of summary vs. its source."""
    return _scorer.score(original, summary)


def extract_numbers(text: str) -> set:
    nums = set()
    for m in _NUM_RE.findall(text):
        n = m.replace(",", "").rstrip(".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        nums.add(n)
    return nums


def number_faithfulness(original: str, summary: str):
    """Fraction of summary numbers present in the source, or None if the summary has none."""
    in_summary = extract_numbers(summary)
    if not in_summary:
        return None
    return len(in_summary & extract_numbers(original)) / len(in_summary)


def unsupported_numbers(original: str, summary: str) -> list:
    return sorted(extract_numbers(summary) - extract_numbers(original))


def _bigrams(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return set(zip(w, w[1:]))


def novel_bigram_ratio(original: str, summary: str) -> float:
    s = _bigrams(summary)
    return len(s - _bigrams(original)) / len(s) if s else 0.0


def evaluate_all(originals: list, summaries: list) -> dict:
    """Per-article metrics plus averages. Lists must be aligned one-to-one."""
    rows = []
    for orig, summ in zip(originals, summaries):
        r = evaluate_summary(orig, summ)
        rows.append({
            "rouge1": r["rouge1"].fmeasure,
            "rouge2": r["rouge2"].fmeasure,
            "rougeL": r["rougeL"].fmeasure,
            "number_faithfulness": number_faithfulness(orig, summ),
            "unsupported_numbers": unsupported_numbers(orig, summ),
            "novel_bigrams": novel_bigram_ratio(orig, summ),
            "compression": len(summ.split()) / max(1, len(orig.split())),
        })

    def avg(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "per_article": rows,
        "avg": {k: avg(k) for k in ("rouge1", "rouge2", "rougeL", "number_faithfulness",
                                     "novel_bigrams", "compression")},
        "flagged": sum(1 for r in rows if r["unsupported_numbers"]),
    }

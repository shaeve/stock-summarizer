# evaluation.py
"""Summary quality checks.

Live news has no human-written reference summary, so these scores compare each
summary against its own source article:

* ROUGE-1/2/L (source overlap): how much of the summary's wording comes from
  the article. Useful as a sanity check, but NOT the benchmark ROUGE reported
  in papers, which needs reference summaries. For that, run benchmark.py.
* Number faithfulness: share of figures in the summary (prices, %, counts)
  that also appear in the article, with the same size (million, billion). A financial summary with an invented number
  is worse than useless, and this catches the most damaging kind of
  hallucination.
* Wrong currency: a price whose number is in the article, but with another currency.
  BART once turned $481.10 into £481.10. Such a summary is not used (see summarizer.py).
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


_SIZE_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:[\s-]?(thousand|million|billion|trillion|lakh|crore|mn|bn|tn)|([mb]))?\b", re.I)
_SIZES = {"mn": "million", "m": "million", "bn": "billion", "b": "billion", "tn": "trillion"}


def sizes(text: str) -> dict:
    """{number: the size words written after it}, e.g. {"2.5": {"million"}}. No size word counts as ""."""
    found = {}
    for number, word, letter in _SIZE_RE.findall(text):
        word = (word or letter).lower()
        for n in extract_numbers(number):
            found.setdefault(n, set()).add(_SIZES.get(word, word))
    return found


def wrong_sizes(original: str, summary: str) -> dict:
    """{number: size} for numbers that the article only gives with another size: $2.5 million, not billion."""
    source = sizes(original)
    return {n: size for n, used in sizes(summary).items() for size in used
            if size and source.get(n) and "" not in source[n] and size not in source[n]}


def number_faithfulness(original: str, summary: str):
    """Fraction of summary numbers supported by the source, or None if the summary has none."""
    in_summary = extract_numbers(summary)
    if not in_summary:
        return None
    wrong = (in_summary - extract_numbers(original)) | set(wrong_sizes(original, summary))
    return 1 - len(wrong) / len(in_summary)


def unsupported_numbers(original: str, summary: str) -> list:
    """Figures in the summary that aren't in the article, or are there with another size."""
    return sorted((extract_numbers(summary) - extract_numbers(original))
                  | {f"{n} {size}" for n, size in wrong_sizes(original, summary).items()})


# A sign or code before the number, or a word after it: "$5", "Rs 5", "5 billion dollars".
_MONEY = re.compile(
    r"(?:(?<![A-Za-z])(?P<before>(?:US|HK|NZ|[ACSR])?\$|[£€¥₹]|Rs\.?|INR|USD|EUR|GBP|JPY|CNY)\s?)?"
    r"(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:[\s-]?(?:thousand|million|billion|trillion|lakh|crore|mn|bn|m|b)\b)?"
    r"(?:[\s-]?(?P<after>dollars?|pounds?|euros?|rupees?|yen|yuan)\b)?", re.I)
_SAME = {"us$": "$", "usd": "$", "dollar": "$", "gbp": "£", "pound": "£", "eur": "€", "euro": "€",
         "rs": "₹", "inr": "₹", "rupee": "₹", "jpy": "¥", "yen": "¥", "cny": "¥", "yuan": "¥"}


def money(text: str) -> dict:
    """{number: {currency: how it was written}} for every amount with a currency."""
    found = {}
    for m in _MONEY.finditer(text):
        for sign in (m["before"], m["after"]):
            if sign:
                sign = sign.lower().rstrip(".")
                sign = sign if sign == "rs" else sign.removesuffix("s")
                for number in extract_numbers(m["number"]):
                    found.setdefault(number, {})[_SAME.get(sign, sign)] = m[0].strip()
    return found


def wrong_currencies(original: str, summary: str) -> list:
    """Amounts in the summary that the article only gives in another currency."""
    source = money(original)
    return sorted(written for number, used in money(summary).items() if number in source
                  for currency, written in used.items() if currency not in source[number])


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

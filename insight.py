# insight.py
"""Turn per-article sentiment into a market-mood statement.

Uses the tone model's probabilities (net score = P(positive) - P(negative)) instead of
only counting labels, so a 51%-positive article no longer counts the same as a
99%-positive one. Articles are also grouped by sector.

This describes the tone of the news. It is not a forecast or trading advice.
"""
import re

SECTOR_KEYWORDS = {
    "Technology": ["tech", "software", "ai", "chip", "semiconductor", "nvidia", "apple",
                   "microsoft", "google", "alphabet", "amazon", "meta", "infosys", "wipro",
                   "tcs", "it stocks", "cloud", "data center"],
    "Banking & Finance": ["bank", "lender", "loan", "credit", "nbfc", "hdfc", "icici", "sbi",
                          "jpmorgan", "goldman", "insurance", "fintech", "net interest"],
    "Energy & Commodities": ["oil", "crude", "brent", "gas", "opec", "energy", "coal", "gold",
                             "silver", "copper", "metal", "mining"],
    "Auto & EV": ["tesla", "ev", "electric vehicle", "auto", "automaker", "car", "maruti",
                  "tata motors", "deliveries"],
    "Macro & Policy": ["federal reserve", "fed", "rbi", "central bank", "interest rate",
                       "inflation", "gdp", "pmi", "treasury", "yield", "tariff", "rate cut"],
    "Pharma & Health": ["pharma", "drug", "biotech", "fda", "vaccine", "healthcare", "hospital"],
    "Consumer & Retail": ["retail", "consumer", "fmcg", "e-commerce", "walmart", "sales growth"],
}

_SECTOR_RE = {
    s: re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(k) for k in kws) + r")s?(?![a-z0-9])")
    for s, kws in SECTOR_KEYWORDS.items()
}

DISCLAIMER = "This reflects the tone of today's news coverage only. It is not a forecast or financial advice."


def detect_sectors(text: str) -> list:
    low = text.lower()
    return [s for s, rx in _SECTOR_RE.items() if rx.search(low)]


def _mood(score: float, n_pos: int, n_neg: int, total: int) -> str:
    split = min(n_pos, n_neg) / total if total else 0
    if score >= 0.25:
        return "positive"
    if score <= -0.25:
        return "negative"
    if split >= 0.3:
        return "mixed"
    if score >= 0.08:
        return "cautiously positive"
    if score <= -0.08:
        return "cautiously negative"
    return "neutral"


_MOOD_TEXT = {
    "positive": "News flow is clearly positive, with most coverage pointing to gains and strong results.",
    "cautiously positive": "News flow leans positive, though the signals are not strong.",
    "neutral": "News flow is broadly neutral, with balanced or factual coverage.",
    "mixed": "News flow is mixed: strong positive and negative stories are both present.",
    "cautiously negative": "News flow leans negative, with some signs of weakness or uncertainty.",
    "negative": "News flow is clearly negative, with most coverage pointing to declines or risk.",
}


def generate_market_insight(articles: list, sentiments: list) -> dict:
    """articles and sentiments are parallel lists (one sentiment dict per article)."""
    total = len(sentiments)
    if total == 0:
        return {"total": 0, "mood": "no data", "text": "No articles to analyse.",
                "counts": {}, "score": 0.0, "sectors": [], "top_positive": None,
                "top_negative": None, "disclaimer": DISCLAIMER}

    labels = [s["label"] for s in sentiments]
    counts = {k: labels.count(k) for k in ("POSITIVE", "NEGATIVE", "NEUTRAL")}
    score = sum(s["score"] for s in sentiments) / total
    mood = _mood(score, counts["POSITIVE"], counts["NEGATIVE"], total)

    sectors = {}
    for a, s in zip(articles, sentiments):
        for sec in detect_sectors(f"{a.get('title', '')} {a.get('text', '')}"):
            sectors.setdefault(sec, []).append(s["score"])
    sector_rows = sorted(
        ({"sector": k, "articles": len(v), "score": round(sum(v) / len(v), 3)} for k, v in sectors.items()),
        key=lambda r: (-r["articles"], -abs(r["score"])),
    )

    pairs = list(zip(articles, sentiments))
    best = max(pairs, key=lambda p: p[1]["score"])
    worst = min(pairs, key=lambda p: p[1]["score"])

    parts = [_MOOD_TEXT[mood]]
    strong = [r for r in sector_rows if r["articles"] >= 2 and abs(r["score"]) >= 0.2]
    ups = [r["sector"] for r in strong if r["score"] > 0]
    downs = [r["sector"] for r in strong if r["score"] < 0]
    if ups:
        parts.append(f"Coverage of {', '.join(ups)} is upbeat.")
    if downs:
        parts.append(f"{', '.join(downs)} coverage is weaker.")

    return {
        "total": total,
        "counts": counts,
        "score": round(score, 3),
        "mood": mood,
        "text": " ".join(parts),
        "sectors": sector_rows,
        "top_positive": best[0].get("title") if best[1]["score"] > 0.2 else None,
        "top_negative": worst[0].get("title") if worst[1]["score"] < -0.2 else None,
        "disclaimer": DISCLAIMER,
    }


def ranked(articles: list) -> list:
    """Strongest tone first. The position is the story's number everywhere it is shown."""
    return sorted(articles, key=lambda a: -abs(a["sentiment"]["score"]))


FACT_SCORE = 0.5  # how clearly good or bad a sentence must be to count as evidence


def _numbers(items: list) -> str:
    text = [str(i) for i in items]
    return text[0] if len(text) == 1 else ", ".join(text[:-1]) + " and " + text[-1]


def before_you_decide(articles: list, sectors: list, per_side: int = 3) -> dict:
    """The evidence on both sides, plus what the reader should check.

    good / bad: the clearest positive and negative sentences, quoted from the articles,
    at most one per story so a single article can't fill a side.
    checks: reasons to be careful with this report. It never says buy or sell.
    """
    stories = list(enumerate(ranked(articles), 1))

    def facts(key, sign):
        found = []
        for n, a in stories:
            f = a["sentiment"].get(key)
            if f and sign * f["score"] >= FACT_SCORE:
                found.append({"text": f["text"], "score": f["score"], "story": n, "source": a.get("source", "")})
        return sorted(found, key=lambda f: -sign * f["score"])[:per_side]

    def check(numbers, one, many):
        if numbers:
            checks.append(f"Story {numbers[0]} {one}" if len(numbers) == 1 else f"Stories {_numbers(numbers)} {many}")

    checks = []
    check([n for n, a in stories if a["sentiment"].get("low", 0) <= -FACT_SCORE and
           a["sentiment"].get("high", 0) >= FACT_SCORE],
          "contains both good and bad news. Read it in full.", "contain both good and bad news. Read them in full.")
    check([n for n, a in stories if a["sentiment"]["confidence"] < 0.5],
          "has an uncertain label (under 50%).", "have uncertain labels (under 50%).")
    check([n for n, a in stories if a["eval"]["unsupported_numbers"]],
          "has a summary figure that isn't in the article.", "have summary figures that aren't in the articles.")
    check([n for n, a in stories if not a.get("mock") and not a.get("scraped", True)],
          "could only be read as a short description.", "could only be read as short descriptions.")
    single = [r["sector"] for r in sectors if r["articles"] == 1]
    if single:
        checks.append(f"{_numbers(single)} {'rests' if len(single) == 1 else 'each rest'} on a single story.")
    checks.append("Not covered here: share price, valuation and your own risk.")
    return {"good": facts("best", 1), "bad": facts("worst", -1), "checks": checks}


def format_insight(ins: dict) -> str:
    if not ins.get("total"):
        return ins.get("text", "")
    c = ins["counts"]
    lines = [
        "Sentiment Breakdown:",
        f"- Positive: {c['POSITIVE']}",
        f"- Negative: {c['NEGATIVE']}",
        f"- Neutral: {c['NEUTRAL']}",
        f"- Total Articles: {ins['total']}",
        f"- Net tone score: {ins['score']:+.2f} (range -1 to +1)",
        "",
        f"Market Insight ({ins['mood']}):",
        ins["text"],
    ]
    if ins["sectors"]:
        lines += ["", "By sector:"]
        lines += [f"- {r['sector']}: {r['articles']} article(s), tone {r['score']:+.2f}" for r in ins["sectors"]]
    if ins["top_positive"]:
        lines.append(f"\nMost positive story: {ins['top_positive']}")
    if ins["top_negative"]:
        lines.append(f"Most negative story: {ins['top_negative']}")
    lines += ["", ins["disclaimer"]]
    return "\n".join(lines)

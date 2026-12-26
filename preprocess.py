# preprocess.py
"""Rule-based cleaning before the models see any text.

Order: clean -> strip boilerplate sentences -> junk/notice filter -> length and
structure check -> off-topic filter -> financial-relevance check -> near-duplicate removal.

All keyword checks match whole words. Plain substring matching was rejecting
real market news: "eth" (crypto) matched "whether"/"together", "sport" matched
"transport" and "bear" matched "bearing".
"""
import html
import re

import config

# Sentences containing these are page furniture: drop the sentence, keep the article.
BOILERPLATE_PHRASES = [
    "et prime", "read the economic times", "epaper online", "top trending stocks",
    "top searched companies", "other useful links", "top calculators",
    "track latest market news", "expert advice on etmarkets", "cookie",
    "subscribe now", "sign in to read", "terms of service", "privacy policy",
    "newsletter", "all rights reserved", "click here", "below advertisement", "skip advertisement",
    "advertisement scroll", "scroll to continue", "also read |", "also read:",
]

# Articles containing these are notices or opinion pieces, not news: reject.
JUNK_PHRASES = [
    "economics professor", "curriculum change", "textbook economics",
    "as an economist", "my students", "i teach", "op-ed", "opinion:", "column:", "essay:",
    # AGM / corporate notices
    "annual general meeting", "record date for the meeting", "no management presentation",
    "items of business to be brought before", "holders of common shares will be held",
    # Earnings-release scheduling notices
    "conference call to discuss the results", "will host a conference call",
    # Unrelated government news
    "commemorative coin", "un peacekeepers",
]

STRONG_FINANCIAL_KEYWORDS = [
    "stock", "share", "equity", "ipo", "nasdaq", "nyse", "s&p", "dow jones",
    "sensex", "nifty", "bse", "nse", "sebi", "sec", "earnings", "revenue", "profit",
    "quarterly", "fiscal", "investor", "portfolio", "dividend", "valuation",
    "interest rate", "federal reserve", "fed", "central bank", "rbi", "inflation",
    "crude oil", "brent", "commodity", "hedge fund", "market cap", "bull", "bear",
    "rally", "sell-off", "selloff", "nikkei", "hang seng", "ftse", "dax", "index",
    "wall street", "stock market", "bond", "treasury yield", "analyst", "guidance",
    "outlook", "merger", "acquisition", "buyback",
]

# One match is enough to reject (crypto and weapons coverage).
HARD_BLOCKERS = [
    "bitcoin", "ethereum", "solana", "altcoin", "btc", "eth", "hyperliquid",
    "crypto", "cryptocurrency", "blockchain", "defi", "nft", "memecoin",
    "f-35", "missile guidance", "peacekeeper",
]

# Two matches needed: lifestyle and entertainment coverage.
SOFT_BLOCKERS = [
    "professor", "curriculum", "university", "lecture", "recipe", "hotel",
    "restaurant", "wedding", "holiday", "expat", "travel", "tourism", "fashion",
    "celebrity", "movie", "film", "music", "sport", "football", "cricket", "ipl",
    "reality show", "box office", "missile", "warhead", "ammunition",
]

MIN_WORD_COUNT = 35
DEDUP_THRESHOLD = 0.5  # Jaccard similarity of word 3-grams


def _compile(words):
    """One regex matching any of the words as whole words (optionally plural)."""
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9])(?:{alts})(?:s|es)?(?![a-z0-9])")


_FIN_RE = _compile(STRONG_FINANCIAL_KEYWORDS)
_HARD_RE = _compile(HARD_BLOCKERS)
_SOFT_RE = _compile(SOFT_BLOCKERS)
_BOILERPLATE_RE = _compile(BOILERPLATE_PHRASES)
# Also splits at curly quotes: 'fell 35%. \u201cPrices have...' and '...bottomed out.\u201d Shares rose'.
_SENT_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=\.[\"\u201d]))\s+(?=[A-Z0-9\"'\u201c\u2018])")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(text)                         # "S&amp;P" -> "S&P" (was deleted before)
    text = re.sub(r"\[\+\d+ chars\]", "", text)        # NewsAPI truncation marker
    text = re.sub(r"\s+", " ", text).strip()
    return text[: config.MAX_ARTICLE_CHARS]


def split_sentences(text: str) -> list:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def strip_boilerplate(text: str) -> str:
    keep = [s for s in split_sentences(text)
            if not _BOILERPLATE_RE.search(s.lower())]
    return " ".join(keep)


def is_junk(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in JUNK_PHRASES)


def is_quality_article(text: str) -> bool:
    return len(text.split()) >= MIN_WORD_COUNT and len(split_sentences(text)) >= 2


def has_negative_content(text: str) -> bool:
    low = text.lower()
    if _HARD_RE.search(low):
        return True
    return len({_singular(w, SOFT_BLOCKERS) for w in _SOFT_RE.findall(low)}) >= 2  # "hotel, hotels" is one


def _singular(w: str, words: list) -> str:
    for suf in ("es", "s"):
        if w.endswith(suf) and w[: -len(suf)] in words:
            return w[: -len(suf)]
    return w


def financial_keyword_hits(text: str) -> int:
    """Distinct market keywords; 'share' and 'shares' count once."""
    return len({_singular(w, STRONG_FINANCIAL_KEYWORDS) for w in _FIN_RE.findall(text.lower())})


def is_financial_news(text: str, title: str = "") -> bool:
    """Market news has a market keyword in its headline, or is dense with them.
    Without a title, the first sentence stands in for one.

    Two hits anywhere in the body was too loose on live data: a celebrity bail
    story ("bond", "earnings") and a book list ("share") both got through."""
    title = title or (split_sentences(text)[:1] or [""])[0]
    body_hits = financial_keyword_hits(f"{title} {text}")
    return body_hits >= 2 and (financial_keyword_hits(title) >= 1 or body_hits >= 4)


def _shingles(text: str, n: int = 3) -> set:
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()[:80]
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def deduplicate(articles: list, threshold: float = DEDUP_THRESHOLD) -> list:
    """Drop articles whose opening is >= threshold similar to one already kept
    (syndicated copies of the same wire story)."""
    kept, kept_sh = [], []
    for a in articles:
        sh = _shingles(f"{a.get('title', '')} {a['text']}")
        if any(jaccard(sh, other) >= threshold for other in kept_sh):
            continue
        kept.append(a)
        kept_sh.append(sh)
    return kept


def _as_article(a):
    return a if isinstance(a, dict) else {"title": "", "source": "", "url": "", "text": a}


def filter_articles(articles: list):
    """Run the full filter. Returns (kept_articles, stats) where stats counts each
    rejection reason, so the UI can show what was dropped and why."""
    stats = {"fetched": len(articles), "junk": 0, "too_short": 0,
             "off_topic": 0, "not_financial": 0, "duplicate": 0, "kept": 0}
    kept = []
    for raw in articles:
        a = dict(_as_article(raw))
        text = strip_boilerplate(clean_text(a["text"]))
        check = f"{a.get('title', '')}. {text}"
        if is_junk(check):
            reason = "junk"
        elif not is_quality_article(text):
            reason = "too_short"
        elif has_negative_content(check):
            reason = "off_topic"
        elif not is_financial_news(text, a.get("title", "")):
            reason = "not_financial"
        else:
            a["text"] = text
            kept.append(a)
            continue
        stats[reason] += 1
        print(f"  [SKIP {reason.upper():<13}] {(a.get('title') or text)[:65]}")

    unique = deduplicate(kept)
    stats["duplicate"] = len(kept) - len(unique)
    stats["kept"] = len(unique)
    print(f"Kept {len(unique)} of {len(articles)} articles.")
    return unique, stats


def preprocess_articles(articles: list) -> list:
    return filter_articles(articles)[0]

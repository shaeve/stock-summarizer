# sentiment.py
"""Financial sentiment with a fine-tuned RoBERTa.

Its top layers were trained on short finance posts by train_tone.py, so instead of
pushing a whole truncated article through it, each article's headline and
leading sentences are scored one by one and the class probabilities are
averaged. That gives a label, a confidence and a net score in [-1, 1].
"""
import re
from functools import lru_cache

import config
from insight import FACT_SCORE
from preprocess import split_sentences

LABELS = ("positive", "negative", "neutral")


def add_trained_layers(model, path: str) -> int:
    """Replace the model's top layers with the fine-tuned ones from a file. Returns how many tensors."""
    from safetensors.torch import load_file

    trained = {k: v.float() for k, v in load_file(path).items()}
    result = model.load_state_dict(trained, strict=False)
    # The original has no classifier of its own, so without ours the answers would be random.
    wrong = result.unexpected_keys + [k for k in result.missing_keys if k.startswith("classifier.")]
    if not trained or wrong:
        raise ValueError(f"{path} doesn't fit this model: {wrong[:3] or 'it is empty'}")
    return len(trained)


@lru_cache(maxsize=1)
def load_sentiment_model(model_name: str = config.SENTIMENT_MODEL):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging

    print(f"Loading sentiment model: {model_name} ...")
    if model_name == config.TONE_BASE:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=config.TONE_REVISION)
        level = logging.get_verbosity()
        logging.set_verbosity_error()  # it warns about the missing classifier, which is added next
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=config.TONE_REVISION, id2label=dict(enumerate(config.TONE_LABELS)),
            label2id={label: i for i, label in enumerate(config.TONE_LABELS)})
        logging.set_verbosity(level)
        print(f"Added {add_trained_layers(model, config.TONE_LAYERS)} fine-tuned tensors.")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}
    print("Sentiment model ready.")
    return tokenizer, model, device, id2label


def score_sentences(sentences: list, batch_size: int = 16) -> list:
    """Class probabilities {'positive','negative','neutral'} for each sentence."""
    import torch

    tokenizer, model, device, id2label = load_sentiment_model()
    out = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128,
                        return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().tolist()
        for row in probs:
            out.append({id2label[j]: p for j, p in enumerate(row)})
    return out


def aggregate(prob_rows: list, weights: list | None = None) -> dict:
    """Weighted mean of sentence probabilities -> article-level result."""
    if not prob_rows:
        return {"label": "NEUTRAL", "confidence": 0.0, "score": 0.0, "low": 0.0, "high": 0.0,
                "probs": {k: (1.0 if k == "neutral" else 0.0) for k in LABELS}}
    weights = weights or [1.0] * len(prob_rows)
    total = sum(weights)
    probs = {k: sum(w * r.get(k, 0.0) for w, r in zip(weights, prob_rows)) / total for k in LABELS}
    label = max(probs, key=probs.get)
    each = [r.get("positive", 0.0) - r.get("negative", 0.0) for r in prob_rows]
    return {
        "label": label.upper(),
        "confidence": round(probs[label], 3),
        "score": round(probs["positive"] - probs["negative"], 3),  # net tone, -1..1
        "low": round(min(each), 3), "high": round(max(each), 3),  # most negative / positive sentence
        "probs": {k: round(v, 3) for k, v in probs.items()},
    }


def analyze_sentiment(text: str, title: str = "") -> dict:
    return analyze_all_sentiments([{"title": title, "text": text}])[0]


# ---- Which sentences may be quoted under "Before you decide" ----
QUOTE_WORDS = (7, 45)
# Openings that point back to the sentence before. Case matters: "It rose" needs context, "IT stocks rose" does not.
_NEEDS_CONTEXT = re.compile(
    r"^[\"'\u201c\u2018]?(\d|(He|She|It|They|We|I|You|His|Her|Its|Their|Our|My|This|That|These|Those|Such|Both|Another|"
    r"But|And|So|Or|Yet|Still|Also|Then|Thus|Hence|However|Likewise|Similarly|Meanwhile|Moreover|Furthermore|"
    r"Additionally|Besides|Instead|Nevertheless|Nonetheless|Therefore|Consequently|Conversely|Separately|"
    r"As a result|As such|In addition|In contrast|In turn|For example|For instance|That said|"
    r"On the other hand|At the same time|"
    r"The (?:latter|former|same|other|two|three|pair|duo))\b|"
    # "The move comes as..." needs context, "The decision by the Fed..." does not.
    r"The (?:[a-z]+ )?(?:move|decision|deal|announcement|increase|decline|drop|rise|fall|gain|rally|upside)s?\b"
    r"(?! (?:in|of|by|at|to|for|between)\b)|"
    r"The \w+ (?:comes?|came) (?:as|at|after|amid|on)\b|"
    r"Shares (?:have|has|had|are|were)\b)")
_POINTS_BACK = re.compile(r"\bthat (?:time|timeframe|period)\b|\b(?:on|in|of) the (?:stock|shares)\b(?! (?:market|exchange))|"
                          r"\badded\.?$", re.I)
# "The company" is only clear if a name comes first ("Tesla's profit rose as the company sold more cars")
# or right after ("the brokerage firm Jefferies").
_UNNAMED = re.compile(r"\b[Tt]he (?:(?:(?:[a-z][\w-]*|[A-Z]{2,4}) ){0,4}(?:company|firm|stock|bank|lender|brokerage|"
                      r"(?:auto|car|chip|drug)maker|retailer|miner|insurer|airline|startup|conglomerate)|"
                      r"companies|firms|shares|group|(?:benchmark |broader )?index)\b(?! (?:market|exchange|firm|company|[A-Z]))")
_NAME = re.compile(r"(?<!^)(?<![\"'\u201c\u2018])\b(?!(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|January|February|March|April|"
                   r"May|June|July|August|September|October|November|December)[A-Z][a-z]{2,}|"
                   r"^(?!The\b)[A-Z]\w+(?=['\u2019]s\b| (?:shares|stock)\b)")
_PAGE_FURNITURE = re.compile(r" \| |\bkey (?:takeaways|points)\b", re.I)
_RATING = re.compile(r"\b(?:target price|price target|buy rating|sell rating|initiated coverage)\b", re.I)
# Words found in so many headlines that sharing one doesn't mean a sentence is about the same thing.
_COMMON = frozenset("""
    about after ahead amid analyst before brokerage buy call company crore day down drop end expect fall fell firm
    from gain higher high hold investor into jump lakh last live long loss lower low market month more most near new
    news next over per percent price rally rating record report rise rose say sell share should stock surge target than
    that the their this today top trade trading under week what when which will with year yesterday
    monday tuesday wednesday thursday friday
""".split())
_CUT_OFF = re.compile(r"\u2026|\.\.\.|\b(jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|"
                      r"rs|mr|mrs|ms|dr|inc|corp|ltd|co|no|vs|u\.s)\.\W*$", re.I)
# Funds and traders that gain when a share falls: their good news is bad news.
_BETS_AGAINST = re.compile(r"\b(inverse|short[- ]sellers?|short(?=[^.]*\bETFs?\b))\b", re.I)

# Tone models tend to read "rose to a high" as good news even when the thing rising is bad.
_BAD_WHEN_UP = re.compile(r"\b(inflation|cpi|pce|consumer prices|unemployment|jobless|layoffs|job cuts|"
                          r"defaults?|bad loans|npas?|deficit|net loss|"
                          r"(?<!extend )(?<!extended )(?<!extending )(?<!pared )(?<!paring )losses)\b", re.I)
_UP = re.compile(r"\b(rose|rises?|rising|risen|jump\w*|climb\w*|surg\w*|soar\w*|accelerat\w*|increas\w*|"
                 r"widen\w*|grew|higher|hotter|highs?)\b", re.I)
_DOWN = re.compile(r"\b(fell|falls?|falling|fallen|drop\w*|declin\w*|eas(?:ed|es|ing)|cool\w*|slow\w*|"
                   r"narrow\w*|shrank|lower|lows?)\b", re.I)


def _leans_on_context(text: str) -> bool:
    """True if a reader who sees only this sentence can't tell who or what it is about."""
    if _NEEDS_CONTEXT.match(text) or _POINTS_BACK.search(text) or _PAGE_FURNITURE.search(text):
        return True
    if text.count("\u201c") != text.count("\u201d") or text.count('"') % 2:
        return True  # half of a quotation
    unnamed = _UNNAMED.search(text)
    return bool(unnamed) and not _NAME.search(text[:unnamed.start()])


def _topic_words(text: str) -> set:
    words = (re.sub(r"['\u2019]s$", "", w) for w in re.findall(r"[a-z0-9][\w'\u2019&-]{2,}", text.lower()))
    return {w.rstrip("s") for w in words if w not in _COMMON and w.rstrip("s") not in _COMMON}


def _about_headline(text: str, title: str) -> bool:
    return bool(_topic_words(text) & _topic_words(title))


def _clearest(sentences: list, title: str, sign: int) -> dict | None:
    """The strongest good (sign 1) or bad (sign -1) sentence that can be quoted. One that mentions
    something from the headline is preferred, unless it is much weaker."""
    ranked = sorted((s for s in sentences if quotable(s["text"], title, sign)), key=lambda s: -sign * s["score"])
    for s in ranked:
        close = abs(ranked[0]["score"] - s["score"]) <= 0.25 and sign * s["score"] >= FACT_SCORE
        if close and _about_headline(s["text"], title):
            return s
    return ranked[0] if ranked else None


def quotable(text: str, title: str, sign: int) -> bool:
    """Can this sentence stand on its own as good (sign 1) or bad (sign -1) news?

    Leaves out fragments, lines that need the sentence before them, repeats of the headline,
    funds that bet against a share, and likely misreadings such as rising inflation as good news.
    """
    if not QUOTE_WORDS[0] <= len(text.split()) <= QUOTE_WORDS[1]:
        return False
    if _CUT_OFF.search(text) or _leans_on_context(text) or _BETS_AGAINST.search(text):
        return False
    if title and title.lower().rstrip(".!? ") in text.lower():
        return False
    if title and _RATING.search(text) and not _about_headline(text, title):
        return False  # "Elara has a buy rating and a target price of 560": on which share?
    return not (_BAD_WHEN_UP.search(text) and (_UP if sign > 0 else _DOWN).search(text))


def analyze_all_sentiments(articles: list) -> list:
    """articles: dicts with 'text' (and optional 'title'), or plain strings.
    All sentences from all articles go through the model in batches."""
    plan, flat = [], []
    for a in articles:
        if isinstance(a, str):
            a = {"title": "", "text": a}
        sents = split_sentences(a["text"])[: config.SENTIMENT_MAX_SENTENCES]
        weights = [1.0] * len(sents)
        if a.get("title"):
            sents = [a["title"]] + sents
            weights = [2.0] + weights  # the headline carries the story's tone
        plan.append((len(flat), len(sents), weights, 1 if a.get("title") else 0))
        flat.extend(sents)

    rows = score_sentences(flat) if flat else []
    out = []
    for a, (start, n, w, skip) in zip(articles, plan):
        result = aggregate(rows[start:start + n], w)
        # The article's own best and worst sentence (not the headline), for "Before you decide".
        body = [{"text": s, "score": round(r["positive"] - r["negative"], 3)}
                for s, r in zip(flat[start + skip:start + n], rows[start + skip:start + n])]
        title = a.get("title") or ""
        result["best"], result["worst"] = _clearest(body, title, 1), _clearest(body, title, -1)
        out.append(result)
    return out

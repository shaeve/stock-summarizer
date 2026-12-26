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
# Case matters here: "It rose" needs context, "IT stocks rose" does not.
_NEEDS_CONTEXT = re.compile(r"^(\d|(He|She|It|They|This|That|These|Those|But|And|So|However)\b)")
_CUT_OFF = re.compile(r"\u2026|\.\.\.|\b(jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|"
                      r"rs|mr|mrs|ms|dr|inc|corp|ltd|co|no|vs|u\.s)\.\W*$", re.I)
# Funds and traders that gain when a share falls: their good news is bad news.
_BETS_AGAINST = re.compile(r"\b(inverse|short[- ]sellers?|short(?=[^.]*\bETFs?\b))\b", re.I)

# Tone models tend to read "rose to a high" as good news even when the thing rising is bad.
_BAD_WHEN_UP = re.compile(r"\b(inflation|cpi|pce|consumer prices|unemployment|jobless|layoffs|job cuts|"
                          r"defaults?|bad loans|npas?|deficit|net loss|losses)\b", re.I)
_UP = re.compile(r"\b(rose|rises?|rising|risen|jump\w*|climb\w*|surg\w*|soar\w*|accelerat\w*|increas\w*|"
                 r"widen\w*|grew|higher|hotter|highs?)\b", re.I)
_DOWN = re.compile(r"\b(fell|falls?|falling|fallen|drop\w*|declin\w*|eas(?:ed|es|ing)|cool\w*|slow\w*|"
                   r"narrow\w*|shrank|lower|lows?)\b", re.I)


def quotable(text: str, title: str, sign: int) -> bool:
    """Can this sentence stand on its own as good (sign 1) or bad (sign -1) news?

    Leaves out fragments, lines that need the sentence before them, repeats of the headline,
    funds that bet against a share, and likely misreadings such as rising inflation as good news.
    """
    if not QUOTE_WORDS[0] <= len(text.split()) <= QUOTE_WORDS[1]:
        return False
    if _CUT_OFF.search(text) or _NEEDS_CONTEXT.match(text) or _BETS_AGAINST.search(text):
        return False
    if title and title.lower().rstrip(".!? ") in text.lower():
        return False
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
        result["best"] = max((b for b in body if quotable(b["text"], title, 1)), key=lambda b: b["score"], default=None)
        result["worst"] = min((b for b in body if quotable(b["text"], title, -1)), key=lambda b: b["score"], default=None)
        out.append(result)
    return out

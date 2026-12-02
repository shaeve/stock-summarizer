# sentiment.py
"""Financial sentiment with FinBERT.

FinBERT was trained on single sentences (Financial PhraseBank), so instead of
pushing a whole truncated article through it, each article's headline and
leading sentences are scored one by one and the class probabilities are
averaged. That gives a label, a confidence and a net score in [-1, 1].
"""
from functools import lru_cache

import config
from preprocess import split_sentences

LABELS = ("positive", "negative", "neutral")


@lru_cache(maxsize=1)
def load_sentiment_model(model_name: str = config.SENTIMENT_MODEL):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"Loading sentiment model: {model_name} ...")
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
        return {"label": "NEUTRAL", "confidence": 0.0, "score": 0.0,
                "probs": {k: (1.0 if k == "neutral" else 0.0) for k in LABELS}}
    weights = weights or [1.0] * len(prob_rows)
    total = sum(weights)
    probs = {k: sum(w * r.get(k, 0.0) for w, r in zip(weights, prob_rows)) / total for k in LABELS}
    label = max(probs, key=probs.get)
    return {
        "label": label.upper(),
        "confidence": round(probs[label], 3),
        "score": round(probs["positive"] - probs["negative"], 3),  # net tone, -1..1
        "probs": {k: round(v, 3) for k, v in probs.items()},
    }


def analyze_sentiment(text: str, title: str = "") -> dict:
    return analyze_all_sentiments([{"title": title, "text": text}])[0]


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
        plan.append((len(flat), len(sents), weights))
        flat.extend(sents)

    rows = score_sentences(flat) if flat else []
    return [aggregate(rows[start:start + n], w) for start, n, w in plan]

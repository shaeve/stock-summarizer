# summarizer.py
"""Abstractive summarisation with BART (encoder-decoder transformer).

The model loads on first use instead of at import time, so importing this
module is free and the CLI and Streamlit app share the same code.
"""
from functools import lru_cache

import config
from preprocess import split_sentences


@lru_cache(maxsize=1)
def load_summarizer(model_name: str = config.SUMMARIZER_MODEL):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"Loading summariser: {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print(f"Summariser ready on {device}.")
    return tokenizer, model, device


def lead_sentences(text: str, n: int = 2) -> str:
    """Extractive fallback: the first n sentences."""
    return " ".join(split_sentences(text)[:n])


def trim_to_sentence(summary: str) -> str:
    """If generation hit the length limit mid-sentence, drop the unfinished tail."""
    if not summary or summary[-1] in ".!?\"'":
        return summary
    sents = split_sentences(summary)
    return " ".join(sents[:-1]) if len(sents) > 1 else summary


def summarize_article(text: str) -> tuple:
    """Return (summary, method). method is 'bart' or 'lead-2 fallback'."""
    import torch

    tokenizer, model, device = load_summarizer()
    try:
        # Token-level truncation: BART's hard limit is 1024 tokens.
        inputs = tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(device)
        n_tokens = inputs["input_ids"].shape[1]
        # Budget ~75% of the input (capped). Half the input was too tight for
        # short articles and cut summaries off mid-sentence.
        max_len = max(56, min(config.SUMMARY_MAX_TOKENS, int(n_tokens * 0.75)))
        min_len = min(config.SUMMARY_MIN_TOKENS, n_tokens // 3)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                num_beams=config.NUM_BEAMS,
                max_length=max_len,
                min_length=min_len,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        summary = trim_to_sentence(tokenizer.decode(out[0], skip_special_tokens=True).strip())
        if summary:
            return summary, "bart"
    except Exception as e:
        print(f"Summarisation error: {e}")
    return lead_sentences(text), "lead-2 fallback"


def summarize_articles(texts: list, progress=None) -> list:
    """One (summary, method) per input, in the same order. The old version dropped
    failed summaries, which shifted every later summary onto the wrong article
    when ROUGE scores and sentiment were paired up."""
    results = []
    for i, text in enumerate(texts):
        print(f"  Summarising {i + 1}/{len(texts)}...")
        results.append(summarize_article(text))
        if progress:
            progress(i + 1, len(texts))
    return results

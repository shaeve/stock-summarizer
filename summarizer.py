# summarizer.py
"""Abstractive summarisation with BART (encoder-decoder transformer).

Two ways to run the same model (config.SUMMARIZER_BACKEND):

* "ctranslate2" (default): 8-bit weights in the CTranslate2 engine. Uses about a
  third of the memory, which is what lets the app run on a free host.
* "torch": the original full-precision model through Hugging Face `generate`.

The model loads on first use instead of at import time, so importing this
module is free and the CLI and Streamlit app share the same code.
"""
import os
import re
import subprocess
import sys
import tempfile
from functools import lru_cache

import config
from evaluation import wrong_currencies
from preprocess import split_sentences


def _generation_limits(n_tokens: int) -> tuple:
    """(min, max) summary length in tokens for an input of n_tokens.
    Budget ~75% of the input (capped). Half the input was too tight for short
    articles and cut summaries off mid-sentence."""
    max_len = max(56, min(config.SUMMARY_MAX_TOKENS, int(n_tokens * 0.75)))
    return min(config.SUMMARY_MIN_TOKENS, n_tokens // 3), max_len


class TorchBart:
    """Full-precision BART through Hugging Face transformers."""

    def __init__(self, model_name: str):
        self.tokenizer, self.model, self.device = _load_torch(model_name)

    def generate(self, text: str) -> str:
        import torch

        # Token-level truncation: BART's hard limit is 1024 tokens.
        inputs = self.tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(self.device)
        min_len, max_len = _generation_limits(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                num_beams=config.NUM_BEAMS,
                max_length=max_len,
                min_length=min_len,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)


class CTranslate2Bart:
    """The same BART weights stored as 8-bit integers and run by CTranslate2."""

    def __init__(self, model_name: str):
        import ctranslate2
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = ctranslate2.Translator(
            converted_model_path(model_name), device="cpu", compute_type="int8",
            inter_threads=1, intra_threads=config.CPU_THREADS)

    def generate(self, text: str) -> str:
        ids = self.tokenizer(text, max_length=1024, truncation=True)["input_ids"]
        min_len, max_len = _generation_limits(len(ids))
        result = self.model.translate_batch(
            [self.tokenizer.convert_ids_to_tokens(ids)],
            # BART was trained to start every summary with <s>. Without this the
            # output degrades ("drinking poison of poison").
            target_prefix=[["<s>"]],
            beam_size=config.NUM_BEAMS,
            max_decoding_length=max_len,
            min_decoding_length=min_len,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
        )
        tokens = result[0].hypotheses[0]
        return self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True)


def converted_model_path(model_name: str) -> str:
    """Folder holding the 8-bit model. Converts it on the first call (about a minute)."""
    folder = re.sub(r"[^A-Za-z0-9.-]+", "--", model_name) + "-int8"
    candidates = [os.path.join(base, folder) for base in
                  (config.CONVERTED_MODEL_DIR, os.path.join(tempfile.gettempdir(), "stock_summarizer"))]
    for path in candidates:
        if os.path.exists(os.path.join(path, "model.bin")):
            return path
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert_model.py")
    error = ""
    for path in candidates:  # the second one is for hosts with a read-only home folder
        print(f"Converting {model_name} to 8-bit (first run only) ...")
        done = subprocess.run([sys.executable, script, model_name, path], capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        if done.returncode == 0 and os.path.exists(os.path.join(path, "model.bin")):
            return path
        error = (done.stderr or "").strip()[-500:] or f"exit code {done.returncode}"
    raise RuntimeError(f"Could not convert {model_name}: {error}")


@lru_cache(maxsize=1)
def load_summarizer(model_name: str = config.SUMMARIZER_MODEL):
    if config.SUMMARIZER_BACKEND == "torch":
        return TorchBart(model_name)
    if config.SUMMARIZER_BACKEND != "ctranslate2":
        raise ValueError(f"SUMMARIZER_BACKEND must be 'ctranslate2' or 'torch', not {config.SUMMARIZER_BACKEND!r}")
    model = CTranslate2Bart(model_name)
    print("Summariser ready (CTranslate2, 8-bit).")
    return model


def _load_torch(model_name: str):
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
    if not summary or summary[-1] in ".!?\"'\u201d\u2019":
        return summary
    sents = split_sentences(summary)
    return " ".join(sents[:-1]) if len(sents) > 1 else summary


def summarize_article(text: str) -> tuple:
    """Return (summary, method). method is 'bart', 'lead-2 fallback' or 'lead-2 (currency)'."""
    model = load_summarizer()
    try:
        summary = trim_to_sentence(model.generate(text).strip())
        wrong = wrong_currencies(text, summary)
        if wrong:
            print(f"Summary not used, wrong currency: {', '.join(wrong)}")
            return lead_sentences(text), "lead-2 (currency)"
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

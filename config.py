# config.py
"""Central settings. Every value can be overridden with an environment variable
(or a line in .env), so the deployed app can switch to a smaller model without
code changes."""
import os

from dotenv import load_dotenv

load_dotenv()

# Models
SUMMARIZER_MODEL = os.getenv("SUMMARIZER_MODEL", "facebook/bart-large-cnn")
# Tone: RoBERTa with its top layers fine-tuned by train_tone.py. Those layers are kept in the
# repo and laid over the original, so they need this exact version of it.
TONE_BASE = "FacebookAI/roberta-base"
TONE_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
TONE_LAYERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "roberta_top_layers.safetensors")
TONE_LABELS = ("negative", "positive", "neutral")  # the order it was trained with
# Any other three-label tone model from Hugging Face is used as it is, e.g. ProsusAI/finbert.
SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", TONE_BASE)

# How BART runs. "ctranslate2" is an 8-bit copy of the same model: about 0.7 GB
# of memory instead of 2.3 GB, so it fits a free host. "torch" is the original
# full-precision model.
SUMMARIZER_BACKEND = os.getenv("SUMMARIZER_BACKEND", "ctranslate2")
CONVERTED_MODEL_DIR = os.getenv(
    "CONVERTED_MODEL_DIR", os.path.join(os.path.expanduser("~"), ".cache", "stock_summarizer"))
CPU_THREADS = int(os.getenv("CPU_THREADS", str(min(4, os.cpu_count() or 1))))

# Fetching
DEFAULT_NUM_ARTICLES = int(os.getenv("NUM_ARTICLES", "30"))
# Stories summarised per report. BART is the slow step, so this sets the run time.
MAX_STORIES = int(os.getenv("MAX_STORIES", "12"))
MAX_AGE_DAYS = 4  # RSS stories older than this are ignored (covers long weekends)
SCRAPE_TIMEOUT_S = 6    # longest wait for a site to send something
SCRAPE_DEADLINE_S = 15  # longest time for a whole page
MAX_PAGE_BYTES = 3_000_000
SCRAPE_WORKERS = 8

# Text limits. BART reads at most 1024 tokens (about 700 words), so keeping
# ~4000 characters gives it the whole usable window.
MAX_ARTICLE_CHARS = 4000

# Summary length in tokens (bart-large-cnn's own defaults are 56..142)
SUMMARY_MAX_TOKENS = 142
SUMMARY_MIN_TOKENS = 30
NUM_BEAMS = 4

# Sentiment: how many sentences of each article the tone model reads
SENTIMENT_MAX_SENTENCES = 10

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")


def get_api_key():
    """NewsAPI key from Streamlit secrets (when running under Streamlit) or env/.env."""
    import sys

    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            key = st.secrets.get("NEWS_API_KEY")
            if key:
                return key
        except Exception:
            pass
    key = os.getenv("NEWS_API_KEY")
    if key and key != "your_newsapi_key_here":
        return key
    return None

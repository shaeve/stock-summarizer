# AI Stock News Summariser

Fetches the day's stock-market news, filters out noise, summarises each story with
**BART** (abstractive, encoder-decoder transformer), scores its tone with **FinBERT**
(financial sentiment), and builds a daily briefing with a market-mood statement,
a sector breakdown and summary-quality checks. Runs as a CLI, a scheduler, or a
Streamlit web app.

> It describes the tone of news coverage. It does not predict prices or give
> trading advice.

## Pipeline

```
NewsAPI ──► parallel scraping (8 threads, BeautifulSoup)
        ──► rule-based filter: boilerplate strip · notice/opinion · length ·
            off-topic (crypto, lifestyle) · financial relevance · near-duplicates (Jaccard)
        ──► BART  ─ abstractive summary per article (beam search, token-aware length)
        ──► FinBERT ─ sentence-level probabilities, averaged per article (headline ×2)
        ──► insight: confidence-weighted net tone, mood, sector breakdown
        ──► evaluation: ROUGE vs. source, number faithfulness, abstractiveness
        ──► outputs/<timestamp>.md + .json  ──► History view in the app
```

| File | Role |
|---|---|
| `config.py` | Model names, limits, API-key lookup (env vars override everything) |
| `fetch_news.py` | NewsAPI query (market-wide or one company/sector) and parallel scraping |
| `preprocess.py` | Cleaning and filtering, with a count for each rejection reason |
| `summarizer.py` | BART via `AutoModelForSeq2SeqLM.generate`, loaded on first use |
| `sentiment.py` | FinBERT sentence-level scoring and aggregation |
| `insight.py` | Mood, net tone score, sector tone, top stories |
| `evaluation.py` | ROUGE-1/2/L, number faithfulness, novel bigrams, compression |
| `pipeline.py` | The single end-to-end pipeline shared by CLI, scheduler and app |
| `daily_summary.py` | Markdown report |
| `save_output.py` | Saves `.md` + `.json`, loads history |
| `main.py` / `scheduler.py` / `app.py` | CLI / interval runner / Streamlit UI |
| `benchmark.py` | Reference-based ROUGE on CNN/DailyMail, BART vs. Lead-3 |
| `tests/` | pytest suite (models stubbed, runs in seconds) |

## Setup

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # then put your NewsAPI key in .env
```

Get a free key at <https://newsapi.org/register>. Without a key the app uses
built-in sample articles, and every feature still works.

## Run

```bash
streamlit run app.py                  # web app
python main.py                        # CLI, market-wide
python main.py --topic "Reliance"     # CLI, one company or sector
python main.py --mock                 # CLI, sample articles
python scheduler.py --hours 24        # run every 24 h
pytest                                # tests (pip install -r requirements-dev.txt)
python benchmark.py --n 50            # reference-based ROUGE (needs `datasets`)
```

The first run downloads the models (about 1.6 GB for BART and 0.4 GB for FinBERT).

## Evaluation: what the numbers mean

Live news has **no human reference summary**, so the app's ROUGE compares each
summary with its own source article. That measures how much of the summary's
wording comes from the article, not quality against a gold standard, so it is
labelled "vs. source" throughout. Two extra checks cover what ROUGE misses:

* **Number faithfulness**: the share of figures in a summary (prices, %, counts)
  that appear in the source. Summaries with unsupported figures are flagged in
  the UI, since a wrong number is the most harmful hallucination in finance.
* **Novel bigrams**: how much of the summary is rewritten rather than copied.

For the standard reference-based ROUGE, `benchmark.py` scores BART against
human-written highlights from finance-related CNN/DailyMail test articles and
compares it with the Lead-3 baseline. Report the numbers it writes to
`outputs/benchmark.json`, not the published BART paper figures.

## Deploying on Streamlit Cloud

1. Push to GitHub (`.env`, `secrets.toml` and `outputs/` are git-ignored).
2. On share.streamlit.io, create an app with `app.py` as the entry point.
3. Under **Settings → Secrets** add `NEWS_API_KEY = "..."`.
4. If the app runs out of memory, also add
   `SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"` as an environment
   variable or secret.

## Known limitations

* NewsAPI's free tier truncates content; full text depends on scraping, which
  fails on paywalled sites (the headline and description are used instead).
* BART can still hallucinate. The number check catches wrong figures, not wrong names.
* Sector tagging and filtering are keyword-based.
* The free NewsAPI tier allows 100 requests a day; the app caches fetches for 15 minutes.

## Models

* `facebook/bart-large-cnn`: MIT licence
* `ProsusAI/finbert`: Apache 2.0 licence

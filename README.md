# AI Stock News Summariser

**[Try the live app](https://shaeve-stock-summarizer-app-beafbm.streamlit.app/)** (if it has been asleep, the first
report takes a few minutes while the models load)

Fetches the day's stock-market news, filters out noise, summarises each story with
**BART** (abstractive, encoder-decoder transformer), scores its tone with **FinBERT**
(financial sentiment), and builds a daily briefing with a market-mood statement,
a sector breakdown and summary-quality checks. Runs as a CLI, a scheduler, or a
Streamlit web app.

> It describes the tone of news coverage. It does not predict prices or give
> trading advice.

## Pipeline

```
RSS feeds / GDELT / NewsAPI ──► parallel scraping (8 threads, BeautifulSoup)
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
| `config.py` | Model names, limits, API-key lookup (most settings can be set with env vars) |
| `fetch_news.py` | News sources (market-wide or one company/sector) and parallel scraping |
| `preprocess.py` | Cleaning and filtering, with a count for each rejection reason |
| `summarizer.py` | BART, run as 8-bit CTranslate2 (default) or full-precision PyTorch |
| `convert_model.py` | One-time conversion of BART to the 8-bit format |
| `sentiment.py` | FinBERT sentence-level scoring and aggregation |
| `insight.py` | Mood, net tone score, sector tone, top stories |
| `evaluation.py` | ROUGE-1/2/L, number faithfulness, novel bigrams, compression |
| `pipeline.py` | The single end-to-end pipeline shared by CLI, scheduler and app |
| `daily_summary.py` | Markdown report |
| `save_output.py` | Saves `.md` + `.json`, loads history |
| `main.py` / `scheduler.py` / `app.py` | CLI / interval runner / Streamlit UI |
| `web_helpers.py` | Safe display of web text, shared 15-minute report cache |
| `benchmark.py` | Reference-based ROUGE on CNN/DailyMail, BART vs. Lead-3 |
| `tests/` | pytest suite (models stubbed, runs in seconds) |

## Setup

Python 3.11 to 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

No API key is needed: live news comes from publishers' RSS feeds and the
[GDELT Project](https://www.gdeltproject.org/). For local development you can use
[NewsAPI](https://newsapi.org/register) instead: `copy .env.example .env`, then put
your key in `.env`. If no source answers, the app shows built-in sample articles and
says so.

## Run

```bash
streamlit run app.py                  # web app
python main.py                        # CLI, market-wide
python main.py --topic "Reliance"     # CLI, one company or sector
python main.py --mock                 # CLI, sample articles
python scheduler.py --hours 24        # run every 24 h
pytest                                # tests (pip install -r requirements-dev.txt)
python benchmark.py                   # reference-based ROUGE (needs `datasets`)
```

The first run downloads the models (about 1.6 GB for BART and 0.4 GB for FinBERT)
and converts BART to 8-bit, which is then kept in `~/.cache/stock_summarizer`.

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
compares it with the Lead-3 baseline (the article's first three sentences).

### Benchmark results

Mean F1 on 63 articles, which is every article in the 11,490-article test split
that has at least 3 distinct market keywords in its first 3,000 characters:

| Metric | BART | Lead-3 | Difference (95% CI) |
|---|---|---|---|
| ROUGE-1 | **0.442** | 0.405 | +0.037 (+0.011 to +0.064) |
| ROUGE-2 | **0.237** | 0.201 | +0.037 (+0.009 to +0.066) |
| ROUGE-L | **0.330** | 0.269 | +0.061 (+0.033 to +0.090) |

The confidence intervals come from a paired bootstrap over the articles. All of this is
printed by `python benchmark.py` and saved to `outputs/benchmark.json`. Differences are
calculated before rounding.

These are for the 8-bit model the app uses. Full-precision BART
(`SUMMARIZER_BACKEND=torch`) scored 0.445 / 0.240 / 0.329, so shrinking the model to
about a third of the memory made no measurable difference.

How to read them:

* The sample is small, and the keyword rule lets in some non-finance stories
  (a few are about football).
* `bart-large-cnn` was fine-tuned on the training split of this same dataset, so
  these scores don't show how well it does on live NewsAPI articles.
* ROUGE-L here is the plain sentence-agnostic version, so don't compare it directly
  with the ROUGE-L in the BART paper.

## Deploying on Streamlit Community Cloud (free)

1. Push the project to a GitHub repository (`.env`, `secrets.toml` and `outputs/`
   are git-ignored, so no key is uploaded).
2. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
3. Pick the repository, branch `main` and main file `app.py`, then **Deploy**.

No secrets or settings are needed. **Don't add a NewsAPI key there:** its free plan
is for development only and doesn't allow deployed apps.

What to expect:

* The first start takes a few minutes: it downloads 2 GB of models and converts BART.
  In a Linux rehearsal limited to 2 CPUs and 2.7 GB of memory (Community Cloud's
  approximate maximum), starting from nothing took about 3 minutes, a 12-story live
  report about 1 minute, and memory peaked at 2.2 GB. The real host may be slower.
* The app sleeps after a period without visitors, and restarts from scratch when
  someone wakes it.
* Saved reports (History) are cleared on every restart.
* One report is built at a time; other visitors wait their turn. Repeating the same
  request within 15 minutes is instant.

Useful environment variables or root-level secrets: `MAX_STORIES` (default 12) for
shorter runs, `CPU_THREADS`, and `SUMMARIZER_BACKEND = "torch"` for the
full-precision model on a machine with 4 GB or more to spare.

## Known limitations

* Full text depends on scraping, which fails on paywalled sites (the headline and
  description are used instead).
* Company searches cover the last few days only, and a quiet company may have no
  results. GDELT, the backup search, is slow and refuses repeated requests.
* RSS feeds are offered for personal, non-commercial use, so check each publisher's
  terms before turning this into a commercial product.
* BART can still hallucinate. The number check catches wrong figures, not wrong names.
* Sector tagging and filtering are keyword-based.

## Models

* `facebook/bart-large-cnn`: MIT licence
* `ProsusAI/finbert`: Apache 2.0 licence

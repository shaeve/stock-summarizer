# StockN

**Stock news, summarised and weighed before you decide.**

**[Open the live app](https://stockn.streamlit.app/)** (free hosting: if it has been
asleep, the first briefing takes a few extra minutes while the AI models load)

![StockN showing a briefing made from its sample articles](docs/screenshot.jpg)

StockN collects the latest stock-market stories, throws out the noise, writes a short summary of each one with
**BART**, and scores how positive or negative the wording is with a **FinBERT** model fine-tuned for
this project (86.3% accuracy, up from 72.5%). Then it puts the clearest good
and bad facts side by side, so you know what happened and what to research next.

> It helps with the research before a decision. It does not predict prices or tell you to buy or sell.

**Contents:** [Use it](#use-it) | [Set it up](#set-it-up-on-your-computer) | [Settings](#settings) |
[Fix common problems](#fix-common-problems) | [How it works](#how-it-works) | [Results](#results) |
[Put it online](#deploying-on-streamlit-community-cloud-free) | [Limits](#known-limitations)

## Use it

1. Type a company or sector, or leave the box empty for the whole market. Use the everyday name
   ("Nvidia", not "NVDA").
2. Press **Get the briefing**. It usually takes one to two minutes.
3. Start at the top: the market's mood, the tone of each sector, and the tone of each story. In the chart, the bar
   is a story's overall tone and the line runs from its most negative sentence to its most positive one.
4. Read **Before you decide**: the clearest good and bad facts, quoted from the articles, and what to check yourself.
5. Open a headline to read the full article before relying on any figure.

| Page | What it shows |
|---|---|
| Briefing | Mood, sectors, tone chart, the good and bad facts, and every story with its summary |
| Summary check | Whether the figures in the summaries are in the articles, plus ROUGE scores |
| Left out | How many articles were dropped, and why |
| Past reports | Earlier reports and the market trend |
| How to use | The full guide, including what the scores mean |

To try it without waiting for live news, open **Options** and press **Show a sample briefing**.

## Set it up on your computer

You need [Python](https://www.python.org/downloads/) 3.11 to 3.14, [Git](https://git-scm.com/downloads), about
5 GB of free disk space and 4 GB of free memory. No graphics card, account or API key is needed.

**1. Get the code**

```bash
git clone https://github.com/shaeve/stock-summarizer.git
cd stock-summarizer
```

**2. Make a virtual environment and turn it on**

```bash
python -m venv .venv
```

| System | Command to turn it on |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

**3. Install the packages**

```bash
pip install -r requirements.txt
```

**4. Start it**

```bash
streamlit run app.py
```

Your browser opens <http://localhost:8501>. The first briefing downloads about 2 GB of models and converts BART to a
smaller format. Later starts reuse them.

### Other ways to run it

```bash
python main.py                        # in the terminal, whole market
python main.py --topic "Reliance"     # in the terminal, one company or sector
python main.py --mock                 # in the terminal, sample articles
python scheduler.py --hours 24        # a new report every 24 hours
```

For development, run `pip install -r requirements-dev.txt` once, then:

```bash
pytest                                # the tests (no model downloads)
python benchmark.py                   # summary quality (ROUGE) against human-written summaries
python benchmark_tone.py              # tone accuracy against human labels
python train_tone.py                  # fine-tune FinBERT again (about 20 minutes)
```

## Settings

Everything works without changing anything. To change a setting, copy `.env.example` to `.env` and add lines such
as `MAX_STORIES=6`. Online, put the same names in the app's **Secrets** as `MAX_STORIES = "6"`.

| Setting | Default | What it does |
|---|---|---|
| `NUM_ARTICLES` | `30` | Articles to look through |
| `MAX_STORIES` | `12` | Stories to summarise. Lower is faster |
| `CPU_THREADS` | up to 4 | Processor threads BART uses |
| `SUMMARIZER_BACKEND` | `ctranslate2` | `torch` runs full-precision BART (needs about 4 GB of memory) |
| `SUMMARIZER_MODEL` | `facebook/bart-large-cnn` | Summary model |
| `SENTIMENT_MODEL` | `ProsusAI/finbert` | Tone model |
| `SENTIMENT_LAYERS` | the file in `model/` | The fine-tuned layers. `none` runs the original FinBERT |
| `CONVERTED_MODEL_DIR` | `~/.cache/stock_summarizer` | Where the smaller BART is kept |
| `OUTPUT_DIR` | `outputs` | Where reports are saved |
| `NEWS_API_KEY` | none | Optional [NewsAPI](https://newsapi.org/register) key, for local use only |

Never commit `.env` or `.streamlit/secrets.toml`. Both are git-ignored. Colours and fonts are in
`.streamlit/config.toml` and `ui.py`.

## Fix common problems

| Problem | What to do |
|---|---|
| PowerShell says running scripts is disabled | Use Command Prompt with `.venv\Scripts\activate.bat` instead |
| `streamlit` is not recognised | Turn the virtual environment on (step 2), then try again |
| The first briefing seems stuck | It is downloading 2 GB. Progress is shown in the terminal |
| "No recent stories found" | Use the company's common name, try its sector, or leave the box empty |
| The page shows sample articles by itself | No news source answered. Check your connection and try again |
| It runs out of memory | Close other programs and keep `SUMMARIZER_BACKEND` on `ctranslate2` |

## How it works

```
RSS feeds / GDELT / NewsAPI
  -> fetch the articles in parallel (8 threads, BeautifulSoup)
  -> filter: notices, opinion, too short, off topic, not financial, near-duplicates
  -> BART     a short summary of each article (beam search)
  -> FinBERT  positive / negative / neutral for each sentence, averaged (headline counts twice)
  -> insight  net tone, mood, tone by sector, good and bad facts, what to check
  -> checks   ROUGE against the source, figures found in the article, rewording
  -> saved as Markdown and JSON, and shown in the app
```

| File | Role |
|---|---|
| `app.py` | The Streamlit page |
| `ui.py` | Its styles, HTML pieces and charts |
| `web_helpers.py` | Safe display of web text, shared 15-minute report cache |
| `refresh.py` | Loads new code after an update without restarting the server |
| `pipeline.py` | The one end-to-end run shared by the app, terminal and scheduler |
| `fetch_news.py` | News sources and parallel article fetching |
| `preprocess.py` | Cleaning and filtering, with a count for each reason |
| `summarizer.py` | BART, as 8-bit CTranslate2 (default) or full-precision PyTorch |
| `convert_model.py` | One-time conversion of BART to 8-bit |
| `sentiment.py` | FinBERT scores for each sentence and article |
| `train_tone.py`, `model/` | Fine-tunes FinBERT, and the trained layers |
| `insight.py` | Mood, net tone, sector tone, and the "Before you decide" facts |
| `evaluation.py` | ROUGE, figure check, rewording, length |
| `benchmark.py` | Summary quality: BART against Lead-3 on CNN/DailyMail |
| `benchmark_tone.py` | Tone accuracy: FinBERT against human labels |
| `daily_summary.py`, `save_output.py` | The text report, saving, history |
| `main.py`, `scheduler.py` | Terminal command, repeated runs |
| `config.py` | Settings |
| `tests/` | Automated tests with the models replaced by stand-ins |

The [project guide](docs/PROJECT_GUIDE.md) explains all of this in depth.

## Results

Each model does a different job, so each has its own test. Both tests use answers written by people.

| Model | Job | Main result | Simple method to beat |
|---|---|---|---|
| **FinBERT, fine-tuned here** | Tone: positive, negative or neutral | **86.3% accuracy**, macro F1 0.817 | Original FinBERT: 72.5%. Always answering "neutral": 65.6% |
| **BART** | Summaries | **ROUGE-1 0.442**, ROUGE-2 0.237, ROUGE-L 0.330 | Copying the first three sentences: 0.405, 0.201, 0.269 |

Summaries don't have an "accuracy", because one article can have many good summaries. ROUGE measures how much of the
wording matches a summary written by a person, from 0 to 1.

### Tone accuracy: from 72.5% to 86.3%

Both versions were tested on the same 2,388 finance posts, already labelled bearish, bullish or neutral: the validation
split of [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment).

| | Original FinBERT | Fine-tuned (used in the app) |
|---|---|---|
| **Accuracy** (95% range) | 72.5% (70.8% to 74.3%) | **86.3%** (85.1% to 87.7%) |
| **Macro F1** | 0.668 | **0.817** |
| Good and bad news swapped | 2.9% of posts | **1.7%** |
| Right when it is over 90% sure | 85.6% | **93.0%** |

Post by post, the new version fixed 418 mistakes and made 88 new ones. The gain is 13.8 points (95% range 12.1 to 15.5).

Fine-tuned model, label by label:

| Label | Precision | Recall | F1 | Posts |
|---|---|---|---|---|
| Positive | 0.838 | 0.752 | 0.792 | 475 |
| Negative | 0.731 | 0.767 | 0.748 | 347 |
| Neutral | 0.901 | 0.919 | 0.910 | 1,566 |

*Precision*: when it gives this label, how often it is right. *Recall*: how many of the real ones it finds.
*F1*: the two combined. *Macro F1*: the average of the three F1 scores.

### How the accuracy was improved

1. **Measured first.** The original FinBERT scored 72.5%, only about 7 points more than always answering "neutral".
2. **Looked at the mistakes.** 58% were neutral posts called positive or negative. FinBERT learned from formal news
   sentences, not short posts, and it missed trading phrases such as "go long".
3. **Cleaned the training data.** 53 of the test posts were also in the training file, which would have made the score look
   better than it is. Those, near-copies and repeats were removed, leaving 8,320 posts to train on.
4. **Trained only the top 4 of FinBERT's 12 layers.** The lower 8 already understand financial English, so they stayed
   frozen and ran just once. That made training possible on a laptop without a graphics card, in about 20 minutes.
5. **Chose the version fairly.** 920 other posts were held back to pick the best of 4 rounds (the third), so the test
   posts played no part in the choice. The fourth round scored lower, a sign that it was starting to memorise.
6. **Kept it small.** Only the trained layers are stored: one 58 MB file in [`model/`](model/), laid over the original.

What this doesn't show:

* **It is not the accuracy of a whole briefing.** The posts are short and informal, while the app averages several sentences of
  a news article. No labelled set matches that. On 317 sentences from saved live reports, the two versions
  disagreed on 23%, mostly where the new one calls a plain fact neutral.
* **It still makes mistakes**, such as reading "inflation hits 3-year high" as good news. That's why the app has its own
  rules for what it quotes.

Run it yourself:

```bash
python benchmark_tone.py       # test the model in the app
python train_tone.py           # train it again
```

To test the original FinBERT, set `SENTIMENT_LAYERS` to `none` first.

### What else was improved

| Problem | Fix |
|---|---|
| BART needed 2.3 GB of memory, too much for a free host | An 8-bit version: 0.7 GB, with no measurable loss in ROUGE |
| Was BART's lead over a simple method just luck? | A paired bootstrap. The 95% range is above zero on all three scores |
| Rising inflation and funds that bet against a share were quoted as good news | Rules that skip these, with a test for each |
| Quotes were cut off or made no sense alone | Only complete sentences that stand on their own are quoted |
| One label can hide mixed news | The tone chart shows each story's lowest and highest sentence, and mixed stories get a warning |

### Summary quality (BART)

`benchmark.py` compares BART with summaries written by people, using finance-related articles from the CNN/DailyMail
test set. Lead-3, the method to beat, copies the article's first three sentences.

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
  these scores don't show how well it does on live news articles.
* ROUGE-L here is the plain sentence-agnostic version, so don't compare it directly
  with the ROUGE-L in the BART paper.

### Checks on every live briefing

Live news has no human-written summary to compare with, so the app's **Summary check** page compares each summary
with its own article:

* **Figures found in the article**: a price, percentage or count that isn't in the source is flagged, because a wrong
  number is the most harmful mistake in finance.
* **New word pairs**: how much was reworded instead of copied.
* **ROUGE against the article**: how much wording the two share. This is not a quality score.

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
* `ProsusAI/finbert`: CC BY-NC-SA 4.0 licence (non-commercial use only)
* The fine-tuned layers in `model/`: adapted from FinBERT, so the same licence. Details in [model/README.md](model/README.md)

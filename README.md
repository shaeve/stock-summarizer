# StockN

**Stock news, summarised and weighed before you decide.**

[![Tests](https://github.com/shaeve/stock-summarizer/actions/workflows/tests.yml/badge.svg)](https://github.com/shaeve/stock-summarizer/actions/workflows/tests.yml)

**[Open the live app](https://stockn.streamlit.app/)** (free hosting: if it has been
asleep, the first briefing takes a few extra minutes while the AI models load)

![StockN showing a briefing made from its sample articles](docs/screenshot.jpg)

StockN collects the latest stock-market stories, throws out the noise, writes a short summary of each one with
**BART**, and scores how positive or negative the wording is with a **RoBERTa** model fine-tuned for this project
(89.3% accuracy; the first version scored 72.0%). Then it puts the clearest good and bad facts side by side, so you
know what happened and what to research next.

> It helps with the research before a decision. It does not predict prices or tell you to buy or sell.

**Contents:** [Use it](#use-it) | [Set it up](#set-it-up-on-your-computer) | [Settings](#settings) |
[Fix common problems](#fix-common-problems) | [How it works](#how-it-works) | [Results](#results) |
[Put it online](#deploying-on-streamlit-community-cloud-free) | [Limits](#known-limitations) |
[Full report](docs/PROJECT_GUIDE.md)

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

### Or use Docker

With [Docker](https://docs.docker.com/get-started/get-docker/) you don't need Python. Get the code (step 1), then:

```bash
docker build -t stockn .
docker run -p 8501:8501 -v stockn-data:/data stockn
```

Open <http://localhost:8501>. Give Docker at least 3 GB of memory. The image takes 1.9 GB of disk space, and the models and saved reports are kept in the `stockn-data`
volume, so later starts reuse them. To change a setting, add it before the last word, such as `-e MAX_STORIES=6`.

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
python train_tone.py                  # fine-tune RoBERTa again (about 90 minutes)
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
| `SENTIMENT_MODEL` | `FacebookAI/roberta-base` | Tone model, with the fine-tuned layers from `model/`. Any other three-label tone model is used as it is |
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
| "There are recent stories ... but the news sites didn't let StockN open them" | Some sites block programs. Try again later, or leave the box empty |
| "The company news search is busy" | The free search (GDELT) limits how often it can be used. Wait a few minutes, or leave the box empty |
| The page shows sample articles by itself | No news source answered. Check your connection and try again |
| It runs out of memory | Close other programs and keep `SUMMARIZER_BACKEND` on `ctranslate2` |
| Docker says it can't connect | Start Docker Desktop, wait until it says it is running, then try again |
| Docker says port 8501 is already in use | Use `-p 8502:8501` and open <http://localhost:8502> |

## How it works

```mermaid
flowchart LR
    N["News<br/>RSS feeds, GDELT"] --> F["Fetch<br/>8 pages at a time"]
    F --> C["Filter<br/>noise and repeats"]
    C --> B["BART<br/>writes summaries"]
    C --> T["RoBERTa<br/>scores each sentence"]
    B --> K["Check figures<br/>and currencies"]
    T --> I["Mood, sectors,<br/>good and bad facts"]
    K --> R["Briefing<br/>web page, terminal, files"]
    I --> R
```

1. **Fetch** up to 30 recent stories and download their pages, with a limit on slow and huge ones.
2. **Filter** out notices, opinion, off-topic stories and repeats. Up to 12 stay.
3. **Summarise** each story with BART, and score the tone of every sentence with RoBERTa. The headline counts twice.
4. **Check** each summary's figures and currencies against its own article.
5. **Combine** the scores into a mood, a tone for each sector, and the clearest facts on both sides.

### Why it was built this way

| Decision | Main alternative | Why |
|---|---|---|
| BART for summaries | Copying the first three sentences | Higher on all three ROUGE scores |
| Fine-tuned RoBERTa for tone | Ready-made FinBERT | 89.3% against 72.0% accuracy |
| BART in 8 bits | Full-size BART | 0.7 GB instead of 2.3 GB, with the same quality |
| RSS feeds and GDELT | NewsAPI | No key, and NewsAPI's free plan doesn't allow public apps |
| Written filter rules | A trained filter | Needs no labelled data, and can say why a story was dropped |
| Quotes from both sides | A buy or sell signal | A quote can be checked. A signal would be a guess |
| One Docker image, models kept outside it | Models inside the image | About 2 GB smaller, and an update doesn't download them again |

The [project guide](docs/PROJECT_GUIDE.md) has the full report: diagrams of every part, the other options for each decision,
trade-offs, challenges, strengths and weaknesses of the models, interview questions, and
[every method with its proper name](docs/PROJECT_GUIDE.md#19-every-method-used-with-its-proper-name).

### The files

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
| `sentiment.py` | Tone scores for each sentence and article |
| `train_tone.py`, `model/` | Fine-tunes RoBERTa, and the trained layers |
| `insight.py` | Mood, net tone, sector tone, and the "Before you decide" facts |
| `evaluation.py` | ROUGE, figure and currency checks, rewording, length |
| `benchmark.py` | Summary quality: BART against Lead-3 on CNN/DailyMail |
| `benchmark_tone.py` | Tone accuracy: the model against human labels |
| `daily_summary.py`, `save_output.py` | The text report, saving, history |
| `main.py`, `scheduler.py` | Terminal command, repeated runs |
| `config.py` | Settings |
| `tests/` | 200 automated tests with the models replaced by stand-ins |
| `.github/workflows/tests.yml` | Runs the tests, and checks the Docker image, on every push |
| `Dockerfile`, `.dockerignore` | The Docker image, and which files may go into it |

## Results

Each model does a different job, so each has its own test. Both tests use answers written by people.

| Model | Job | Main result | Simple method to beat |
|---|---|---|---|
| **RoBERTa, fine-tuned here** | Tone: positive, negative or neutral | **89.3% accuracy**, macro F1 0.861 | Ready-made FinBERT: 72.0%. Always answering "neutral": 66.1% |
| **BART** | Summaries | **ROUGE-1 0.442**, ROUGE-2 0.237, ROUGE-L 0.330 | Copying the first three sentences: 0.405, 0.201, 0.269 |

Summaries don't have an "accuracy", because one article can have many good summaries. ROUGE measures how much of the
wording matches a summary written by a person, from 0 to 1.

### Tone accuracy: from 72.0% to 89.3%

All three versions were tested on the same 2,194 finance posts, already labelled bearish, bullish or neutral. They come
from the validation split of [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment),
which has 2,388 posts. The other 194 start like a post in the training file, so they are left out.

Earlier versions of this page said 89.6%. A code review found that about 60 test posts had a copy in the training data, so the
test was made stricter and all three models were scored again.

| | 1. Ready-made FinBERT | 2. FinBERT, fine-tuned | 3. RoBERTa, fine-tuned (in the app) |
|---|---|---|---|
| **Accuracy** (95% range) | 72.0% (70.2% to 73.7%) | 86.4% (85.1% to 87.8%) | **89.3%** (88.1% to 90.7%) |
| **Macro F1** | 0.661 | 0.817 | **0.861** |
| Good and bad news swapped | 2.9% of posts | 1.4% | **0.7%** |
| Right when it is over 90% sure | 85.5% | 93.1% | **96.8%** |

Compared post by post, the gain over the first version is 17.3 points (95% range 15.3 to 19.3), and over the second it is
2.9 points (1.6 to 4.2).

The model in the app, label by label:

| Label | Precision | Recall | F1 | Posts |
|---|---|---|---|---|
| Positive | 0.847 | 0.823 | 0.835 | 429 |
| Negative | 0.843 | 0.803 | 0.822 | 314 |
| Neutral | 0.917 | 0.934 | 0.925 | 1,451 |

*Precision*: when it gives this label, how often it is right. *Recall*: how many of the real ones it finds.
*F1*: the two combined. *Macro F1*: the average of the three F1 scores.

### How the accuracy was improved

1. **Measured first.** The ready-made FinBERT scored 72.0%, only about 6 points more than always answering "neutral".
2. **Looked at the mistakes.** 59% were neutral posts called positive or negative. FinBERT learned from formal news
   sentences, not short posts, and it missed trading phrases such as "go long".
3. **Cleaned the training data.** Copies of test posts in the training file would make the score look better than it is. Those I
   found were removed, along with repeats, leaving 8,320 posts to train on and 920 held back. Copies found later are left out
   of the test instead.
4. **Fine-tuned FinBERT's top 4 layers: 86.4%.** The lower layers stayed frozen and ran just once, so it took about 20
   minutes on a laptop processor.
5. **Changed the base model to RoBERTa and trained more layers: 89.3%.** RoBERTa learned from much more text than FinBERT's base model did. Its top 6
   of 12 layers were trained on the same posts, in about 90 minutes.
6. **Chose fairly.** Each time, the best round was picked on the held-back posts, never on the test posts. For RoBERTa that
   was round 2 of 5. Later rounds scored lower because it had started to memorise.
7. **Kept it small.** Only the trained layers are stored: one 86 MB file in [`model/`](model/), laid over the original.

### The fine-tuning method

**Supervised partial fine-tuning (layer freezing)** of RoBERTa-base for three-class sequence classification:

| Part | What was used |
|---|---|
| Frozen | Embeddings and the lower 6 of 12 encoder layers. Their output was computed once and reused (feature caching) |
| Trained | The top 6 layers and a new classification head: 43.1 of 124.6 million weights |
| Loss and optimiser | Cross-entropy, AdamW with weight decay 0.01 |
| Learning rates | 0.00003 for the layers, 0.0001 for the head (discriminative learning rates) |
| Schedule | Linear warm-up for 10% of the 1,300 steps, then linear decay to zero |
| Against overfitting | Frozen layers, 10% dropout, weight decay, gradient clipping at 1.0 |
| Batches | 32 posts of similar length, dynamic padding, up to 96 tokens |
| Data split | 8,320 train, 920 validation, 2,194 test. Posts that start alike stay on the same side (grouped split) |
| Choosing the round | Best validation macro F1 out of 5 epochs: epoch 2 |
| Stored as | The trained layers only, in FP16 (86 MB) |

LoRA, full fine-tuning and a hyperparameter search were not used. BART was not fine-tuned: it was reduced to 8 bits with post-training
INT8 quantisation (symmetric, per row). The [guide](docs/PROJECT_GUIDE.md#314-fine-tuning-the-exact-method-used) explains each choice.

What the accuracy doesn't show:

* **It is not the accuracy of a whole briefing.** The posts are short and informal, while the app averages several sentences of
  a news article. No labelled set matches that.
* **It still makes mistakes.** "Inflation hits 3-year high" comes out neutral, and only 46% sure. That's why the app has its own
  rules for what it quotes.

Run it yourself:

```bash
python benchmark_tone.py       # test the model in the app
python train_tone.py           # train it again
```

To test another model, set `SENTIMENT_MODEL` first, for example to `ProsusAI/finbert`.

### What else was improved

| Problem | Fix |
|---|---|
| BART needed 2.3 GB of memory, too much for a free host | An 8-bit version: 0.7 GB, with no measurable loss in ROUGE |
| Was BART's lead over a simple method just luck? | A paired bootstrap. The 95% range is above zero on all three scores |
| Rising inflation and funds that bet against a share were quoted as good news | Rules that skip these, with a test for each |
| An update could leave the live app on old code, or hold two sets of models in memory | It reloads its own code, waits for a briefing in progress, and lets go of the old models first |
| Quotes were cut off, or didn't say who they were about ("Its production fell") | Only clear, complete sentences are quoted, preferably about the headline's subject. Confusing quotes went from 22 of 84 to 4 of 77, checked by hand on 88 live stories |
| A company search could say "no news" when the search itself had failed | Separate messages for no news, a busy search and pages that can't be opened |
| Most Economic Times stories were read only as short descriptions | The article text is also taken from the page's JSON-LD: 18 of 20 stories in full, up from 8 |
| One hostile web page could freeze the app for everybody | The pattern that removes HTML tags no longer slows down on odd pages, and a test with a time limit guards it |
| Half an emoji in one article could stop the whole briefing | Broken characters are removed from every article |
| Clear bad news ("shares fell, extending losses") was sometimes left out | The rule looks at the right part of the sentence. On 88 live stories no quote was lost |
| One slow web page could hold up everybody's briefing | Each page gets at most 15 seconds and 3 MB |
| A summary could turn "$2.5 million" into "$2.5 billion" | The figure check compares the size word too |
| A summary gave a price in pounds instead of dollars | A currency check: no false alarms on 177 summaries, and it caught all 42 signs swapped on purpose |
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

The table was measured on Windows. In the Linux container the same model scored 0.449 / 0.243 / 0.333. The wording
of some summaries differs between the two systems, but the scores match within noise.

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

* **Figures found in the article**: a price, percentage or count that isn't in the source is flagged, and so is a
  changed size ("billion" for "million"), because a wrong number is the most harmful mistake in finance.
* **Currencies**: if a summary gives an article's price in another currency (BART once wrote £481.10 for $481.10), it is
  thrown away and the article's own first sentences are shown, with a note.
* **New word pairs**: how much was reworded instead of copied.
* **ROUGE against the article**: how much wording the two share. This is not a quality score.

### Automatic tests

After every push, [GitHub Actions](https://github.com/shaeve/stock-summarizer/actions) runs all 200 tests on Python 3.11 and 3.14, then builds the Docker image, runs the page's
code in it and checks that it starts. The tests use stand-ins for the models, so they check the code. The benchmarks above check the models.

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
  report about 1 minute, and memory peaked at 2.2 GB and settled at about 1.4 GB.
  The real host may be slower.
* It updates itself after each push to `main`, without waiting for the automatic tests. To check a change first, use a
  branch and a pull request.
* The app sleeps after a period without visitors, and restarts from scratch when
  someone wakes it.
* Saved reports (History) are cleared on every restart.
* One report is built at a time; other visitors wait their turn. Repeating the same
  request within 15 minutes is instant.

## Known limitations

* Articles that a publisher marks as not free to read are never used in full, only their short description.
* Full text depends on scraping, which fails on paywalled sites and sites that block programs (the headline and
  description are used instead, and the briefing says so).
* Company searches cover the last few days only, and a quiet company may have no
  results. GDELT, the backup search, is slow and refuses repeated requests.
* RSS feeds are offered for personal, non-commercial use, so check each publisher's
  terms before turning this into a commercial product.
* BART can still hallucinate. The checks catch wrong figures, sizes and currencies, not wrong names or claims.
* A few quotes still need their article to make sense, so each one names its story.
* Sector tagging and filtering are keyword-based.

## Models

* `facebook/bart-large-cnn`: MIT licence
* `FacebookAI/roberta-base`: MIT licence
* The fine-tuned layers in `model/`: made for this project from RoBERTa. Details in [model/README.md](model/README.md)

## Licence

[MIT](LICENSE): you may use, change and share this project if you keep the licence text. The news articles it reads belong to their publishers.

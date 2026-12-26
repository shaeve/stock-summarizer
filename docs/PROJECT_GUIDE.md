# StockN: The Complete Project Guide

**Live app:** <https://stockn.streamlit.app/>
**Code:** <https://github.com/shaeve/stock-summarizer>

*Updated 27 December 2026. StockN was called "AI Stock News Summariser" in the first edition.*

This guide is the full report on the project: the problem, the deep-learning ideas behind it, how every part works and connects,
what was done and why, which other options existed, what went wrong, how the results are measured, and the questions you're
likely to be asked.

| If you want | Read |
|---|---|
| A quick overview | Sections 1 and 2 |
| How everything fits together, with diagrams | Section 4 |
| Why each model was chosen, and its weak points | Section 3.13 |
| Answers for every resume bullet | Section 17.1 |
| Exactly how the tone model was fine-tuned | Section 3.14 |
| Every method and its proper name, for quick revision | Section 19 |
| How to improve it, scale it and run it in production | Section 20 |
| Decisions, other options and trade-offs | Section 8 |
| Challenges and bugs | Section 9 |
| Results and what they mean | Sections 7 and 10 |
| The story from start to finish | Section 18 |
| Interview practice and resume lines | Sections 13 and 17 |
| How to use the app | Section 15 |

---

## Table of contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [The problem it solves](#2-the-problem-it-solves)
3. [Background: the ideas you need](#3-background-the-ideas-you-need)
   - 3.1 NLP and why text is hard
   - 3.2 Extractive vs. abstractive summarisation
   - 3.3 Tokenisation
   - 3.4 Embeddings
   - 3.5 Neural networks, logits and softmax
   - 3.6 The Transformer and self-attention
   - 3.7 Encoder, decoder, encoder-decoder
   - 3.8 Pre-training, fine-tuning and transfer learning
   - 3.9 BART
   - 3.10 BERT, FinBERT and RoBERTa
   - 3.11 How text is generated: greedy and beam search
   - 3.12 Quantisation: making a model smaller
   - [3.13 The models compared: strengths, weaknesses and alternatives](#313-the-models-compared-strengths-weaknesses-and-alternatives)
   - [3.14 Fine-tuning: the exact method used](#314-fine-tuning-the-exact-method-used)
4. [Architecture: the whole pipeline](#4-architecture-the-whole-pipeline)
   - [4.1 The big picture](#41-the-big-picture)
   - [4.3 Every component: what it does and what it connects to](#43-every-component-what-it-does-and-what-it-connects-to)
   - [4.5 From click to briefing](#45-from-click-to-briefing)
   - [4.7 What happens when something fails](#47-what-happens-when-something-fails)
   - [4.8 How the tone model was made](#48-how-the-tone-model-was-made)
   - [4.10 Why this shape, and what else was possible](#410-why-this-shape-and-what-else-was-possible)
5. [File-by-file, function-by-function](#5-file-by-file-function-by-function)
6. [Following one article through the pipeline](#6-following-one-article-through-the-pipeline)
7. [Evaluation: what every number means](#7-evaluation-what-every-number-means)
8. [Engineering decisions and why](#8-engineering-decisions-and-why)
   - [8.1 The big decisions, with the other options](#81-the-big-decisions)
   - [8.3 The main trade-offs in one table](#83-the-main-trade-offs-in-one-table)
9. [Challenges faced, and bugs found and fixed](#9-challenges-faced-and-bugs-found-and-fixed)
10. [Real results](#10-real-results)
11. [Advantages, limitations and future work](#11-advantages-limitations-and-future-work)
12. [Running, testing and deploying](#12-running-testing-and-deploying)
13. [Question bank: questions you might be asked, with answers](#13-question-bank)
14. [Glossary](#14-glossary)
15. [Using the app: a guide for visitors](#15-using-the-app-a-guide-for-visitors)
16. [The design of the web page](#16-the-design-of-the-web-page)
17. [Presenting the project](#17-presenting-the-project)
    - [17.1 Every resume bullet explained](#171-every-resume-bullet-explained)
18. [The story of the project: what was done and why](#18-the-story-of-the-project-what-was-done-and-why)
19. [Every method used, with its proper name](#19-every-method-used-with-its-proper-name)
20. [Future scope: better models, more users, production](#20-future-scope-better-models-more-users-production)

---

## 1. The project in one minute

**What it is:** a system that reads today's stock-market news and gives you a short
briefing: a summary of each story, the tone of each story (positive, negative,
neutral), an overall "market mood", which sectors are getting good or bad coverage,
the clearest good and bad facts side by side, and quality checks on the summaries.

**How it works, in one line per step:**

1. **Fetch** about 30 recent market articles from news sites' RSS feeds (or NewsAPI) and
   download each full page.
2. **Filter** out junk: page boilerplate, notices, crypto, celebrity news, duplicates.
3. **Summarise** each article with **BART**, a transformer that writes new sentences.
4. **Score sentiment** of each article with **RoBERTa**, a transformer that I fine-tuned
   on finance posts (89.3% accuracy; the first version, a ready-made FinBERT, scored 72.0%).
5. **Combine** the sentiment scores into a market mood and a per-sector breakdown.
6. **Evaluate** each summary (ROUGE overlap, whether its numbers are real, how much it rewrites).
7. **Save** the report (Markdown and JSON) and show it in a **Streamlit** web app or the terminal.
   The web page goes from the big picture to the detail: Market, Sectors, then **Before you decide**
   (the clearest facts on both sides and what to check), then the stories.

**Tech stack:** Python, PyTorch, Hugging Face Transformers (BART, RoBERTa), CTranslate2,
BeautifulSoup (scraping), rouge-score (evaluation), Streamlit and Altair (web app and charts), pytest (tests),
GitHub Actions (runs the tests on every push), Docker (packaging), Streamlit Community Cloud (hosting).

**The 30-second pitch you can say out loud:**

> "I built a pipeline that turns the day's financial news into a briefing. It pulls
> articles from news feeds, scrapes the full text in parallel, filters out off-topic
> and duplicate stories with rule-based checks, then uses two transformer models:
> BART writes an abstractive summary of each article, and a RoBERTa model I fine-tuned scores the
> sentiment sentence by sentence. I aggregate its probabilities into a
> confidence-weighted market tone and a sector breakdown. Because live news has no
> reference summaries, I evaluate with ROUGE against the source plus a check that
> flags any number in a summary that isn't in the article, and I have a separate
> benchmark against human-written summaries, where BART scored ROUGE-1 0.442 versus
> 0.405 for a first-three-sentences baseline on 63 articles. To put it online for
> free I shrank BART to 8 bits, which cut its memory by about 70% with no measurable
> loss in ROUGE. It's live as a Streamlit app called StockN."

**What it is NOT:** it does not predict prices and does not give buy/sell advice. It
describes the *tone of news coverage*. Say this clearly if asked.

**How it helps with a decision:** it does the first part of the research. It tells you what happened, puts the
evidence for and against side by side, and says how far to trust this particular report. The price, the
valuation, your own risk and the decision itself stay with you.

---

## 2. The problem it solves

Hundreds of market stories are published every day. Reading them all is impossible,
and many are noise (press-release notices, opinion columns, duplicates of the same
wire story, articles that only mention "shares" in passing). An investor or analyst
wants three things quickly:

1. **What happened?** A short, accurate summary of each important story.
2. **How does the news feel?** Is coverage mostly good or bad, and for which sectors?
3. **Can I trust it?** Some way to know the summary didn't invent facts.

The project answers (1) with BART, (2) with a fine-tuned RoBERTa plus aggregation logic, and
(3) with the evaluation checks, especially the number-faithfulness check.

**Who it's for:** someone who follows the market and wants to know what happened, and what to look into next, without reading
thirty articles.

**What it had to do, and what it was not allowed to do:**

| Goal | How it shaped the project |
|---|---|
| Work for anyone, free, with no account | News sources without keys, models small enough for a free host |
| Be checkable | Links to every source, quotes instead of generated advice, figure and currency checks |
| Be explainable by a student | Written rules, one file per job, tone metrics worked out by hand in the code |
| Say what it doesn't know | Warnings, sample-data notices, a page of limits |
| **Not** predict prices or give advice | No buy or sell signal anywhere |

---

## 3. Background: the ideas you need

### 3.1 NLP and why text is hard

**Natural Language Processing (NLP)** is the field of getting computers to work with
human language. Text is hard for computers because:

- Computers work with numbers, and words are not numbers.
- Meaning depends on context: "shares" (stock) vs. "she shares a list" (verb).
- The same idea can be phrased many ways: "stock fell 2%" and "shares slipped 2 per cent".
- Finance has its own language: "beat estimates" is positive, "guidance cut" is negative,
  even though neither phrase contains an obviously emotional word.

Older NLP used hand-written rules and word counts. Modern NLP uses **deep learning**:
neural networks with many layers that learn patterns from huge amounts of text.

### 3.2 Extractive vs. abstractive summarisation

There are two ways to summarise:

| | Extractive | Abstractive |
|---|---|---|
| How | Pick the most important sentences from the original and copy them | Generate new sentences, like a human would |
| Example methods | TextRank, TF-IDF sentence scoring, "Lead-3" (first 3 sentences) | Sequence-to-sequence neural models: BART, T5, PEGASUS |
| Pros | Never invents facts; simple; fast | Shorter, more fluent, can merge ideas from several sentences |
| Cons | Can be clunky; can't compress a sentence | Can **hallucinate** (state things not in the source) |

This project uses **abstractive** summarisation with BART. Because abstractive models
can hallucinate, the project adds a **number-faithfulness check** (section 7.3).

An honest detail you should know: `bart-large-cnn` is trained on news highlights that
often reuse the article's wording, so in practice its summaries are **fairly
extractive**: in this project's runs only about 4-5% of summary bigrams were new
(section 7.4). It mostly selects and lightly rewrites, which is actually good for
factual safety.

**Lead-3** is a famous baseline: just take the first three sentences. News articles
put the most important facts first (the "inverted pyramid" style), so Lead-3 is
surprisingly strong. `benchmark.py` compares BART against it, and BART came out ahead
(section 10).

### 3.3 Tokenisation

A neural network can't read letters directly. **Tokenisation** splits text into
pieces called **tokens**, and each token gets an ID number from a fixed vocabulary.

- Splitting into whole words fails on rare words ("Fil-Med", "CoreWeave").
- Splitting into characters makes sequences too long.
- So modern models use **subword** tokenisation: common words are one token, rare
  words are split into pieces.

The two models use different subword schemes:

- **BART** uses **byte-level BPE** (Byte-Pair Encoding, same as GPT-2), vocabulary
  of about 50,000 tokens. BPE starts with single bytes and repeatedly merges the most
  frequent pair into a new token.
- **BERT/FinBERT** uses **WordPiece**, vocabulary of about 30,000. Pieces that
  continue a word start with `##`, e.g. `CoreWeave` → `core`, `##we`, `##ave`.

Rough rule: **1 token ≈ 0.75 English words**, so 1024 tokens ≈ 700-750 words.

Why tokens matter in this project:

- BART can read at most **1024 tokens**. Longer input must be **truncated**.
- RoBERTa can read at most **512 tokens**; the project uses 128 per sentence, which is plenty.
- Summary length limits (`max_length`, `min_length`) are counted in **tokens**, not words.

Special tokens: BERT adds `[CLS]` at the start and `[SEP]` at the end; BART uses
`<s>` and `</s>`. The `[CLS]` token's output is what BERT uses for classification. RoBERTa
uses `<s>` in the same way, and splits words with BPE like BART.

### 3.4 Embeddings

Each token ID is turned into a vector of numbers (for BART-large, 1024 numbers;
for BERT-base, 768). This vector is the **embedding**. The model learns embeddings
so that tokens with related meanings end up close together.

But a single fixed vector per word can't capture context ("bank" the lender vs.
river "bank"). Transformers fix this: after each layer, every token's vector is
updated using information from the other tokens, so the final vectors are
**contextual embeddings**.

Transformers also add **positional embeddings**, because attention by itself has no
sense of word order. BART and BERT both use learned position embeddings, which is
why they have a maximum length (1024 for BART, 512 for BERT): there is no
position vector beyond that.

### 3.5 Neural networks, logits and softmax

A neural network layer computes `output = activation(W · input + b)`, where `W`
(weights) and `b` (bias) are learned numbers. Stacking many layers lets the network
learn complicated functions. "Deep" learning = many layers.

For classification, the final layer outputs one raw score per class. These raw
scores are called **logits**. They can be any real number. To turn them into
probabilities we use **softmax**:

```
softmax(z_i) = e^(z_i) / Σ_j e^(z_j)
```

Worked example. Suppose the tone model outputs logits for (positive, negative, neutral):

```
logits = [2.0, -1.0, 0.5]
e^2.0 = 7.39,   e^-1.0 = 0.37,   e^0.5 = 1.65,   sum = 9.41
probs  = [7.39/9.41, 0.37/9.41, 1.65/9.41] = [0.785, 0.039, 0.175]
```

The probabilities are all positive and sum to 1. In `sentiment.py`,
`torch.softmax(logits, dim=-1)` does exactly this. The project keeps these
probabilities instead of only the winning label, which is what makes the
"confidence" and "net score" possible.

**Training vs. inference.** *Training* adjusts weights using a loss function
(cross-entropy for both BART and BERT) and an optimiser (Adam/AdamW) via
backpropagation. *Inference* just runs inputs forward through fixed weights. The app itself
only does inference. BART is used as its authors trained it. RoBERTa's top layers were **trained for this project**
(section 7.6): that's fine-tuning, a form of transfer learning (3.8).

### 3.6 The Transformer and self-attention

The **Transformer** (Vaswani et al., 2017, "Attention Is All You Need") is the
architecture behind BART, BERT, GPT and most modern NLP. Its key idea is
**self-attention**: every token looks at every other token and decides how much
each one matters for understanding it.

How it works for one token:

1. From each token's vector, the model makes three vectors with learned matrices:
   a **Query** (Q: "what am I looking for?"), a **Key** (K: "what do I contain?")
   and a **Value** (V: "what information do I pass on?").
2. The token's query is compared with every token's key using a dot product. A high
   score means "relevant to me".
3. Scores are scaled and passed through softmax to get **attention weights** that sum to 1.
4. The output is the weighted sum of all tokens' values.

As one formula:

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V
```

`√d_k` (square root of the key size) keeps the dot products from getting so large
that softmax becomes nearly one-hot, which would make gradients tiny.

Example of why this matters: in "Apple shares fell 2% after revenue **missed**
estimates", the token "fell" can attend strongly to "shares" and "missed", so its
contextual vector carries the meaning "stock price dropped because of a miss".

**Multi-head attention:** the model runs several attention operations in parallel
(16 heads in BART-large, 12 in BERT-base), each with its own Q/K/V matrices, so
different heads can learn different relationships (grammar, which number belongs
to which company, etc.). Their outputs are concatenated.

A **Transformer layer** = multi-head attention → add & normalise (residual
connection + layer normalisation) → a small feed-forward network → add & normalise.
Models stack many of these layers.

Why Transformers replaced RNNs/LSTMs: RNNs read one word at a time, so they're
slow (no parallelism) and forget long-range information. Self-attention looks at all
positions at once, trains in parallel on GPUs, and handles long-range links directly.
The cost: attention is O(n²) in sequence length, which is one reason for the 1024/512
token limits.

### 3.7 Encoder, decoder, encoder-decoder

| Type | What it does | Attention | Examples | Good for |
|---|---|---|---|---|
| **Encoder-only** | Reads the whole input and produces contextual vectors | Bidirectional: each token sees left and right | BERT, RoBERTa, FinBERT | Classification, tagging |
| **Decoder-only** | Generates text one token at a time | Causal: each token sees only earlier tokens | GPT | Free text generation |
| **Encoder-decoder** (seq2seq) | Encoder reads the input; decoder writes the output while attending to the encoder | Encoder bidirectional; decoder causal + **cross-attention** to encoder | BART, T5, PEGASUS | Summarisation, translation |

**Cross-attention** is the bridge: when the decoder writes each summary token, its
queries attend to the encoder's outputs for the article, so it can "look back" at
the article while writing.

That's why the project uses **BART (encoder-decoder) for summarising** (input text →
output text) and **RoBERTa (encoder-only) for sentiment** (input text → one label).

### 3.8 Pre-training, fine-tuning and transfer learning

Training a large model from scratch needs billions of words and lots of GPU time.
Instead:

1. **Pre-training:** train on a huge general corpus with a self-supervised task
   (no human labels needed, e.g. "fill in the masked word").
2. **Fine-tuning:** continue training on a smaller labelled dataset for one task.
3. **Transfer learning:** reuse the result. Knowledge of language from step 1
   transfers to the task in step 2.

This project starts from two published models:

- `facebook/bart-large-cnn`: BART pre-trained, then fine-tuned by its authors on **CNN/DailyMail**
  (about 287,000 news articles paired with human-written bullet-point highlights). It is used as it is.
- `FacebookAI/roberta-base`: RoBERTa, pre-trained only. It understands English but has never been taught to judge tone.

**What did this project train itself?** RoBERTa's top 6 layers and a new classifier, on 8,320 labelled finance posts. It
scores 89.3% on unseen posts. The project began with a ready-made FinBERT (72.0%), then a fine-tuned FinBERT (86.4%).
Section 7.6 tells the whole story.

**Why freeze the lower layers?** Lower layers learn general language (words, grammar) and higher layers
learn the task. With a few thousand examples, retraining everything is slow and risks **overfitting** (memorising the
examples) and **catastrophic forgetting** (losing what it knew). Freezing also saves work: the frozen part gives the
same output every time, so it runs once and the result is reused in every round.

### 3.9 BART

**BART** (Lewis et al., 2019, Facebook AI) = **B**idirectional and **A**uto-**R**egressive
**T**ransformer. It combines a BERT-like bidirectional encoder with a GPT-like
left-to-right decoder.

**How it was pre-trained (denoising autoencoder):** take normal text, corrupt it,
and train the model to reconstruct the original. Corruptions included:

- **Text infilling:** replace spans of text with a single `<mask>` token (the model
  must also figure out how many words are missing).
- **Sentence permutation:** shuffle the sentences.
- Token masking, token deletion, document rotation.

Reconstructing corrupted text teaches the model to understand the input *and*
generate fluent output, which is exactly what summarisation needs.

**BART-large in numbers:** 12 encoder layers + 12 decoder layers, hidden size 1024,
16 attention heads, about **400 million parameters**, max input **1024 tokens**.
`bart-large-cnn` reported ROUGE-1/2/L ≈ 44.2 / 21.3 / 40.9 on the CNN/DailyMail test
set in the BART paper. (Those are *their* numbers on *their* dataset, not this
project's; see section 10.)

**The model file is about 1.6 GB**, because each of the 400 million weights is a 32-bit
number (4 bytes). Free hosts give an app about 2.7 GB for everything, so the project
**quantises** BART: it stores each weight as an 8-bit integer (1 byte) plus a scale to
convert it back. Running it takes about 0.7 GB instead of 2.3 GB, and the benchmark
scores stay the same within noise (section 10). See `convert_model.py` in section 5.

### 3.10 BERT, FinBERT and RoBERTa

**BERT** (Devlin et al., 2018, Google) = **B**idirectional **E**ncoder
**R**epresentations from **T**ransformers. Encoder-only. BERT-base has 12 layers,
hidden size 768, 12 heads, about **110 million parameters**, max **512 tokens**.

Pre-training tasks:

- **Masked Language Modelling (MLM):** hide 15% of tokens; predict them from both
  sides of context.
- **Next Sentence Prediction (NSP):** given two sentences, was B really the next
  sentence after A?

For classification, a small linear layer is put on top of the `[CLS]` token's final
vector and outputs one logit per class.

**FinBERT** (`ProsusAI/finbert`, Araci 2019) is BERT adapted to finance:

1. Further pre-trained on a corpus of financial news, so it learns finance vocabulary.
2. Fine-tuned on the Financial PhraseBank for 3-class sentiment: **positive,
   negative, neutral**.

FinBERT was this project's first tone model. A finance model is a sensible start because "the company **cut** costs" is
often positive and "beat estimates" is always good, which a model trained on film reviews wouldn't know.

**RoBERTa** (`FacebookAI/roberta-base`, Liu et al. 2019) is the tone model now. It has BERT's design, about 125 million
parameters including a larger vocabulary, but better training:

1. About ten times more text (160 GB instead of 16 GB), including web pages and news.
2. New random masks each time a sentence is seen, instead of the same ones.
3. No next-sentence task, and larger batches.

**Why does it beat FinBERT here?** Both were fine-tuned on the same 8,320 posts. RoBERTa's better general English mattered
more than FinBERT's early start in finance, because the finance part could be learned from the posts. That is the likely
reason, not a proven one: the RoBERTa run also trained more layers (6 instead of 4) for one more round. What was measured is that this
setup scores 2.9 points higher.

**Important design consequence:** the model was trained on **short posts**, about a sentence each. So
the project scores each sentence separately and averages, instead of feeding a
whole article (section 5, `sentiment.py`).

### 3.11 How text is generated: greedy and beam search

The decoder generates one token at a time. At each step it outputs a probability
for every token in the vocabulary. How you choose tokens is the **decoding
strategy**:

- **Greedy:** always pick the single most likely next token. Fast, but can walk into
  a dead end: a good first word can lead to a poor sentence overall.
- **Beam search** (used here, `num_beams=4`): keep the **4 best partial summaries**
  at every step. Extend each by possible next tokens, score all the candidates by
  total log-probability, keep the best 4 again. At the end, return the best finished
  one. It explores more options than greedy, so results are usually more fluent and
  accurate.
- **Sampling** (`do_sample=True`): pick randomly according to the probabilities.
  More creative, less reliable. Not used: you want deterministic, faithful summaries.

The generation settings used in `summarizer.py`:

| Setting | Value | What it does |
|---|---|---|
| `num_beams` | 4 | Beam width (above) |
| `max_length` | 56-142 tokens (depends on input) | Hard cap on summary length |
| `min_length` | up to 30 tokens | The end-of-sequence token is blocked until this length |
| `length_penalty` | 2.0 | Beam scores are divided by `length^2.0`. Since log-probabilities are negative, this makes longer sequences score better, countering beam search's bias towards very short outputs |
| `no_repeat_ngram_size` | 3 | Never repeat the same 3-token phrase. Stops loops like "shares rose shares rose" |
| `early_stopping` | True | Stop once `num_beams` finished candidates exist |

These match the values `bart-large-cnn` was tuned with, so the model behaves as
intended.

### 3.12 Quantisation: making a model smaller

A model is a long list of numbers (its **weights**). BART has about 400 million. Normally each is stored
as a 32-bit decimal number, which takes 4 bytes:

```
400 million weights x 4 bytes = about 1.6 GB on disk (2.3 GB of memory while running)
400 million weights x 1 byte  = about 0.4 GB on disk (0.7 GB of memory while running)
```

**Quantisation** stores each weight as an 8-bit whole number from -127 to 127, plus a scale for each group
of weights that says how to turn it back into a decimal. A small example:

```
weights:            0.50   -0.25    0.10
scale:              0.50 / 127 = 0.00394
stored as 8-bit:    127    -64      25
turned back:        0.50   -0.252   0.098
```

The values come back slightly wrong. A big network usually tolerates that, because millions of tiny
errors in both directions mostly cancel out. "Usually" isn't proof, so the project measured it: the 8-bit
and full-precision models score the same on the benchmark within noise (section 10).

**Its full name** is **post-training INT8 quantisation, symmetric and per row**:

- **Post-training:** done after training, with no further learning. The alternative, *quantisation-aware training*, trains the model to expect the rounding.
- **INT8:** 8-bit whole numbers. Other choices are FP16 (half the size, tiny loss) and INT4 (smaller again, more loss).
- **Symmetric:** zero stays exactly zero, and the range is the same on both sides.
- **Per row:** each row of a weight matrix gets its own scale (127 divided by its largest value), so one large weight doesn't spoil the accuracy of the others.

Only the weights are stored in 8 bits. The numbers flowing through the model are converted on the fly while it runs.

**CTranslate2** is the engine that runs the 8-bit model. It is written in C++ for running transformers on
ordinary processors.

### 3.13 The models compared: strengths, weaknesses and alternatives

"Tested" below means it was measured in this project. The rest were compared on paper: from what their authors published, their size
and their licence. If an interviewer asks, say which is which.

#### BART (`facebook/bart-large-cnn`), the summary model

| Advantages | Disadvantages |
|---|---|
| Already trained to summarise news, so no training needed | Can invent or change details, such as turning dollars into pounds |
| Reads the whole text both ways, then writes fluent sentences | Large: about 400 million weights, 2.3 GB of memory before shrinking |
| Beats copying the first three sentences on all three ROUGE scores | Reads at most 1,024 tokens, so the end of a long article is lost |
| Gives the same summary every time (beam search, no randomness) | Mostly copies and trims: only about 4-5% new word pairs on live news |
| Free to use, even commercially (MIT) | Learned from CNN and Daily Mail, not from financial or Indian news |
| Runs on an ordinary processor in 8 bits, about 1.5 s a story on the host | Handles one article at a time, so it can't combine several stories |

| Alternative | Why it's tempting | Why BART was kept | Tested? |
|---|---|---|---|
| Lead-3 (copy three sentences) | Free, instant, never invents | Lower ROUGE and longer summaries | **Yes**: 0.405 against 0.442 |
| Full-precision BART | The original weights | Three times the memory, same scores | **Yes**: 0.445 against 0.442, within noise |
| DistilBART | Smaller and faster | A different model that would need checking again. 8 bits solved the memory problem | No |
| PEGASUS | Designed for summarising; published scores close to BART's | Larger, with no clear gain to justify it | No |
| T5 | One model for many tasks | General-purpose; the news version of BART is ready for this exact job | No |
| Longformer or LED | Reads much longer articles | News puts the main facts first, so 1,024 tokens usually cover them | No |
| A large language model | Better writing, follows instructions | Too big for a free host, or a paid service with a key. It can invent things too | No |

#### RoBERTa (`FacebookAI/roberta-base`, fine-tuned here), the tone model

| Advantages | Disadvantages |
|---|---|
| Most accurate of the three versions tested: 89.3% | Trained on short posts, while the app reads news sentences |
| Rarely swaps good and bad news: 0.7% of posts | Misses about 18% of the positive and negative posts, mostly by calling them neutral |
| Its confidence means something: 96.8% right when over 90% sure | Scores are often extreme, close to +1 or -1 |
| Small enough to score a whole briefing in seconds | Unsure when a rising number is bad news, such as inflation |
| MIT licence, for the model and the training posts | One score per sentence, not one for each company mentioned in it |
| Only the trained 86 MB is stored in the project | Works only with the exact version of RoBERTa it was trained on, so that is fixed in `config.py` |

| Alternative | Why it's tempting | Why it wasn't kept | Tested? |
|---|---|---|---|
| FinBERT, ready-made | Made for finance, no training | 72.0% on the test posts | **Yes** |
| FinBERT, fine-tuned | Knows finance before training starts | 86.4%, 2.9 points lower, and its licence is non-commercial | **Yes** |
| Word lists (VADER, Loughran-McDonald) | Tiny, and easy to explain | They count words and miss context such as "losses narrowed" | No |
| DeBERTa | Often a little more accurate than RoBERTa | Slower, and harder to train on a laptop | No |
| RoBERTa-large | More capacity | About three times the size, too much next to BART on a 2.7 GB host | No |
| A large language model | No training needed | Slow or paid, and its confidence is harder to read | No |

#### Why two models and not one

Summarising means **writing** and tone means **choosing** one of three labels. BART has a part that writes (the decoder), and RoBERTa
doesn't. RoBERTa is smaller, quick to run on many sentences at once, and gives a clear probability for each label. Two
specialists can also be tested and replaced separately. That's how the tone model was changed twice without touching the summaries.

### 3.14 Fine-tuning: the exact method used

**In one sentence:** supervised **partial fine-tuning** (also called **layer freezing**) of RoBERTa-base for three-class sequence
classification. The embeddings and the lower 6 encoder layers were frozen; the top 6 and a new classification head were trained.

#### The kinds of fine-tuning, and where this one fits

| Method | What is trained | Used here? |
|---|---|---|
| **Feature extraction** (linear probing) | Only a new classifier; the whole model is frozen | No |
| **Partial fine-tuning** (layer freezing) | The top layers and a new classifier | **Yes.** RoBERTa: top 6 of 12. FinBERT earlier: top 4 of 12 |
| **Full fine-tuning** | Every weight | No: much slower without a graphics card, and easier to overfit |
| **LoRA, adapters** (parameter-efficient fine-tuning, PEFT) | Small extra matrices; the original weights stay fixed | No |
| **QLoRA** | LoRA on top of a 4-bit model | No: it's meant for very large models |
| **Gradual unfreezing** | More layers are unlocked as training goes on | No: here the same layers stayed frozen throughout |
| **Domain-adaptive pre-training** | More "fill in the blank" training on finance text, without labels | Not by this project. FinBERT's authors did it |
| **Instruction tuning, RLHF** | Teaching a chat model to follow instructions or preferences | No: this is a classifier, not a chat model |

Partial fine-tuning also trains fewer weights than full fine-tuning, but it isn't usually called PEFT. That name normally means
methods such as LoRA and adapters.

#### The full recipe

| Setting | Value | Proper name, and why |
|---|---|---|
| Base model | `FacebookAI/roberta-base`, one fixed version | A **pre-trained checkpoint**, pinned so the result can be repeated |
| Task | One of 3 labels for each post | **Single-label multi-class sequence classification** |
| Trained | 43,120,131 of 124,647,939 weights (34.6%) | **Partial fine-tuning** |
| New part | Dropout, 768 to 768 with tanh, dropout, 768 to 3: 592,899 weights | A **classification head** on the `<s>` token, **randomly initialised** |
| Data | 8,320 posts to train, 920 to validate, 2,194 to test | A **hold-out split**, not cross-validation |
| How it was split | Posts with the same first six words stay on the same side | A **grouped split**, which prevents leakage |
| Input | The post as written, links and tickers included, cut at 96 tokens | **Truncation.** The middle post has 25 tokens, and only one was cut |
| Padding | To the longest post in each batch | **Dynamic padding** with an **attention mask** |
| Batching | 32 posts of similar length | **Mini-batches** with **length bucketing** |
| Loss | Cross-entropy | The usual loss for choosing one of several classes |
| Optimiser | AdamW | Adam with **decoupled weight decay** |
| Learning rates | 0.00003 for the layers, 0.0001 for the head | **Discriminative learning rates**: the head starts from nothing, so it takes bigger steps |
| Schedule | Rises for the first 10% of steps (130 of 1,300), then falls in a straight line to zero | **Linear warm-up and linear decay** |
| Weight decay | 0.01 | **Regularisation**: discourages very large weights |
| Dropout | 10%, in the trained part only | **Regularisation**: switches off random connections so the model can't lean on a few |
| Gradient clipping | Total size limited to 1.0 | **Gradient norm clipping**: one odd batch can't cause a huge step |
| Length | 5 rounds of 260 steps | 5 **epochs** |
| Which round is kept | The one with the best held-back macro F1: round 2 | **Best-checkpoint selection** |
| Saved as | Only the trained part, in 16-bit numbers: 86 MB | **Half precision (FP16)**, turned back to 32-bit when loaded |
| Hardware | A laptop processor, about 90 minutes | No graphics card, and 32-bit training (no mixed precision) |

**What one training step does:**

1. Take 32 posts. Their output from the frozen layers has already been worked out.
2. **Forward pass:** run them through the top 6 layers and the head, which gives 3 logits for each post.
3. **Loss:** cross-entropy compares the logits with the human labels.
4. **Backpropagation:** work out how each of the 43 million weights should change to lower the loss.
5. **Clip** the gradients, let **AdamW** update the weights, move the learning rate along its **schedule**, and set the gradients back to zero.

**The trick that made a laptop enough: feature caching.** A frozen layer gives the same output every time. So the lower 6 layers ran
once for each post, with dropout off, and their output was kept in memory in half precision. Only the top half ran in every
round. Before training, the code checks that the two halves together give the same answer as the whole model.

**Why keep the best round and not simply the last?** Training loss kept falling (0.543 to 0.047) while the held-back macro F1 peaked at 0.892 in
round 2. This is close to **early stopping**, but not identical: early stopping would have ended the training, while here all five rounds
ran and the best one was kept.

**The earlier FinBERT attempt** used the same method with slightly different settings: the top 4 layers plus FinBERT's own pooler and classifier, 4 rounds, and
one learning rate of 0.00003 for everything, because its classifier was already trained.

#### What wasn't done, so you don't claim it

| Not done | What to say |
|---|---|
| Hyperparameter search | The settings are common starting values for BERT-size models, not the result of a grid search |
| K-fold cross-validation | One held-back set was used, because each run took about 90 minutes |
| Several random seeds | One seed (0). The bootstrap covers luck in the test posts, not luck in training |
| Class weights or oversampling | 64.7% of the training posts are neutral. Macro F1 was used to pick the round, so that small classes counted equally |
| Data augmentation | Only the original posts were used |
| Fine-tuning BART | It is used as its authors trained it, then quantised |
| Fine-tuning for whole articles | The training texts are short posts |

---

## 4. Architecture: the whole pipeline

### 4.1 The big picture

StockN has three groups of parts. The first runs every time somebody asks for a briefing. The second runs on a developer's
laptop, to train and test the models. The third is the hosting.

```mermaid
flowchart LR
    subgraph OUT["Outside services"]
        RSS["RSS feeds<br/>5 news sites"]
        GD["GDELT<br/>news index"]
        HF["Hugging Face<br/>BART and RoBERTa"]
    end
    subgraph APP["StockN, running on one server"]
        FE["Fetch"] --> FI["Filter"]
        FI --> SU["Summarise<br/>BART"]
        FI --> TO["Score tone<br/>RoBERTa"]
        SU --> CH["Check summaries"]
        TO --> IN["Work out mood,<br/>sectors and facts"]
        CH --> RE["One report"]
        IN --> RE
    end
    subgraph SEE["Where the report appears"]
        WEB["Web page"]
        CLI["Terminal"]
        FILES["Saved files"]
    end
    RSS --> FE
    GD --> FE
    HF -. "first start only" .-> SU
    HF -. "first start only" .-> TO
    RE --> WEB
    RE --> CLI
    RE --> FILES
```

**The key idea:** there is exactly **one pipeline** (`pipeline.py`). The web page, the terminal command and the scheduler all
call it, so they can never disagree. Before the rebuild, `app.py` had its own copy of the model
code, so a fix in one place could be missed in the other.

### 4.2 The pipeline in detail

```
                    ┌──────────────────────────────┐
                    │ RSS feeds → GDELT (topics)    │  no key needed
                    │ or NewsAPI if a key is set    │  "<company> AND (stock OR ...)"
                    └──────────────┬───────────────┘
                                   │ up to 30 article records (title, url, source, snippet)
                                   ▼
                    ┌──────────────────────────────┐
  fetch_news.py     │ Parallel scraping, 8 threads │  BeautifulSoup: drop nav/footer/scripts,
                    │ fallback: title+description  │  keep <p> > 60 chars (else JSON-LD), cap 4000 chars
                    └──────────────┬───────────────┘
                                   │ list of article dicts
                                   ▼
                    ┌──────────────────────────────┐
  preprocess.py     │ clean → strip boilerplate     │
                    │ → junk/notice → too short     │  each rejection counted in filter_stats
                    │ → off-topic → not financial   │
                    │ → near-duplicates (Jaccard)   │
                    └──────────────┬───────────────┘
                                   │ ~8-12 clean market articles
                    ┌──────────────┴───────────────┐
                    ▼                              ▼
  summarizer.py  BART-large-CNN               RoBERTa          sentiment.py
                 beam search, 1 summary       per-sentence probs, headline ×2,
                 per article (+ fallback)     averaged → label, confidence, score
                    │                              │
                    │                              ▼
                    │                        insight.py: mood, net tone,
                    │                        sector tone, top stories
                    ▼                              │
  evaluation.py  ROUGE vs source, number           │
                 faithfulness, novel bigrams,      │
                 compression                       │
                    └──────────────┬───────────────┘
                                   ▼
  pipeline.py           one report dict (everything above + timings)
                                   │
            ┌──────────────────────┼─────────────────────────┐
            ▼                      ▼                         ▼
   daily_summary.py        save_output.py               app.py (Streamlit)
   Markdown briefing       outputs/<time>.md + .json    tabs: Briefing, Summary check,
            │                      │                    Left out, Past reports, How to use
            ▼                      ▼
   main.py (CLI)           scheduler.py (repeats main.py)      ui.py: styles, pieces, charts
```

BART and RoBERTa don't talk to each other. Both read the same cleaned article. The tone is worked out from the article, never
from the summary, so a bad summary can't change the mood. The diagram shows them side by side because neither needs the other.
In the code they run one after the other, because running both at once would need more processor power and memory than the
free host has.

### 4.3 Every component: what it does and what it connects to

**Used in every briefing**

| Component | Its job | Gets | Gives | Talks to |
|---|---|---|---|---|
| `app.py` | The web page: form, progress bar, five tabs | The visitor's request | A finished page | `pipeline`, `ui`, `web_helpers`, `save_output` |
| `ui.py` | Styles, HTML pieces, charts | Report data | HTML and charts | `insight` (story order), `web_helpers` (safe links) |
| `web_helpers.py` | Safe display, 15-minute report store, the lock | Text, links, reports | Safe text, stored reports | Used by `app` and `ui` |
| `refresh.py` | Loads new code after an update | File times and sizes | Clean modules, freed memory | Called first by `app` |
| `main.py` | The terminal command | Options such as `--topic` | A printed report | `pipeline`, `save_output` |
| `scheduler.py` | Repeats the terminal command | Hours, number of runs | A report each time | `main` |
| `pipeline.py` | Runs the stages in order, times them | Topic and limits | One report dict | All the stages below |
| `fetch_news.py` | Finds stories, downloads the pages | Topic | Article dicts | RSS, GDELT, NewsAPI, news sites |
| `preprocess.py` | Cleans, filters, removes repeats | Raw articles | Clean articles, count for each reason | Used by `pipeline`, `fetch_news`, `summarizer`, `sentiment` |
| `summarizer.py` | One summary for each article | Clean text | Summary and how it was made | BART, `evaluation` (currency check) |
| `convert_model.py` | Shrinks BART to 8 bits, once | Original BART | 8-bit BART on disk | Started by `summarizer` as a separate process |
| `sentiment.py` | Tone of each sentence and article | Clean articles | Label, confidence, score, quotable sentences | RoBERTa, `model/` |
| `insight.py` | Mood, sectors, good and bad facts, warnings | Tone scores | The insight part of the report | Used by `pipeline`, `app`, `ui`, `daily_summary` |
| `evaluation.py` | ROUGE, figure and currency checks | Article and summary | Scores and flags | Used by `pipeline`, `summarizer`, `benchmark` |
| `daily_summary.py` | Turns the report into text | Report dict | Markdown | `insight` |
| `save_output.py` | Saves reports, reads old ones | Report, Markdown | `.md` and `.json` files | The disk |
| `config.py` | Every setting in one place | `.env` or environment | Values | Read by almost everything |

**Used only in development**

| Component | Its job |
|---|---|
| `train_tone.py` | Cleans the training posts, fine-tunes RoBERTa, saves the trained layers to `model/` |
| `benchmark_tone.py` | Measures tone accuracy on 2,194 posts labelled by people |
| `benchmark.py` | Measures BART against human-written summaries and Lead-3 |
| `tests/` | 200 automated tests, with the big models replaced by stand-ins |
| `.github/workflows/tests.yml` | Tells GitHub to run those tests, and to build and start the Docker image, on every push |
| `Dockerfile`, `.dockerignore` | The recipe for the Docker image, and the list of files allowed into it |

### 4.4 How the files depend on each other

An arrow means "uses".

```mermaid
flowchart TD
    app["app.py"] --> pipeline
    app --> ui["ui.py"]
    app --> web["web_helpers.py"]
    app --> refresh["refresh.py"]
    scheduler["scheduler.py"] --> main["main.py"]
    main --> pipeline["pipeline.py"]
    app --> output["daily_summary.py<br/>save_output.py"]
    main --> output
    ui --> insight
    ui --> web
    output --> insight
    pipeline --> fetch["fetch_news.py"]
    pipeline --> pre["preprocess.py"]
    pipeline --> summ["summarizer.py"]
    pipeline --> sent["sentiment.py"]
    pipeline --> insight["insight.py"]
    pipeline --> evalu["evaluation.py"]
    fetch --> pre
    summ --> pre
    summ --> evalu
    sent --> pre
    sent --> insight
```

`config.py` is left out, because nearly every file reads it. Two things to notice:

- **The arrows only go one way.** No file depends on something that depends on it, so each can be understood and tested alone.
- **The pipeline knows nothing about the web page.** It only reports progress through a function it is given. That's why
  the same code runs in a terminal.

### 4.5 From click to briefing

```mermaid
sequenceDiagram
    actor V as Visitor
    participant A as app.py
    participant S as Report store
    participant P as pipeline.py
    participant N as News sites
    participant M as BART and RoBERTa
    V->>A: "Nvidia", Get the briefing
    A->>A: Load the models (first time only)
    A->>S: Is there a report under 15 minutes old?
    alt Yes
        S-->>A: Saved report
    else No
        A->>S: Take the lock (one report at a time)
        A->>P: run_pipeline("Nvidia")
        P->>N: Read the feeds, then download pages, 8 at a time
        N-->>P: Up to 30 articles
        P->>P: Filter, keep up to 12
        P->>M: Summarise each article
        M-->>P: Summaries
        P->>M: Score every sentence
        M-->>P: Tone
        P->>P: Check the summaries, work out the mood
        P-->>A: Report
        A->>S: Keep it for 15 minutes
    end
    A-->>V: The briefing
```

The app looks in the store **twice**: before waiting for the lock, and again after getting it. Someone else may have built
the same report during the wait, and then there's no need to build it again.

### 4.6 How an article grows

Each article is one Python dict. It keeps its headline and link all the way, which is why every summary can link to its source.

```mermaid
flowchart LR
    A["<b>Fetched</b><br/>title, source, url,<br/>published_at, text,<br/>scraped, mock, via"]
    B["<b>Summarised</b><br/>+ summary<br/>+ summary_method"]
    C["<b>Scored</b><br/>+ sentiment<br/>+ sectors"]
    D["<b>Checked</b><br/>+ eval"]
    A --> B --> C --> D
```

### 4.7 What happens when something fails

A public app meets every kind of failure sooner or later. Each one has a planned answer, so one problem doesn't take down the page.

| What fails | What StockN does | What the reader sees |
|---|---|---|
| One news feed | Skips it and uses the others | Nothing unusual |
| A page can't be downloaded, is very slow or huge, or has a paywall | Uses the headline and short description | A warning under "Check these yourself" |
| GDELT says "too many requests", refuses, or doesn't answer | Waits 8 seconds, then 12, then gives up | A message that the search was busy and stories may be missing |
| Every source, for a whole-market briefing | Uses the 10 sample articles | A clear message that these are samples |
| Every source, for a company search | Shows nothing | A message. Tesla news for a Reliance search would mislead |
| Stories are found, but no page can be opened | Shows nothing | A message that stories exist but couldn't be opened |
| The briefing can't be saved (a full disk) | Shows it anyway, and writes the reason to the log | Nothing unusual |
| BART crashes or writes nothing | Uses the article's first two sentences | A note |
| BART changes a currency | Drops the summary, uses the article's first two sentences | A note |
| BART writes a figure that isn't in the article, or changes million to billion | Keeps the summary, flags the figure | A warning |
| The trained layers don't fit the model | Stops with an error, because the scores would be random | "Please try again" |
| Anything else | Writes the reason to the server log | "The report could not be built" |

The pattern: **carry on when the result is still honest, say so when it's weaker, and stop when it would be wrong.**

### 4.8 How the tone model was made

This happens on a laptop, before the app runs. The app only uses the result.

```mermaid
flowchart TD
    T["Training file<br/>9,543 posts"] --> C["Remove repeats, test posts<br/>and near-copies"]
    X["Test file<br/>2,388 posts"] -. "used to find copies" .-> C
    X --> U["Leave out 194 that start<br/>like a training post"]
    C --> K["9,240 posts"]
    K --> TR["8,320 to train on"]
    K --> HO["920 held back"]
    R["RoBERTa-base<br/>lower 6 layers frozen"] --> F["Train the top 6 layers<br/>and a classifier, 5 rounds"]
    TR --> F
    F --> P["Pick the best round"]
    HO --> P
    P --> S["Save the trained part<br/>86 MB file in model/"]
    S --> E["Test once: 89.3%"]
    U -- "2,194 posts" --> E
    S --> APP["Used by the app"]
```

The test file touches training in only one place: to find copies that must be **removed**. The model never learns from it, and
it isn't used to pick the best round.

### 4.9 How it is deployed

```mermaid
flowchart LR
    DEV["Laptop<br/>code, tests, training"] -- "git push" --> GH["GitHub<br/>main branch"]
    GH -- "noticed automatically" --> ST["Streamlit Community Cloud<br/>about 2.7 GB of memory"]
    GH -- "every push" --> CI["GitHub Actions<br/>200 tests, Docker check"]
    CI -- "pass or fail" --> DEV
    HF["Hugging Face"] -- "about 2 GB, first start" --> ST
    ST --> V["Visitors<br/>stockn.streamlit.app"]
```

On its first start the server installs the packages, downloads the models and shrinks BART to 8 bits. After that everything stays
in memory until the app goes to sleep. There is no database, no paid service and no secret key.

**Two things happen on a push, side by side.** Streamlit updates the live app, and GitHub Actions runs the tests. They don't wait for each other, so a
failed test sends a warning but doesn't stop the update. To check first, push to another branch and open a pull request: the tests run there,
and the live app only changes after the merge.

The **Docker image** is a second way to run the same app, on any computer or server with Docker. The live app doesn't use it, because Streamlit's free host
installs the packages itself from `requirements.txt`.

### 4.10 Why this shape, and what else was possible

| Shape | Good | Bad | Decision |
|---|---|---|---|
| **One program, one pipeline** | Simple, free to host, easy to test | Everything shares one machine | **Chosen.** Right for one developer and a few visitors |
| Separate services for fetching, models and page | Each can grow or fail alone | More to build, run and pay for | Too heavy for this size |
| A queue with background workers | Handles many visitors at once | Needs a queue, a worker and a database | The next step if it became popular |
| A scheduled job that prepares one briefing each morning | Instant for visitors | No company searches, and news gets old | Partly there: `scheduler.py` does it locally |
| Sending articles to a paid AI service | Small server, strong models | Costs money for each use, needs a secret key, and gives less control | Rejected: the aim was to run and improve the models myself |

---

## 5. File-by-file, function-by-function

### `config.py`: all settings in one place

Every tunable value lives here, and most can be overridden by environment variables
(or a `.env` file, loaded by `python-dotenv`).

| Setting | Default | Why |
|---|---|---|
| `SUMMARIZER_MODEL` | `facebook/bart-large-cnn` | Any BART-style checkpoint |
| `SUMMARIZER_BACKEND` | `ctranslate2` | 8-bit BART; `torch` runs the full-precision one |
| `CPU_THREADS` | up to 4 | Processor threads BART may use |
| `MAX_STORIES` | 12 | Stories summarised per report; sets the run time |
| `MAX_AGE_DAYS` | 4 | Ignore RSS stories older than this |
| `SENTIMENT_MODEL` | `FacebookAI/roberta-base` | With this project's fine-tuned layers |
| `DEFAULT_NUM_ARTICLES` | 30 | Fetch more than needed, since filtering removes many |
| `SCRAPE_TIMEOUT_S` | 6 | Don't wait forever for a slow site |
| `SCRAPE_WORKERS` | 8 | Number of parallel download threads |
| `MAX_ARTICLE_CHARS` | 4000 | ≈ 700 words ≈ BART's 1024-token window |
| `SUMMARY_MAX_TOKENS` / `MIN` | 142 / 30 | BART-CNN's tuned range |
| `NUM_BEAMS` | 4 | Beam search width |
| `SENTIMENT_MAX_SENTENCES` | 10 | The tone model reads the headline + first 10 sentences |
| `OUTPUT_DIR` | `outputs` | Where reports are saved |

`get_api_key()` finds the NewsAPI key: first from Streamlit secrets (only if
Streamlit is already running, checked with `"streamlit" in sys.modules` so the CLI
doesn't import Streamlit), then from the `NEWS_API_KEY` environment variable. It
ignores the placeholder value `your_newsapi_key_here`. **The key is never written
in the code.** (It used to be; see section 9.)

### `fetch_news.py`: getting the news

**Three live sources, tried in order** by `get_news_articles`:

1. **NewsAPI**, only if a key is configured. Its free plan allows development only, not a
   deployed app, so the public version must run without a key.
2. **RSS feeds** (`RSS_FEEDS`: CNBC, The Economic Times, Mint, BusinessLine, BBC). RSS is
   an XML list of a site's newest stories, published for programs to read. No key, quick,
   and already about business, so fewer junk stories get in than with a keyword search.
3. **GDELT**, a free index of world news, used to top up company searches.

**`parse_feed`** reads the XML, cleans the text, converts dates to UTC and drops stories
older than 4 days. **`fetch_rss_items`** takes one story from each feed in turn, so no
site dominates, and removes repeats. For a topic it also reads `TOPIC_FEEDS` and keeps
stories that mention the topic. `_mentions` matches whole words, and a name typed with a
capital must appear with one, so "Reliance" doesn't match "reliance on imports". Ordinary words such as oil, banks and
inflation (`EVERYDAY_WORDS`) are the exception, because phones write "Oil" while most articles write "oil". If no feed can be
read at all, it raises `SearchBusy`.

**`fetch_gdelt_items`** allows for GDELT's limit of one request every 5 seconds: when it
answers "429 Too Many Requests", the code waits 8 seconds, then 12, then gives up. If GDELT refuses, doesn't answer or sends
anything other than results, it raises `SearchBusy`, so the page can tell "the search didn't work" from "there is no news".

**`clean_topic`** removes quotes and symbols from what a visitor types, so the text can't
change the meaning of the search query. The pipeline does this once, so the search, the title and the history all use the
same words. Symbols alone, such as "???", count as no topic.

**`BASE_QUERY`** is a NewsAPI search string:
`("stock market" OR stocks OR shares OR earnings OR IPO OR NYSE OR NASDAQ OR Sensex OR Nifty OR "Federal Reserve" OR "S&P 500" OR "crude oil")`.

**`build_query(topic)`**: with a topic (e.g. "Reliance") it returns
`"Reliance" AND (stock OR shares OR earnings OR market OR revenue)`. The quotes force
the exact name and the `AND (...)` keeps results about the market, not e.g. a
Reliance sports sponsorship.

**`fetch_real_news(api_key, num_articles, topic)`**:

1. Calls `https://newsapi.org/v2/everything` with `language=en`,
   `sortBy=publishedAt` (newest first), `pageSize` (max 100). The key goes in a header and not in the address, because error
   messages repeat the address.
2. If NewsAPI's JSON `status` isn't `"ok"`, prints its message and returns `[]`.
3. **Scrapes all article URLs in parallel** with `ThreadPoolExecutor(max_workers=8)`
   and `pool.map(fetch_full_article, urls)`. `map` returns results in the same
   order as the input, so each body lines up with its item.
4. For each item: skips `"[Removed]"` placeholders; uses the scraped body if
   there is one, otherwise falls back to `title + description + content` from
   NewsAPI; keeps it if longer than 100 characters.
5. Returns dicts with `title, source, url, published_at, text, scraped, mock, via`.

Steps 3 to 5 are in **`scrape_items`**, which every source shares. If a page gives no article, or
only "subscribe" text, the feed's own summary is used instead.

Why scrape at all? NewsAPI's free plan cuts `content` to about 200 characters and
adds `[+1234 chars]`. That's not enough to summarise.

**`fetch_full_article(url)`**: downloads one page and extracts the article text:

1. `requests.get` with a browser-like `User-Agent` (some sites block the default
   Python one) and a 6-second timeout. That timeout only limits each wait for data, so `_download` also stops after
   15 seconds or 3 MB in total. Otherwise one page that trickles in could hold up everybody's briefing.
2. Non-200 response, or something that isn't a web page (a PDF, for example) → `""`.
3. If the server didn't declare a charset, use `apparent_encoding` (guessed from
   the bytes). Otherwise `requests` assumes ISO-8859-1 and you get garbage like `â€™`
   instead of `'`.
4. Parse with BeautifulSoup; **delete** `script, style, nav, footer, header, aside,
   form` tags (menus, ads, sign-up forms).
5. Prefer the `<article>` element, else `<main>`, else the whole page.
6. Take every `<p>` paragraph, keep those longer than 60 characters (short ones are
   usually captions, bylines, "Share this").
   First, though, `_not_free` checks the page's own description (`_page_parts`). If the publisher marks the page as **not free to read**, nothing is
   taken from it, even if the server sends the whole text, and the feed's short description is used.
7. If that gives fewer than 60 useful words (`_enough`), look in the page's **JSON-LD** (`_body_from_data`). That is a description
   of the page that sites publish for programs, and its `articleBody` field often holds the whole article. The Economic Times
   needs this. Paragraphs, headings and links are often joined without a space there
   ("limited impactBank of Japan"), so they are separated first.
8. Return the text capped at 4000 characters, or `""` if there still isn't enough (the site probably blocked the download or has a
   paywall).
9. Any exception → `""` (never crash the whole run because one site failed).

**`MOCK_ARTICLES`**: 10 realistic sample articles (Tesla, Fed, Nvidia, HDFC, oil,
Sensex, Apple, SEBI IPO, gold, Asian markets) with titles. Used when you pass
`--mock` or when no live source answers. Lets you demo without internet.

**`get_news_articles(num_articles, topic, use_mock)`**: the entry point. Tries the
live sources above. If a **market-wide** request finds nothing it falls back to the
samples (the app says so). If a **company** search finds nothing it returns an empty list:
showing Tesla to someone who asked for Reliance would mislead them. Returns copies of the
samples (`dict(a)`) so the pipeline can add
fields without changing the originals.

### `preprocess.py`: cleaning and filtering

This is the rule-based "data quality" layer. **Garbage in, garbage out:** if a
celebrity story gets through, the tone model will happily score it and distort the market
mood. Filtering is as important as the models.

**Keyword lists:**

| List | Effect | Examples |
|---|---|---|
| `BOILERPLATE_PHRASES` | Remove just **that sentence** (whole words, so "mark**et prime**d" is safe) | "cookie", "subscribe now", "privacy policy", "all rights reserved" |
| `JUNK_PHRASES` | Reject the **whole article** | "annual general meeting", "op-ed", "will host a conference call", "commemorative coin" |
| `STRONG_FINANCIAL_KEYWORDS` | Evidence it's market news | stock, share, ipo, nasdaq, sensex, earnings, dividend, federal reserve, merger... |
| `HARD_BLOCKERS` | **One** match rejects | bitcoin, ethereum, crypto, nft, f-35... |
| `SOFT_BLOCKERS` | **Two different** matches reject | celebrity, movie, cricket, recipe, hotel, wedding... |

Why soft blockers need two: a real market story might mention one ("the hotel chain's
shares rose"), but two lifestyle words together signal a lifestyle story.

**`_compile(words)`**: builds one regular expression that matches any of the words
**as whole words**, optionally with a plural `s`/`es`:

```
(?<![a-z0-9])(?:word1|word2|...)(?:s|es)?(?![a-z0-9])
```

- `(?<![a-z0-9])` is a **negative lookbehind**: the character before the match must
  not be a letter or digit, i.e. the match starts at a word boundary.
- `(?![a-z0-9])` is a **negative lookahead**: the match must end at a word boundary.
- Words are sorted longest first so "stock market" is tried before "stock".
- `re.escape` makes characters like `&` in "s&p" literal.

This replaced plain substring checks (`"eth" in text`), which were a serious bug
(section 9).

**`clean_text(text)`**:

1. `html.unescape`: turns `S&amp;P` into `S&P`, `&#39;` into `'`.
2. Removes NewsAPI's `[+1234 chars]` marker.
3. Collapses all whitespace (newlines, tabs, double spaces) into single spaces.
4. Caps at 4000 characters.

**`split_sentences(text)`**: splits after `.`, `!` or `?` when followed by
whitespace and then a capital letter, digit or quote mark (straight or curly). It also splits after a full stop
inside closing quote marks. That rule avoids splitting
"3.5%" (no space after the dot) and most mid-sentence dots. Simple but good enough;
it's used by boilerplate stripping, quality checks, sentiment and the Lead-N
fallback.

**`strip_boilerplate(text)`**: drops sentences containing a boilerplate phrase and
keeps the rest. Before, one cookie-banner sentence rejected an entire good article.

**`is_junk(text)`**: true if any junk phrase appears (substring is fine here: they're
long, specific phrases).

**`is_quality_article(text)`**: at least **35 words** and **2 sentences**. Filters
fragments and headline-only items.

**`has_negative_content(text)`**: true if any hard blocker matches, or two
**different** soft blockers match. "Hotel" and "hotels" count as one.

**`_singular(w, words)` and `financial_keyword_hits(text)`**: count **distinct** market
keywords, treating "share" and "shares" as one. Without this, a book list that said
"shares a list" and "share picks" scored 2 and passed.

**`is_financial_news(text, title)`**: the relevance rule:

```
body_hits = distinct keywords in (title + text)
keep if body_hits >= 2 AND (title has >= 1 keyword OR body_hits >= 4)
```

In words: real market news either **says so in the headline**, or is **dense** with
market terms. If no title is given, the first sentence is used as the headline.
This was tuned on a live run where a rapper's bail story passed the old "any 2
keywords" rule thanks to "bond" (bail bond) and "earnings".

**Near-duplicate removal: `_shingles`, `jaccard`, `deduplicate`.** The same Reuters
story often appears on five sites with small edits.

- A **shingle** is a sequence of 3 consecutive words. `_shingles` takes the first
  80 words (lower-cased, punctuation removed) and returns the set of all 3-word
  shingles.
- **Jaccard similarity** of two sets = size of intersection / size of union. 1 =
  identical, 0 = nothing in common.
- `deduplicate` keeps an article only if its Jaccard similarity with **every**
  already-kept article is below **0.5**. First one wins.

Worked example: "Tesla shares rose 8% today" vs. "Tesla shares rose 9% today".
Shingles A = {tesla shares rose, shares rose 8, rose 8 today};
B = {tesla shares rose, shares rose 9, rose 9 today}. Intersection = 1, union = 5,
Jaccard = 0.2. On real 80-word openings, syndicated copies typically score well
above 0.5 and different stories well below it.

Why shingles and not single words? Two different stories about the Fed share many
single words ("fed", "rates", "inflation"), but rarely the same 3-word sequences.

**`filter_articles(articles)`**: runs everything in this order and returns
`(kept_articles, stats)`:

1. `clean_text` → `strip_boilerplate`
2. `is_junk` (on headline + text) → reason `junk`
3. `is_quality_article` (on text) → reason `too_short`
4. `has_negative_content` (on headline + text) → reason `off_topic`
5. `is_financial_news(text, title)` → reason `not_financial`
6. `deduplicate` → reason `duplicate`

`stats` counts each reason, e.g.
`{"fetched": 30, "junk": 1, "too_short": 0, "off_topic": 3, "not_financial": 14, "duplicate": 0, "kept": 12}`.
The app's **Left out** tab charts it. Cheap checks run before expensive ones, and
dedup runs last so it only compares articles that survived.

`preprocess_articles(articles)` is a backward-compatible wrapper that returns only
the list.

### `summarizer.py`: BART summaries

**`load_summarizer()`** decorated with `@lru_cache(maxsize=1)`:

- Loads the tokenizer (`AutoTokenizer`) and model (`AutoModelForSeq2SeqLM`) from
  Hugging Face (downloaded once, then cached on disk in `~/.cache/huggingface`).
- Uses the GPU if `torch.cuda.is_available()`, else CPU.
- Calls `model.eval()`: switches off training-only behaviour like dropout, so
  outputs are deterministic.
- `lru_cache` means the first call loads the model and every later call returns the
  same object instantly. **Loading happens on first use, not at import**, so
  `import summarizer` is cheap (tests and the app import it freely).

`Auto*` classes read the model's config and pick the right architecture, so
switching to DistilBART needs no code change.

**Two backends run the same BART model.** `TorchBart` is the original through Hugging Face
`generate`. `CTranslate2Bart` (the default) runs the 8-bit copy in CTranslate2, an engine
written in C++ for running transformers on ordinary processors. Both have one method,
`generate(text)`, so the rest of the code doesn't care which is used. One detail matters:
BART was trained to start every summary with the token `<s>`, so CTranslate2 is told to
start with it (`target_prefix`). Without it, a test summary came out as "drinking poison
of poison".

**`convert_model.py`** makes the 8-bit copy once, the first time the app starts. It runs
as a **separate process** because converting needs the full model in memory for a moment,
and ending the process gives all of that memory back. It writes to a temporary folder and
renames it at the end, so a crash can't leave a half-finished model.

**`summarize_article(text)`** returns `(summary, method)`:

1. **Tokenise** with `max_length=1024, truncation=True`. This is exact token-level
   truncation at BART's limit (the old code guessed with word counts).
2. `n_tokens` = input length in tokens.
3. **Length budget:**
   `max_len = max(56, min(142, int(n_tokens * 0.75)))` and
   `min_len = min(30, n_tokens // 3)`.
   Long articles get up to 142 tokens; short ones get proportionally less, but
   never under 56. The earlier formula (`n_tokens // 2`) was too tight for short
   articles and cut summaries mid-sentence.
4. `torch.no_grad()`: no gradient bookkeeping during inference, so it uses less
   memory and runs faster.
5. `model.generate(...)` with the beam-search settings from section 3.11.
6. `tokenizer.decode(..., skip_special_tokens=True)` turns token IDs back into text.
7. **`trim_to_sentence`**: if the summary doesn't end with `.`, `!`, `?` or a
   quote, it was cut by the length limit, so drop the unfinished last sentence (if
   there's more than one).
8. If anything fails, or the summary is empty, **fall back** to
   `lead_sentences(text)`, the first 2 sentences, and report
   `method="lead-2 fallback"`. The UI shows a note when that happens.
9. If the summary gives a price in the wrong currency (`wrong_currencies` in `evaluation.py`), it isn't used
   either. The method is then `lead-2 (currency)`, with its own note.

**`summarize_articles(texts, progress)`** returns **one result per input, in
order**, and reports progress for the app's progress bar. "One per input" is
deliberate: the old version skipped failures, which misaligned summaries with
their articles (section 9).

### `sentiment.py`: tone scores

**`load_sentiment_model()`**: same lazy, cached loading pattern, with
`AutoModelForSequenceClassification`. It also reads `model.config.id2label`
(here: 0 → negative, 1 → positive, 2 → neutral; FinBERT uses another order) so labels are never
hard-coded by index.

**`add_trained_layers(model, path)`** lays the fine-tuned layers from `model/roberta_top_layers.safetensors` over the
original RoBERTa. It refuses a file that doesn't fit or has no classifier, because then the answers would be random.
`TONE_REVISION` in `config.py` fixes the exact version of the original, because the new layers only work with the lower
layers they were trained on.

**`score_sentences(sentences, batch_size=16)`**:

- Processes sentences in **batches of 16**: one forward pass handles 16 sentences,
  much faster than one at a time.
- `padding=True` pads shorter sentences in a batch to the same length (an
  attention mask tells the model to ignore the padding); `truncation=True,
  max_length=128` caps very long "sentences".
- `softmax` over the logits → a dict of probabilities per sentence.

**`aggregate(prob_rows, weights)`** combines sentence probabilities into one
article result using a **weighted average**:

```
P(class) = Σ (weight_i × P_i(class)) / Σ weight_i
label      = class with the highest averaged probability
confidence = that highest probability
score      = P(positive) − P(negative)        # net tone, from −1 to +1
low, high  = the lowest and highest score of any single sentence
```

`low` and `high` are what the web page draws as the thin line of each **tone candle** (section 16). They show
when an average hides disagreement: a story can average +0.2 and still contain a strongly negative sentence.

With no sentences it returns NEUTRAL with score 0.

**`analyze_all_sentiments(articles)`**:

1. For each article: take the first 10 sentences, plus the **headline with weight 2**
   (sentences weight 1). The headline is written to convey the story's main point.
2. **Flatten** all sentences from all articles into one list, and remember for each
   article where its sentences start, how many there are and their weights (`plan`).
3. Score the whole list in batches (efficient), then slice the results back per article.
4. Aggregate each slice.
5. Keep each article's most positive and most negative quotable sentence (`best` and `worst`), chosen by `_clearest`.
   "Before you decide" quotes these.

**Why sentence-level instead of the whole article?**

- The model was trained on short posts, so short texts are where it's most accurate.
- BERT's 512-token limit would cut long articles anyway.
- Averaging probabilities shows **how strongly** and **how consistently** an article
  leans. An article with one negative sentence among nine neutral ones comes out
  mildly negative, not fully negative.

Worked example (illustrative numbers). Headline (weight 2) has P(pos) = 0.90,
P(neg) = 0.02; two body sentences (weight 1 each) have P(pos) = 0.10 and 0.30,
P(neg) = 0.05 and 0.10. Total weight = 4.

```
P(pos) = (2×0.90 + 0.10 + 0.30) / 4 = 0.55
P(neg) = (2×0.02 + 0.05 + 0.10) / 4 = 0.0475
P(neu) = 1 − 0.55 − 0.0475 = 0.4025
label = POSITIVE, confidence = 0.55, score = 0.55 − 0.0475 ≈ +0.50
```

### `insight.py`: from article scores to market mood

**`SECTOR_KEYWORDS`** maps 7 sectors to keywords: Technology, Banking & Finance,
Energy & Commodities, Auto & EV, Macro & Policy, Pharma & Health, Consumer & Retail.
`detect_sectors(text)` returns every sector whose keywords appear as whole words
(an article can belong to several). Whole-word matching matters: "ai" must not match
"ch**ai**rman".

**`_mood(score, n_pos, n_neg, total)`**: the mean net score decides the mood:

| Condition (checked in this order) | Mood |
|---|---|
| mean score ≥ +0.25 | positive |
| mean score ≤ −0.25 | negative |
| min(#positive, #negative) / total ≥ 0.3 | **mixed** (strong stories on both sides) |
| mean score ≥ +0.08 | cautiously positive |
| mean score ≤ −0.08 | cautiously negative |
| otherwise | neutral |

The "mixed" rule exists because an average can hide disagreement: 3 strongly
positive and 3 strongly negative stories average to about 0, but "neutral" would
be the wrong description.

**Why average the scores instead of counting labels?** The original version counted
labels, so a 51%-positive article counted the same as a 99%-positive one. Using
`P(pos) − P(neg)` weights each story by the model's confidence.

**`generate_market_insight(articles, sentiments)`** returns:

- `counts` of POSITIVE/NEGATIVE/NEUTRAL, `score` (mean net tone), `mood`
- `sectors`: for each sector, number of articles and mean score, sorted by number of
  articles then strength
- `text`: the mood sentence, plus "Coverage of X is upbeat" / "Y coverage is weaker"
  for sectors with **at least 2 articles** and **|score| ≥ 0.2** (so one article
  can't define a sector)
- `top_positive` / `top_negative`: headlines of the most extreme stories, only if
  beyond ±0.2
- `disclaimer`: "not a forecast or financial advice"

`format_insight(ins)` renders this as plain text for the report.

**`before_you_decide(articles, sectors)`** turns the scores into something you can use:

- **Good news / bad news:** each story offers its most positive and most negative sentence. A sentence counts only if
  its score is at least +0.5 or at most -0.5. The three clearest are shown on each side,
  at most one per story, so a single article can't fill a side.
- **Quoted, not rewritten.** The sentences come straight from the articles, not from BART, so there is nothing
  for a model to make up.
- **Only sentences that make sense alone** (`quotable` in `sentiment.py`): 7 to 45 words, not cut off, not a repeat of the
  headline, and clear to somebody who hasn't read the sentence before. These are skipped, and the next-best is used:

  | Skipped | Example |
  |---|---|
  | Openings that point back | "Its production fell", "Likewise, ...", "The move comes as ..." |
  | A company or share without a name | "The company's revenue rose 20%", "Shares rose 5% on Thursday". Kept: "Tesla's profit rose as the company sold more cars" |
  | A rating that doesn't say for which share | "Elara has a buy rating and a target price of 560" |
  | Half of a quotation, or page furniture | "Key Takeaways - ..." |
  | Funds that bet against a share | Their gains are bad news for it |

- **About the story's own subject** (`_clearest`): a sentence that shares a word with the headline is preferred, if its score is
  within 0.25 of the strongest one and still at least 0.5. Words found in most headlines, such as "shares", don't count (`_topic_words`).
- **A guard for "up is bad" measures.** In a live test, the first model (FinBERT) called rising inflation good news. A sentence about
  inflation, unemployment, layoffs or bad loans is now left out of the good side if it says they rose, and out
  of the bad side if it says they fell (`_likely_misread`). It looks at the part of the sentence that contains the bad thing, so "Stocks fell as inflation rose" is
  still bad news. "Losses" has its own rule, because a share that "extends its losses" is falling, while a company that
  "narrows its losses" is improving. The guard only affects which sentences are quoted. The tone scores still
  contain the mistake, and other misreadings are possible, so the box tells readers to open the story.
- **Check these yourself**, worked out by rules:

| Warning | Rule |
|---|---|
| Contains both good and bad news | Lowest sentence at most -0.5 **and** highest at least +0.5 |
| Uncertain label | Confidence under 50% |
| Summary figure not in the article | The number check found one |
| Could only be read as a short description | The full page couldn't be fetched |
| Rests on a single story | A sector with only one article |
| Not covered here: price, valuation, risk | Always shown |

`ranked(articles)` puts the strongest tone first. A story's place in that order is its number in the chart, the
facts, the story list and the text report.

### `evaluation.py`: measuring summary quality

Explained in depth in section 7. The functions:

- `_scorer`: one `RougeScorer` for ROUGE-1, ROUGE-2, ROUGE-L with **Porter
  stemming** (so "markets"/"market" and "falling"/"fall" match; irregular forms like
  "rose"/"rising" don't), created once at import.
- `evaluate_summary(original, summary)`: ROUGE of a summary against its source.
- `extract_numbers(text)`: finds numbers with the regex `\d[\d,]*(?:\.\d+)?` and
  normalises them: remove commas (`480,000` → `480000`), drop a trailing dot, drop
  trailing zeros after a decimal point (`2.50` → `2.5`).
- `number_faithfulness(original, summary)`: share of the summary's numbers supported by
  the source. `None` if the summary has no numbers.
- `unsupported_numbers(original, summary)`: the summary numbers not in the source, or there with another size
  (shown as a warning in the app).
- `sizes(text)` and `wrong_sizes(original, summary)`: the size word after each number (million, billion, crore), and the
  numbers whose size changed. `2.5mn`, `2.5M` and `2.5 million` count as the same.
- `wrong_currencies(original, summary)`: amounts whose number is in the source, but only with another currency. `money()`
  finds the amounts and treats different spellings as one currency (`Rs 500`, `₹500` and `500 rupees`). If the article gives
  no currency, there's nothing to compare, so nothing is flagged.
- `novel_bigram_ratio(original, summary)`: share of the summary's word pairs that
  don't occur in the source.
- `evaluate_all(originals, summaries)`: all metrics per article, averages (ignoring
  `None`), and `flagged` = how many summaries have an unsupported number.

### `pipeline.py`: the one end-to-end run

**`run_pipeline(num_articles, topic, use_mock, articles, progress, max_stories)`**:

1. **Clean the topic**, then **fetch** (fetching is skipped if `articles` is passed in, which the tests do with sample data).
2. **Filter** → `clean, stats`, then keep the first `max_stories`. Build the `report` skeleton. If nothing is left,
   return early with an empty report.
3. **Summarise** each clean article (progress fraction goes from 0.2 to 0.8).
4. **Sentiment** for all clean articles.
5. **Evaluate** each summary against its own article.
6. **Attach** results to each article dict with one `zip` over aligned lists:
   `summary, summary_method, sentiment, sectors, eval`.
7. **Insight** from the articles and sentiments.
8. Record **timings** (`time.perf_counter`) for fetch, summarise, sentiment and total.

`progress(stage, fraction)` is an optional callback. The CLI doesn't pass one; the
app passes one that updates its progress bar. This keeps the pipeline free of any
UI code.

The **report dict**:

```python
{
  "generated_at": "2026-12-03T02:20:16",
  "topic": "",                      # or e.g. "Nvidia"
  "data_source": "RSS feeds",       # or "RSS feeds + GDELT", "NewsAPI", "Sample data"
  "models": {"summarizer": "...", "sentiment": "..."},
  "filter_stats": {...},
  "articles": [ {title, source, url, published_at, text, scraped, mock, via,
                 summary, summary_method, sentiment, sectors, eval}, ... ],
  "insight": {...},
  "evaluation": {"avg": {...}, "flagged": 0},
  "timings": {"fetch_s": ..., "summarize_s": ..., "sentiment_s": ..., "total_s": ...}
}
```

### `daily_summary.py`: the Markdown briefing

`generate_daily_summary(report)` writes a readable report: a title with date and
topic, the source and article count, the market-mood block, "Before you decide", one section per story
(headline, source, date, sentiment with confidence, summary, link), and a "Summary
quality" section. If no articles survived, it says so instead.

### `save_output.py`: saving and history

- **`_output_dir()`**: tries `outputs/`, then a folder in the system temp directory.
  It tests each by actually writing a small temporary file, because "the folder
  exists" doesn't mean "I can write to it" (Streamlit Cloud's file system is
  read-only except for temp). The old check, `os.path.exists("/tmp")`, was always
  true on Linux and Mac, so local runs there never saved to `outputs/`.
- **`save_report(report, markdown)`**: writes `YYYY-MM-DD_HHMMSS.md` and `.json`.
  The timestamp includes the time so several runs per day don't overwrite each other.
- **`load_history(limit)`**: reads past `.json` files, newest first, and returns
  small rows (time, topic, source, article count, mood, score) for the Past reports tab.
  Unreadable files are skipped.
- `save_summary(text)`: the old plain-text save, kept so older code still works.

### `main.py`: command-line interface

Uses `argparse`:

```
python main.py                      # market-wide, live news
python main.py --topic "Reliance"   # one company or sector
python main.py --num 50             # request more articles
python main.py --mock               # sample articles
python main.py --no-save            # don't write to outputs/
```

It runs the pipeline, prints the Markdown report and timings, and saves if any
articles were analysed. `sys.stdout.reconfigure(encoding="utf-8")` stops the
output from crashing on characters like "₹" on Windows, also when it goes to a file, so it runs before anything is printed. `main(argv)` accepts
an argument list so `scheduler.py` can call it directly.

### `scheduler.py`: repeated runs

`run_daily(interval_hours, runs, topic)` loops: run `main`, sleep, repeat. Each run
is wrapped in `try/except` with `traceback.print_exc()`, so one failure (site down,
network error) is logged and the scheduler keeps going. `--runs N` stops after N
runs, handy for a demo: `python scheduler.py --hours 0.02 --runs 2`.

For real use, the docstring recommends the OS scheduler (Windows Task Scheduler or
cron) running `python main.py`, because a Python `sleep` loop dies if the machine
restarts or the process crashes.

### `app.py`: the Streamlit web app

**How Streamlit works:** you write a normal Python script. Every time the user
interacts (clicks, types), Streamlit **reruns the whole script from top to bottom**.
That's simple, but it means expensive work must be cached and results must be kept
somewhere that survives reruns.

**Caching:**

- `@st.cache_resource` on `load_models()`: for objects that should exist **once per
  server process** and be shared (models, database connections). BART and RoBERTa
  load once, not on every click.
- **`ReportStore`** (in `web_helpers.py`, also held in `cache_resource`): finished reports,
  keyed by the settings and shared by all visitors for 15 minutes, so repeating a request
  is instant. A briefing that may have missed stories, because a search was busy, isn't kept.
- **`one_at_a_time()`** (in `refresh.py`) is a **lock**: only one report is built at a time, because two
  BART runs at once would overload a small host. Other visitors see "Waiting for another
  report to finish". If the app is updated while they wait, their request starts again on the new code by itself.

**`st.session_state`** keeps the last report across reruns. Without it, changing the
sentiment filter (which triggers a rerun) would make the report vanish.

**Layout**, from top to bottom:

- **Request form:** one box for a company or sector, an **Options** menu (articles to look through, 10-60; stories to
  summarise, 3-20; a sample briefing) and a button. It is an `st.form`, so moving a slider doesn't rerun the
  page, and pressing Enter in the box sends the request.
- **Progress bar** driven by the pipeline's `progress` callback.
- **Briefing:** a title with what it's about and when it was made (in UTC); the market's mood, the sector table and the tone chart side by side; then **Before you decide**; then
  every story with its number, clickable headline, summary, tone, confidence, source, date and sectors, and a
  warning if a figure isn't in the source. Buttons filter by tone; the numbers don't change when you filter, so
  they always match the chart. Downloads are at the end (`.md` and `.json`).
- **Summary check:** each measurement with a plain explanation, a table for every story, and the run times.
- **Left out:** how many articles were dropped, and why.
- **Past reports:** a table of earlier reports, and a line chart of net tone. The chart uses whole-market
  live reports only: joining an Nvidia report and a market report with a line would show a trend that
  doesn't exist.
- **How to use:** the visitor guide. It is always there, even before the first report.

`app.py` has one function for each of these (`show_controls`, `show_briefing`, `show_quality`,
`show_filtered`, `show_history`, `show_guide`), so the end of the file reads like a table of contents.

**Made safe for public visitors** (`web_helpers.py`):

- `html.escape` is applied to every headline, summary and source name before it goes into the page's HTML, so a
  headline containing `<script>` is shown as text instead of running. A test checks this.
- `md_safe` escapes Markdown symbols in article text. Without it, "$116 ... $250" is
  drawn as a maths formula, and a headline could plant its own link.
- `safe_url` allows only `http` and `https` links.
- `public_report` and `excerpt` show a short extract and a link instead of republishing
  whole articles, which belong to their publishers.
- If a report fails, visitors see a short message and the details go to the server log. The previous briefing is removed, so
  Nvidia's news can't be mistaken for Tesla's. If only saving fails, the briefing is still shown.

### `ui.py`: how the page looks

Turns data into HTML and charts. It never fetches or calculates news, so it can be tested without a browser.

| Function | What it makes |
|---|---|
| `CSS` | All the styles, including the phone layout |
| `masthead`, `heading` | The name at the top and the section headings |
| `market`, `sectors` | The first two columns of the briefing |
| `decide` | The "Before you decide" box |
| `story` | One story entry |
| `steps`, `bullets`, `table` | The how-to steps, tips and explanation tables |
| `candle_rows` | Prepares the chart's rows |
| `tone_candles`, `filter_bars`, `trend` | The three charts, made with Altair |

Fonts and base colours are in `.streamlit/config.toml`, which Streamlit reads when it starts.

### `benchmark.py`: reference-based evaluation

Live news has no "correct" summary, so the app can't compute standard ROUGE. This
script can:

1. Streams the **CNN/DailyMail 3.0.0 test set** with the `datasets` library
   (`streaming=True`, so it doesn't download the whole dataset).
2. Keeps finance-related articles: at least 3 distinct market keywords in the
   first 3000 characters.
3. For each article, makes a BART summary and a **Lead-3** baseline.
4. Computes ROUGE of each against the **human-written highlights** (the reference).
5. Counts the summaries that BART didn't write itself (the fallback), so they can't pass as BART's.
6. Works out BART's average lead over Lead-3 with a 95% range (`bootstrap_range`).
7. Prints everything and saves it to `outputs/benchmark.json`.

If BART scores above Lead-3, the neural model adds value over the trivial baseline.
It does: see section 10 for the scores. Run it with `pip install datasets` then
`python benchmark.py`. Only 63 test articles pass the keyword rule, so a larger `--n` adds
nothing, and a smaller one gives different scores.

### `benchmark_tone.py`: tone accuracy

Downloads 2,388 finance posts labelled by people, leaves out the 194 that start like a post in the training file (`unseen()`), asks
the model for a label for each of the other 2,194, and compares the two. `normalise()` removes links, tickers and punctuation, and
`start_of()` takes the first six words, so copies are found even if they were edited a little.
`report()` works out accuracy, precision, recall, F1 and the confusion matrix, written by hand instead of using a
library, so you can explain each one. `accuracy_range()` adds a 95% bootstrap range. Results are in section 7.6.

### `refresh.py`: updating without a restart

Streamlit reads `app.py` on every visit but only watches the other files while someone has the page open. After one
update the live app ran a new `app.py` with an old `config.py` and showed an error. `forget_old_modules()` compares the
files' times and sizes with the ones it last loaded and, if they changed, drops the old modules so the new
ones load.

`release_models()` empties the caches that hold the old models. A rehearsal showed why it matters: without it, both the old
and new models stayed in memory, and use rose from 3.5 to 6.2 GB on a Windows laptop. With it, use fell to 1.1 GB before
the new ones loaded, then settled at 3.7 GB.

`one_at_a_time()` is the lock that lets one report be built at a time. It's stored in Python's own `sys` module, so an update can't
replace it. An update now **waits for the report in progress**; section 9.2, story 18, explains why. `must_wait()` tells the page to show
a short message meanwhile.

`give_back_memory()` returns freed memory to the system after each report and each update. Linux programs often keep freed memory for
later, but a host still counts it as used.

### `train_tone.py`: fine-tuning RoBERTa

- `clean_split()` removes repeats and anything resembling a test post, then holds a tenth back.
- `TopLayers` cuts the model in two. The frozen bottom runs once per post; the top is trained. Before training it checks
  that the two halves together give exactly the original model's answers.
- `batches()` groups posts of similar length, so little time is wasted on padding.
- `save_top_layers()` writes only the trained part.

### `tests/`: automated tests (pytest)

200 tests, under a minute, no model downloads or internet needed:

- `test_preprocess.py`: whole-word matching (the "whether"/"transport" cases), crypto
  still blocked, the 2-keyword rule, live false positives (bail story, book list)
  rejected while a keyword-dense CFO story is kept, HTML entity cleaning, boilerplate
  stripping, near-duplicate removal, and filter stats adding up.
- `test_insight_eval.py`: positive and mixed moods, empty input, sector whole-word
  matching ("chairman" ≠ AI), "Before you decide" (both sides shown, weak sentences left out, headlines never
  quoted, no quotes that need the sentence before them, warnings), probability aggregation, number extraction and
  faithfulness, and evaluation alignment.
- `test_currency.py`: swapped currency signs are caught, correct amounts in many spellings are left alone, and the
  reader gets the article's own sentences instead.
- `test_pipeline.py`: the whole pipeline end-to-end with **stubbed models**
  (`monkeypatch` replaces BART and RoBERTa with fake functions), checking that every
  article gets a title, summary and sentiment and that the report renders.
- `test_fetch.py`: RSS parsing, mixing and de-duplicating feeds, company-name matching,
  GDELT's wait-and-retry, and which source or fallback is used when. A small web site on the test computer sends an endless page
  and a huge one, to check that both are given up.
- `test_app.py`: runs the real Streamlit page without a browser: sample report, the how-to guide, the tone
  filter, live news down, unknown company, a crash showing a friendly message, a full disk, and no old briefing left after a failure.
- `test_ui.py`: web text can't inject HTML or a `javascript:` link, warnings appear, the candles are ranked
  and keep their sentence range, and no file in the main folder contains an emoji.
- `test_web_helpers.py`: escaping, link checks, excerpts, and the report cache expiring.
- `test_refresh.py`: changed code is loaded again, old models are let go, nothing else is touched, and an update waits for
  a report in progress.
- `test_train_tone.py`: no test post, repeat or lookalike gets into the training data, and none is scored in the test.
- `test_trained_layers.py`: the new layers replace only their part, and a wrong file is refused.
- `test_benchmark_tone.py`: accuracy, precision, recall and F1 checked against an example worked out by hand.
- `test_benchmark.py`: the bootstrap range (clear lead, no lead, repeatable) and win counts.

`conftest.py` adds the project folder to Python's import path so tests can
`import preprocess` etc.

**Where they run:** on the laptop with `pytest`, and on GitHub's Linux machines after every push, with Python 3.11 and 3.14 (the oldest and newest versions the
project supports).

Why stub the models in tests? Tests should be fast and test **your logic**
(filtering, alignment, aggregation), not Hugging Face's models. The real models were
checked with full runs (section 10).

### Small helpers and remaining settings

These are short, but listed so that no part of the code is a surprise.

| Name | File | What it does |
|---|---|---|
| `fetch_free_news` | `fetch_news.py` | Runs the keyless route: RSS first, GDELT to top up a company search |
| `_enough`, `_body_from_data` | `fetch_news.py` | Is there enough text to be an article; the article text from a page's JSON-LD |
| `_page_parts`, `_not_free` | `fetch_news.py` | The JSON-LD items about the page itself; whether the publisher marks it as not free |
| `_whole` | `fetch_news.py` | Removes broken characters, such as half an emoji, that would crash the tone model |
| `_download_feed`, `_plain` | `fetch_news.py` | Download one feed safely; strip HTML from its text |
| `_as_article` | `preprocess.py` | Lets the filter accept plain text as well as article dicts |
| `_generation_limits` | `summarizer.py` | The length budget for a summary |
| `_load_torch` | `summarizer.py` | Loads full-precision BART, for the optional PyTorch back end |
| `analyze_sentiment` | `sentiment.py` | Scores a single text |
| `report_store` | `app.py` | Keeps one shared `ReportStore` for all visitors |
| `_fmt` | `daily_summary.py` | Formats a score, or "n/a" |
| `_dot`, `_finish` | `ui.py` | The coloured square beside a label; the shared look of the charts |
| `load_samples` | both benchmarks | Loads the test texts and their human answers |
| `score_all`, `mean_scores` | `benchmark.py` | ROUGE for each article; the averages |
| `normalise`, `start_of` | `benchmark_tone.py` | A post without links, tickers and punctuation; its first six words. Used to find near-copies and to group the split |
| `load_posts` | `benchmark_tone.py` | Reads one file of labelled posts |
| `EVERYDAY_WORDS` | `fetch_news.py` | Topics that are ordinary words, so capitals don't matter |

| Setting | Value | What it does |
|---|---|---|
| `TONE_BASE` | `FacebookAI/roberta-base` | The model that was fine-tuned |
| `TONE_LAYERS` | the file in `model/` | Where the trained layers are |
| `TONE_LABELS` | negative, positive, neutral | The label order used in training. A wrong order would swap good and bad |
| `CONVERTED_MODEL_DIR` | `~/.cache/stock_summarizer` | Where the 8-bit BART is kept |
| `SUMMARY_MIN_TOKENS` | 30 | Shortest summary, in tokens |
| `SCRAPE_DEADLINE_S` | 15 | Longest time for one web page, in seconds |
| `MAX_PAGE_BYTES` | 3,000,000 | Largest web page that is read |

### Other files

| File | Purpose |
|---|---|
| `requirements.txt` | Runtime packages. Links Linux hosts to the small CPU-only PyTorch, not the multi-GB GPU one |
| `requirements-dev.txt` | Adds `pytest` and `datasets` (for tests and benchmark) |
| `Dockerfile` | Builds the image: Python 3.14, the packages, the code, a user without admin rights, a health check, and one folder (`/data`) for models and reports |
| `.dockerignore` | Leaves everything out of the image except the files the app needs, so `.env`, `secrets.toml` and copies of them stay out |
| `.github/workflows/tests.yml` | The automatic checks: two test jobs (Python 3.11 and 3.14) and one Docker job |
| `.env.example` | Template for `.env` (optional NewsAPI key and settings) |
| `.gitignore` | Keeps `.env`, `secrets.toml`, `outputs/`, `.venv/`, caches out of git |
| `.streamlit/config.toml` | Theme: dark colours and the font |
| `.streamlit/secrets.toml` | Optional NewsAPI key for local Streamlit runs (git-ignored) |
| `README.md` | What it is, setup guide, settings, fixes, results, deployment |
| `howto.txt` | The shortest version of the README |

---

## 6. Following one article through the pipeline

Take the sample Tesla article.

**1. Fetched** (sample data, so no scraping):

```
title: "Tesla shares jump after record deliveries"
text:  "Tesla shares rose 8% after record quarterly deliveries of 480,000 units beat
        analyst expectations. Investor confidence surged as the EV maker posted strong
        revenue and profit margins for Q4. Analysts said the delivery numbers eased
        concerns about slowing demand in China and Europe."
```

**2. Filtered:**

- `clean_text`: nothing to unescape; whitespace already clean.
- `strip_boilerplate`: no boilerplate sentences.
- `is_junk`: no junk phrases → pass.
- `is_quality_article`: 43 words, 3 sentences → pass (needs ≥ 35 and ≥ 2).
- `has_negative_content`: no crypto, at most one soft word → pass.
- `is_financial_news`: the title contains "shares" (→ "share"); the body adds
  quarterly, analyst, investor, revenue, profit... → pass.
- `deduplicate`: no other article overlaps → kept.

**3. Summarised by BART:**

```
"Tesla shares rose 8% after record quarterly deliveries of 480,000 units. Analysts
 said the delivery numbers eased concerns about slowing demand in China and Europe."
```

Notice it dropped the middle sentence and shortened the first: compression with
light rewriting.

**4. Sentiment:** the headline (weight 2) and 3 sentences go through the tone model; the
averaged result was **POSITIVE, 99% confidence**. (The first model, FinBERT, gave 69%.)

**5. Sectors:** "tesla", "ev", "deliveries" → **Auto & EV**.

**6. Evaluation:** numbers in the summary {8, 480000} are both in the source →
faithfulness 100%, nothing flagged.

**7. Insight:** this article contributes its net score to the overall mean and to the
Auto & EV sector score.

**8. Output:** appears as a card in the app and a "### 1. Tesla shares jump..."
section in the Markdown report.

---

## 7. Evaluation: what every number means

### 7.1 ROUGE

**ROUGE** (Recall-Oriented Understudy for Gisting Evaluation, Lin 2004) is the
standard summarisation metric. It counts overlapping words between a generated
summary and a **reference** summary.

- **ROUGE-1:** overlap of single words (unigrams). Measures content coverage.
- **ROUGE-2:** overlap of word pairs (bigrams). Rewards getting phrases right, so
  it's stricter.
- **ROUGE-L:** based on the **Longest Common Subsequence** (LCS), the longest
  sequence of words appearing in both in the same order, not necessarily
  adjacent. Rewards sentence-level structure.

Each comes as **precision**, **recall** and **F-measure**:

```
precision = overlap / words in the generated summary   (how much of what I wrote is right)
recall    = overlap / words in the reference           (how much of the reference I covered)
F1        = 2 × P × R / (P + R)                        (balance of both)
```

The project reports the **F-measure**.

Worked example (ROUGE-1):

```
reference: "tesla shares rose 8% on record deliveries"      (7 words)
generated: "tesla shares jumped 8% after record deliveries" (7 words)
overlap:   tesla, shares, 8, record, deliveries = 5
P = 5/7 = 0.714,  R = 5/7 = 0.714,  F1 = 0.714
```

(The scorer lower-cases, drops punctuation like "%", and stems words, so "markets"
and "market" would match. "rose" and "jumped" don't: ROUGE has no idea they mean
the same thing, which is its main weakness.)

ROUGE-2 for the same pair: reference bigrams {tesla shares, shares rose, rose 8,
8 on, on record, record deliveries}; generated {tesla shares, shares jumped,
jumped 8, 8 after, after record, record deliveries}; overlap = 2 → 2/6 = 0.333.

### 7.2 The key subtlety: "ROUGE against the source"

ROUGE needs a **reference summary written by a human**. Live news doesn't have one.
So inside the app, each summary is compared with **its own source article**. This
is a different measurement:

- **Precision** is high (most summary words come from the article).
- **Recall** is low (a short summary can't contain most of the article's words).
- So the F-measure mostly reflects **how long the summary is relative to the
  article**, and how much it copies.

That's why sample articles (short, around 50 words) gave ROUGE-1 ≈ 0.79 while live
articles (long, scraped) gave ≈ 0.41. That isn't BART getting worse; the summaries
are just a smaller fraction of longer articles.

**How to say this in an interview:** "Live news has no reference summaries, so the
app reports ROUGE against the source as a sanity check and labels it that way. For
the real, reference-based score, I wrote `benchmark.py`, which evaluates on the
CNN/DailyMail test set against human highlights. BART scored 0.442 / 0.237 / 0.330
on ROUGE-1/2/L, against 0.405 / 0.201 / 0.269 for the Lead-3 baseline." This shows you
understand the metric, which is a strong signal.

### 7.3 Number faithfulness (hallucination check)

**Hallucination** = the model states something not supported by the source. In
financial news, the most damaging hallucination is a **wrong number**: "shares rose
18%" instead of "8%".

The check: extract all numbers from the summary and from the source, normalise
them, and compute

```
faithfulness = |numbers in summary ∩ numbers in source| / |numbers in summary|
```

Examples, from the tests:

```
source:  "Tesla delivered 480,000 cars and shares rose 8% to $250.50."
summary: "Tesla delivered 480,000 cars; shares rose 8%."  → {480000, 8} ⊆ source → 1.0
summary: "Shares rose 12%."                              → {12} not in source → 0.0, flags "12"
summary: "Shares rose."                                  → no numbers → None (n/a)
```

The size counts too: "$2.5 billion" is flagged if the article only says "$2.5 million". If the article leaves the size out somewhere,
as in "between 2.5 and 3 billion", the check gives the summary the benefit of the doubt.

Limits: it only checks numbers, not names or claims ("Apple" vs. "Google" wouldn't
be caught), and a number that appears elsewhere in the article could be misused in
the wrong context. More thorough factual-consistency methods exist (NLI-based or
question-answering-based checkers); see future work.

**Currency check:** a figure can be right and still mislead, as when $481.10 becomes £481.10. So the currency is compared too.
A wrong figure only gets a warning, but a summary with a wrong currency is replaced.

### 7.4 Novel bigrams (abstractiveness)

```
novel_bigrams = |summary bigrams not in source| / |summary bigrams|
```

0% = pure copy-and-paste; higher = more rewriting. This project measured about
4-5%, i.e. BART-CNN mostly selects and trims sentences. That's typical for this
model: the CNN/DailyMail highlights it learned from are themselves close to the
article text.

### 7.5 Compression

```
compression = words in summary / words in source
```

65% on the short samples, about 30% on live articles. Lower means more condensed.

### 7.6 Sentiment evaluation

`benchmark_tone.py` compares the model's label with a human label on 2,194 short finance posts. They come from the validation split of
`zeroshot/twitter-financial-news-sentiment` (MIT licence), which has 2,388. The other 194 start with the same six words as a post in the
training file, once links, tickers and punctuation are removed, so they are left out. All three versions are scored on the same posts.

**Why this differs from the 89.6% I first published:** a code review found about 60 test posts with a copy in the training data (section 9.2, story 20).
Leaving them out changed the result by 0.3 points. It's a small change, but this number can be defended.

| Measure | 1. Ready-made FinBERT | 2. FinBERT, fine-tuned | 3. RoBERTa, fine-tuned | In plain words |
|---|---|---|---|---|
| Accuracy | 72.0% (70.2% to 73.7%) | 86.4% (85.1% to 87.8%) | **89.3%** (88.1% to 90.7%) | 1,580, then 1,896, then 1,960 right |
| Macro F1 | 0.661 | 0.817 | **0.861** | Average of the three F1 scores, so small classes count equally |
| Good and bad swapped | 2.9% | 1.4% | **0.7%** | 64 posts, then 30, then 15: the most serious mistake |
| Right when over 90% sure | 85.5% | 93.1% | **96.8%** | Its confidence can be trusted more |

Always answering "neutral" scores 66.1%, so that's what no model at all would get.

**Are the gains real?** A paired bootstrap compares two versions post by post:

- Version 3 against version 1: 17.3 points better, range 15.3 to 19.3. It fixed 484 mistakes and made 104 new ones.
- Version 3 against version 2: 2.9 points better, range 1.6 to 4.2. It fixed 148 and made 84 new ones.

Neither range includes zero, so luck in which posts were picked doesn't explain either gain. These two ranges use 50,000 resamples. An earlier edition
used fewer and gave 15.2 to 19.4: a bootstrap draws at random, so the last digit can move a little.

**The model in the app, label by label:**

| Label | Precision | Recall | F1 | Posts |
|---|---|---|---|---|
| Positive | 0.847 | 0.823 | 0.835 | 429 |
| Negative | 0.843 | 0.803 | 0.822 | 314 |
| Neutral | 0.917 | 0.934 | 0.925 | 1,451 |

- **Precision** = of everything it called negative, how much really was. It said "negative" 299 times and was right 252
  times: 252 / 299 = 0.843. The first version managed 239 / 494 = 0.484.
- **Recall** = of everything that really was negative, how much it found: 252 / 314 = 0.803.
- **F1** = 2 x precision x recall / (precision + recall). It is only high when both are.

The **confusion matrix** shows where the mistakes go. Rows are the human label, columns are the model's, and the first
version's numbers are in brackets:

| | Said negative | Said positive | Said neutral |
|---|---|---|---|
| **Really negative** | 252 (239) | 7 (9) | 55 (66) |
| **Really positive** | 8 (55) | 353 (252) | 68 (122) |
| **Really neutral** | 39 (200) | 57 (162) | 1,355 (1,089) |

Most of the gain is in the last row: it stopped seeing good or bad news in plain facts.

#### How the accuracy was improved, step by step

1. **Measure first.** 72.0% was only about 6 points better than always answering "neutral".
2. **Study the mistakes.** 59% were neutral posts called positive or negative. It also missed trading phrases such as
   "go long". Some labels are debatable too: people had marked "BlackRock slashes stake" as neutral.
3. **Find the cause.** FinBERT learned from formal news sentences. These posts are short, with tickers and links, and their
   labels follow a slightly different idea of "neutral". Text that differs from the training text is called
   **domain shift**.
4. **Check for leakage.** 53 test posts were also in the training file. Training on them would be like seeing the exam
   questions first. I removed them, repeats, and any post starting with the same six words as a test post: 9,543
   posts became 9,240. This first check missed about 60 copies that had a ticker in front, so those are left out of the test instead.
5. **Split again.** 8,320 posts to train on and 920 held back for choosing the best version. Posts that start alike
   stay on the same side.
6. **First try, FinBERT's top 4 layers: 86.4%.** Its best held-back score was 86.6% in round 3. More rounds made it worse, so
   more of the same training wouldn't help.
7. **Second try, a stronger base model.** The method is **partial fine-tuning** (section 3.14 has every setting). RoBERTa's lower 6 layers stayed frozen. The top 6 and a new classifier were
   trained: about 43 million of 125 million weights. Settings: cross-entropy loss, AdamW, a learning rate of 0.00003 (0.0001
   for the classifier, which starts from nothing), a warm-up, and batches of 32. About 90 minutes on a laptop processor that
   was also busy with other work.
8. **Choose the best round on the held-back posts:**

| Round | Training loss | Held-back accuracy | Held-back macro F1 |
|---|---|---|---|
| 1 | 0.543 | 91.0% | 0.880 |
| **2 (chosen)** | 0.268 | **92.0%** | **0.892** |
| 3 | 0.160 | 90.1% | 0.870 |
| 4 | 0.089 | 90.5% | 0.876 |
| 5 | 0.047 | 90.0% | 0.871 |

   After round 2 the loss kept falling but the score on unseen posts dropped. That's **overfitting**: it was memorising.

9. **Test on posts it has not seen:** 89.3% on 2,194 posts. The held-back 92.0% is a little higher, which is normal: the round was picked
   because it did well on those 920 posts. The test score is the one to quote.
10. **Store only what changed:** one 86 MB file in half precision, instead of the whole 500 MB model. GitHub's limit is 100 MB.
    Tested again through the app's own code: the same 2,388 answers.

**What it doesn't show:**

- The accuracy of the app's **article score**, which averages several sentences and counts the headline twice. That
  needs whole news articles labelled by people.
- On 54 real headlines, versions 2 and 3 disagreed on 8. Most of version 3's answers looked better to me, but nobody has
  labelled them, so that's an impression, not a score.
- Its scores are often extreme, so many stories land near +1 or -1.

**Licence:** RoBERTa and the training posts both have MIT licences. FinBERT is CC BY-NC-SA 4.0 (non-commercial only), so
moving away from it removed that restriction.

A real mistake from the live app, with the first version: it marked "Core inflation accelerated to a three-year high" as
**positive, 65%**. A likely reason is that words like "accelerated" and "high" are good news in most company stories. It's a
good example to give when asked about the model's limits. The current version calls "Inflation Hits 3-Year High" neutral, but
only 46% sure, so the quoting rules stay.

### 7.7 The bootstrap: is the difference real?

BART's average ROUGE-1 is 0.037 higher than Lead-3's. With only 63 articles, could that be luck? The
**bootstrap** answers this without any new data:

1. For each article, work out BART's score minus Lead-3's score. That gives 63 differences.
2. Draw 63 of them at random, **with replacement** (some appear twice, some not at all), and average them.
3. Repeat many times, so you have thousands of averages.
4. Sort them and take the middle 95%.

For ROUGE-1 the middle 95% runs from +0.011 to +0.064. Zero isn't inside, so "no difference" doesn't fit the
data well. It is called **paired** because both systems summarise the same articles, which removes the
effect of some articles simply being easier.

What it does **not** tell you: whether the result holds for other kinds of text. It only covers the luck of
which articles of this kind were picked.

### 7.8 How the quality of the fetched articles is checked

| When | Check |
|---|---|
| Fetching | Menus, ads and footers are removed; only paragraphs over 60 characters are kept |
| Fetching | If the paragraphs give fewer than 60 useful words, the article text in the page's JSON-LD is used |
| Fetching | If that isn't enough either, the headline and description are used, and the reader is told |
| Fetching | A page that takes over 15 seconds or 3 MB is given up |
| Fetching | A page marked by its publisher as not free to read is never used in full |
| Filtering | Notices and opinion pieces are rejected |
| Filtering | At least 35 words and 2 sentences |
| Filtering | 1 crypto word, or 2 different lifestyle words, rejects the article ("hotel" and "hotels" count as one) |
| Filtering | At least 2 market keywords, with one in the headline or 4 or more overall |
| Filtering | Openings that are 50% or more alike count as the same story |

**What this doesn't check:** whether the news is true, or how reliable the publisher is. How often the filter
itself is wrong hasn't been measured either. That would need a set of articles labelled by hand.

### 7.9 What hasn't been measured

- The accuracy of the app's whole-article tone score. The model itself was tested on labelled posts (section 7.6).
- Summary quality on live news, because there are no human-written summaries to compare with.
- The filter's precision and recall.
- Whether readers find the briefing useful.

Saying this before you're asked is a strength. It shows you know what your numbers cover.

---

## 8. Engineering decisions and why

Every choice has a cost. Section 8.1 covers the big decisions with the other options, 8.2 lists the smaller ones, and 8.3
puts the main trade-offs in one table. The models have their own comparison in
[section 3.13](#313-the-models-compared-strengths-weaknesses-and-alternatives).

"Tested" means both options were run and measured. Otherwise the choice was made by reasoning, and that is said openly.

### 8.1 The big decisions

#### 1. Where should the news come from?

| Option | For | Against |
|---|---|---|
| **RSS feeds, plus GDELT for companies** | Free, no key, already business news | Covers only a few days; GDELT is slow and limits requests |
| NewsAPI | One simple search over many sites | The free plan is for development only, runs a day late and cuts the text short |
| Paid financial feeds | Fast, complete, reliable | Far too expensive for a student project |
| Copying whole websites | Any site you like | Fragile, and often against a site's rules |

**Chosen:** RSS and GDELT. NewsAPI worked on a laptop, but its free plan doesn't allow a public app, so staying with it meant
never going online. **The cost:** a quiet company may return nothing.

#### 2. How should bad articles be filtered out?

| Option | For | Against |
|---|---|---|
| **Written rules** | Instant, needs no labelled data, and can say why each article was dropped | Misses unusual wording; needs care |
| A trained classifier | Learns patterns nobody thought of | Needs hundreds of labelled articles that don't exist yet |
| Ask a large model | Understands meaning | Slow or paid, for a job rules mostly handle |

**Chosen:** rules. The **Left out** page shows how many articles each rule dropped. **The cost:** how often the rules are
wrong hasn't been measured.

#### 3. How should repeats be found?

| Option | For | Against |
|---|---|---|
| Same link or same headline | Simplest | Misses copies with a small edit |
| **Overlap of 3-word groups (Jaccard)** | Catches lightly edited copies, no model needed | Misses a story that was fully rewritten |
| Sentence embeddings | Catches rewritten stories | A third model in memory, on a host that is nearly full |

**Chosen:** word overlap at 50%. **The cost:** two sites that write up the same event in their own words both appear.

#### 4. How can BART fit on a free server?

BART and the tone model needed about 2.9 GB. The host allows about 2.7 GB.

| Option | For | Against | Tested? |
|---|---|---|---|
| **8-bit BART with CTranslate2** | 0.7 GB, faster, same model | One more tool, and a conversion step | **Yes**: same ROUGE within noise |
| 8-bit BART with PyTorch | No new tool | Wrote nonsense | **Yes**: rejected |
| DistilBART | Smaller | Another model to check from the start | No |
| Pay for a bigger server | No work | A monthly bill for a student project | No |

**Chosen:** CTranslate2. **The cost:** the first start takes longer, because BART is converted once.

#### 5. Which tone model, and was training worth it?

| Step | Accuracy | What it cost |
|---|---|---|
| Ready-made FinBERT | 72.0% | Nothing |
| Fine-tune FinBERT's top 4 layers | 86.4% | About 20 minutes of training |
| **Fine-tune RoBERTa's top 6 layers** | **89.3%** | About 90 minutes of training |

**Chosen:** RoBERTa. It was also the only one of the three with a licence that allows any use. **The cost:** an 86 MB file in the
project that must match one exact version of RoBERTa.

#### 6. How much of the model should be trained?

| Option | For | Against |
|---|---|---|
| Only the new classifier | Very quick | The layers below stay general and can't adapt to finance posts |
| **The top 6 of 12 layers** | Learns the task; the frozen half runs only once per post, which saves hours | The lower layers can't improve |
| All 12 layers | The most freedom | Much slower without a graphics card, and easier to overfit |
| LoRA (small add-on weights) | A tiny file | One more library, and little saving here, because the lower half is already skipped |

**Chosen:** the top 6, called **partial fine-tuning** (exact recipe in section 3.14), because it could be finished on a laptop. The other amounts weren't tested, so 6 isn't proven to be the best number.

#### 7. Where should the trained layers be stored?

| Option | For | Against |
|---|---|---|
| **In the GitHub project, trained layers only** | One place, nothing to sign up for, always matches the code | Must stay under GitHub's 100 MB limit for a file |
| The whole model in the project | Simple to load | About 500 MB, which GitHub refuses |
| Git LFS | Handles large files | Has its own limits, and an extra tool for anyone who copies the project |
| Hugging Face | Made for models | A second account and a second place to keep in step |

**Chosen:** only the layers that changed, in half precision: 86 MB. Tested again after saving: the same 2,388 answers.

#### 8. Score the whole article, or sentence by sentence?

| Option | For | Against |
|---|---|---|
| The whole article at once | One run for each story | Cut off at 512 tokens, hides mixed news, and unlike the short training posts |
| Only the headline | Fast | Headlines can be vague or exaggerated |
| **Each sentence, then a weighted average** | Fits the training data, shows disagreement, and gives sentences to quote | More work, and treats sentences as if they were unrelated |

**Chosen:** sentences, with the headline counted twice. This choice is what makes the tone chart and **Before you decide**
possible. **The cost:** the weight of 2 was chosen by judgement, not tuned.

#### 9. How should summaries be judged when nobody has written the right answer?

| Option | For | Against |
|---|---|---|
| ROUGE against the article only | Works on live news | Measures copying, not quality |
| **A separate test set with human summaries, plus fact checks on live news** | An honest score, and protection for readers | The test set isn't the same kind of news as the app's |
| People rating summaries | The best answer | Takes many hours and several people |
| Another AI as judge | Checks meaning | Expensive, and the judge can be wrong as well |

**Chosen:** the second. **The cost:** no quality score for today's live news, and the guide says so.

#### 10. A wrong currency: warn the reader, or replace the summary?

A figure that isn't in the article gets a **warning**, because it may be harmless, such as a rounded number. A price in the wrong
currency is **always** wrong, so the summary is **replaced** by the article's own sentences. Repairing it automatically was the
third option. That was rejected, because a summary that got one detail wrong may have others.

#### 11. Which tool should build the web page?

| Option | For | Against |
|---|---|---|
| **Streamlit** | Python only, free hosting, quick to build | Reruns the whole script on each click; hard to style |
| Gradio | Very quick for one model | Made for demos, less control over a full page |
| Flask or FastAPI with React | Complete control | A second language and far more work |

**Chosen:** Streamlit, with custom HTML and CSS (`ui.py`) for the parts it can't style. **The cost:** the custom styling can break when
Streamlit changes.

#### 12. Save reports in files or a database?

**Chosen:** plain Markdown and JSON files. There's one writer and few reports, and files can be opened by anyone. **The cost:**
the free host deletes them on every restart, so the trend chart starts again. A small online database is the fix if history
becomes important.

#### 13. Should it say "buy" or "sell"?

**Chosen:** no. Nothing in this project shows that news tone predicts prices, so a signal would be a guess that looks like a fact.
It shows evidence for both sides instead. **The cost:** some visitors want a direct answer and won't get one.

#### 14. How should the project be checked and packaged?

| Question | Chosen | Other options | Why |
|---|---|---|---|
| Who runs the tests? | **GitHub Actions** | Only me, by hand; Jenkins or another server | People forget. It's free for public projects, needs no server, and the result shows on the project page |
| On which Python? | **3.11 and 3.14** | Every version; only mine | The oldest and newest catch most problems in half the time |
| With the real models? | **No, with stand-ins** | Download 2 GB on each push | Quick and repeatable. The benchmarks test the real models separately |
| How is it packaged? | **One Docker image** | Only the setup steps; several containers with Docker Compose | It's one program with no database, so one container is enough |
| Are the models inside the image? | **No, downloaded into a volume** | Copy them in | The image stays at 1.9 GB and not about 2 GB more, and an update doesn't download them again. **The cost:** the first start needs internet and takes longer |

A tool such as Kubernetes manages many containers on many machines. With one container there is nothing to manage, so it was left out on purpose.

### 8.2 Smaller decisions

| Decision | Why |
|---|---|
| Fetch 30, expect ~10 | Filtering legitimately removes half or more; asking for 5 (as early versions did) left only 3 |
| Scrape in parallel with threads | Downloading is **I/O-bound** (waiting on the network). Python's GIL is released while waiting, so 8 threads give close to 8× speed. 30 × 6 s timeout sequentially could take 3 minutes |
| Threads, not processes | Processes help CPU-bound work. Here the CPU is idle while waiting, and threads are lighter |
| Rules before models | Rules are fast, transparent and explainable. No point spending a 400M-parameter model on a cookie banner |
| Whole-word regex | Substring matching caused false rejections (section 9) |
| Strip boilerplate sentences instead of rejecting articles | One "subscribe now" line shouldn't throw away a good article |
| Jaccard on 3-word shingles | Catches syndicated copies without needing another model; easy to explain |
| Auto classes + `generate` instead of `pipeline()` | Exact control over token truncation and decoding; works the same across Transformers versions; makes the deep-learning steps visible |
| Lazy loading with `lru_cache` | Importing a module shouldn't load 2 GB of weights; CLI, tests and app share one copy |
| `model.eval()` + `torch.no_grad()` | Deterministic output, less memory, faster inference |
| Beam search, no sampling | Summaries must be faithful and repeatable |
| Token-aware length budget | Long articles get full summaries; short ones don't get padded or cut mid-sentence |
| Keep failed summaries as a Lead-2 fallback | Keeps lists aligned, and the user still gets something, clearly marked |
| Sentence-level tone | Matches its training data; no 512-token truncation; shows how strongly an article leans |
| Headline weight 2 | Headlines carry the story's main point |
| Net score = P(pos) − P(neg) | Uses confidence; one number per article that can be averaged |
| "Mixed" mood rule | Averages hide disagreement |
| Sector needs ≥ 2 articles | One article shouldn't define a whole sector |
| One `pipeline.py` | CLI, scheduler and app can't drift apart; easy to test |
| Dicts with title/url | The UI can link to the source and users can verify |
| Save JSON as well as Markdown | Machine-readable history for the trend chart |
| Models cached for as long as the server runs, reports for 15 minutes | News gets old, models don't |
| One report built at a time (a lock) | Two BART runs at once could use up a small host's memory and processor |
| 8-bit BART through CTranslate2 | Fits a 2.7 GB host; no measurable loss in ROUGE |
| The container doesn't run as an administrator | If someone broke into the app, they could do less |
| `requirements.txt` is copied into the image before the code | Docker reuses finished steps, so a code change doesn't install every package again |
| RSS and GDELT instead of NewsAPI online | NewsAPI's free plan doesn't allow deployed apps |
| Short extracts and links, not whole articles | The articles belong to their publishers |
| Market, Sectors, evidence, then stories | Readers get the answer first and the detail after |
| Quote facts instead of generating advice | A quote can be checked; generated advice could be wrong and harmful |
| Always show both sides | People tend to look for news that agrees with them |
| Page styling kept in `ui.py` | The look can change without touching the logic, and it can be tested |
| Secrets in `.env` / `secrets.toml`, git-ignored | Keys must never be in source code |
| Disclaimer everywhere | It summarises tone; it doesn't advise |

### 8.3 The main trade-offs in one table

| What was gained | What was given up |
|---|---|
| Free hosting for everyone | Slow first start, sleeps when unused, history is lost |
| No key and no cost for news | Fewer sources, and only the last few days |
| Small memory with 8-bit weights | A conversion step, and tiny differences in wording |
| Higher tone accuracy | An 86 MB file, and dependence on one version of RoBERTa |
| Rules that explain themselves | Mistakes on wording the rules don't know |
| Quotes that can be checked | They can be less smooth than written advice |
| One report at a time, so memory is safe | Visitors sometimes wait for each other |
| 12 stories in one to two minutes | Other stories that passed the filter aren't summarised |
| Honest limits in the app | It looks less impressive than apps that promise predictions |
| Automatic tests in minutes, without the big models | A problem inside the real models is only seen in the benchmarks or a full run |

---

## 9. Challenges faced, and bugs found and fixed

### 9.1 The main challenges

These took thought, not just a corrected line. Each follows the same order: the problem, what was done, and what it taught.

**1. Live news is messy.** The models worked on clean samples straight away. Real feeds brought crypto, celebrities, legal notices,
cookie banners and five copies of one story. *Done:* a filter with six kinds of check, tuned on real runs. *Lesson:* good input
matters more than a clever model.

**2. There's no right answer to compare live summaries with.** Early ROUGE scores compared a summary with its own article, which
mostly measures copying. *Done:* a separate benchmark with human-written summaries, and fact checks for live news.
*Lesson:* know exactly what a number measures before quoting it.

**3. Was BART's lead luck?** 63 articles is a small test. *Done:* a paired bootstrap, which showed the whole range above zero on all
three scores. *Lesson:* a score without a range is only half an answer.

**4. The models didn't fit on a free server.** *Done:* four things together: 8-bit BART, the CPU-only version of PyTorch, one report at a
time, and a full rehearsal inside the host's limits. *Lesson:* limits can be tested at home before they fail in public.

**5. The news source wasn't allowed online.** NewsAPI's free plan forbids public apps. *Done:* rewrote the fetching around RSS
and GDELT, which need no key. *Lesson:* read the terms before building on a service.

**6. The tone model scored only 72.0%.** *Done:* studied the mistakes, found that short posts differ from the formal
sentences FinBERT had learned, and fine-tuned. *Lesson:* look at the errors before changing anything.

**7. Some exam questions were in the study material.** 53 test posts were also in the training file. *Done:* removed them
and their near-copies before training. A later code review found about 60 more, hidden by a ticker in front, so the test now leaves out every
post that starts like a training post. *Lesson:* check for leakage first, because it makes a bad model look good, and then test the check.

**8. Training without a graphics card.** *Done:* froze the lower layers and ran them once per post, then grouped posts of similar
length. RoBERTa's training took about 90 minutes. *Lesson:* a smart setup can replace expensive hardware.

**9. More training stopped helping.** FinBERT levelled off, and later rounds made it worse. *Done:* changed the base model instead
of training longer. *Lesson:* know when a method has reached its limit.

**10. Updating a live app is harder than starting one.** The server mixed new and old files, then held two sets of models. *Done:*
`refresh.py`, tested by rehearsing a real update. Later, an update during a briefing turned out to be a separate case (section 9.2, story 18).
*Lesson:* test the update, and test it at the worst moment.

**11. Helping people decide without giving advice.** *Done:* **Before you decide**, which quotes both sides and lists what to check.
*Lesson:* showing evidence is safer, and more useful, than giving a verdict nobody can check.

**12. A design people trust.** Two designs were rejected, one for looking generic and one for its handwriting font. *Done:* a
preview was approved first and only then built. *Lesson:* agree on a picture before writing the code.

### 9.2 Bugs found and fixed (good interview stories)

Interviewers love "tell me about a bug you found". These are real ones from this
project.

1. **"eth" matched "whether".** The crypto blocker used substring matching, so any
   article containing "whether", "together", "method" or "Netherlands" was rejected
   as crypto; "sport" matched "transport" and "bear" matched "bearing". A normal
   Infosys earnings story was being thrown away. **Fix:** whole-word regex with
   lookarounds, plus a regression test.

2. **Summaries attached to the wrong article.** `summarize_articles` skipped failed
   summaries, so if article 3 failed, summary 4 was paired with article 3 by the
   later `zip` for ROUGE and display. **Fix:** always return one result per input,
   with a Lead-2 fallback.

3. **`S&amp;P` became `S P`.** The cleaner deleted HTML entities instead of decoding
   them. **Fix:** `html.unescape`.

4. **Articles were truncated to 1,500 characters**, about a third of what BART can
   read. **Fix:** 4,000 characters plus exact token-level truncation.

5. **Summaries cut mid-sentence** ("...orders for H"). The length budget of half the
   input was too small for short articles. **Fix:** a 75% budget with a floor of 56
   tokens, and trimming any unfinished last sentence.

6. **Off-topic articles in live news.** A celebrity bail story ("bail **bond**",
   "**earnings**") and a book list ("shares a list") passed the "any 2 keywords"
   rule, partly because "share" and "shares" counted as two. **Fix:** count
   singular/plural once; require a keyword in the headline or 4+ distinct keywords.

7. **API key hard-coded in source.** `fetch_news.py` set the key in code, so it
   would have been published with the repository. **Fix:** read from
   `.env`/secrets only, git-ignore them, and rotate the old key.

8. **Saving never used `outputs/` on Linux/Mac.** `os.path.exists("/tmp")` is always
   true there. **Fix:** probe for a writable folder.

9. **Garbled characters from scraping** (`â€™`). Pages without a declared charset
   were decoded as ISO-8859-1. **Fix:** use the detected encoding.

10. **Duplicate model code in the app.** **Fix:** a single shared pipeline.

11. **8-bit BART wrote nonsense.** PyTorch's own 8-bit mode produced broken text. Switching to CTranslate2 helped,
    but some summaries were still odd ("drinking poison of poison"). **Cause:** BART was trained to start every
    summary with the token `<s>`, and nothing was adding it. **Fix:** start the output with `<s>`. **Lesson:**
    check a compressed model's output, not only its size.

12. **The install failed only on the host's installer.** Streamlit Cloud uses `uv`, which couldn't combine
    PyTorch's separate package list with the normal one. **Fix:** direct links to the CPU-only PyTorch files.
    It was found by rehearsing the install on Linux before deploying.

13. **"Reliance" found the wrong news.** "Reliance on chipmakers" matched the company Reliance. **Fix:** if the
    visitor types a capital letter, the article must have one too.

14. **Prices turned into formulas.** Streamlit's text format reads `$116 ... $250` as mathematics. **Fix:** escape
    special symbols in all text that comes from the web.

15. **The trend mixed different things.** The history chart joined whole-market and single-company reports with one
    line. **Fix:** chart whole-market reports only.

16. **An update broke the live page.** The server ran a new `app.py` with an old `config.py`, because Streamlit only watches
    the other files while someone has the page open. **Fix:** the app compares its files with the ones it loaded and
    reloads them itself (`refresh.py`). A rehearsal then showed the old models staying in memory, so it lets go of them too.

17. **Dollars became pounds.** On the live site, BART wrote that AMD closed at £481.10. The article said $481.10. The figure
    check passed, because the number itself was right. BART learned from CNN and the Daily Mail, a British paper, which may
    be why. **Fix:** compare the currency too, and show the article's own sentences if it's wrong. **Checked:** no false
    alarms on 177 summaries, and all 42 signs swapped on purpose were caught.

18. **The live app ran out of memory.** After an update, Streamlit showed "This app has gone over its resource limits".
    **Investigation:** on Linux, I measured one case at a time. Repeated briefings: steady at 1.4 GB. Two visitors at once: 1.4 GB. Updates while
    idle: 1.5 GB. An update **while a briefing was being built**: 3.4 GB, over the 2.7 GB limit. **Cause:** the update emptied the model cache, so the
    running briefing loaded the old models again, next to the new ones. The update also replaced the lock, so two briefings ran at once.
    **Fix:** one lock that survives updates, an update that waits its turn, and freed memory returned to the system. **Checked:** the same test
    now peaks at 1.5 GB, and new tests cover both parts. **Honest limit:** the live server's log wasn't available, so this is a proven way to
    cause the problem, not proof that it was the only one.

19. **"No news" that wasn't true.** A Tesla search on the live site said there may be no news this week. In fact, GDELT was refusing
    requests when I checked. **Cause:** a refused search and an empty search both came back as an empty list. **Fix:** a refusal is now a separate
    result (`SearchBusy`), and the page says that the search is busy. It also warns when only some sources answered. **Lesson:** "I couldn't
    check" and "I checked and found nothing" are different answers.

20. **My own leakage check had a hole.** A full code review compared the training and test posts again and found copies that my first
    check had missed. **Cause:** the check compared the first six words, but kept tickers. "$TAP - Barclays cools on Molson Coors" and the same
    headline without "$TAP" didn't match. About 60 test posts had a copy in the training data. **Fix:** tickers are now ignored, and any
    test post that starts like **any** post in the training file is left out: 194 of 2,388. **Result:** 89.6% became 89.3%, and it was corrected in every document.
    **Lesson:** a check needs its own test, with an example that it should catch.

21. **Two visitors at the same moment could crash the page.** One line removed a module and the next imported it again. If another
    visitor's run came in between, it was missing: 15 errors in 900 tries. **Fix:** `importlib.reload`, which never takes it away. **Checked:** no
    errors in 900 tries.

22. **A 6-second limit that wasn't one.** A page that sent a little data at a time took 14 seconds in my test, and could have taken much longer. As only one
    briefing is built at a time, everybody would have waited. **Cause:** the timeout in `requests` limits each wait, not the total.
    **Fix:** a limit on the whole download, in time and size, tested against a small web site that never stops sending.

23. **"Inflation" found nothing.** The rule from story 13 also blocked sectors: phones start a word with a capital, and
    articles write "inflation". **Fix:** ordinary words are matched in any case. **Lesson:** a fix can cause the next bug, so test the normal case as well.

24. **One big source was only half read.** After an update, I read a live briefing and saw that 7 of its 11 stories "could only be read as short
    descriptions". **Investigation:** the old and new code gave the same text, so the update wasn't to blame. All of the affected stories that
    I downloaded again came from The Economic Times. **Cause:** the app read `<p>` paragraphs, and that site keeps its article text elsewhere.
    **Fix:** if the paragraphs give too little, use the article text in the page's JSON-LD. **Checked:** on 20 of its live stories, full texts went from 8 to
    18, and no text from the other four sites changed. The next live briefing then showed a quote made of a link, a heading and a
    paragraph stuck together, so these are now separated. A few remain (about 1 sentence in 80), because "RatesOvernight" looks just like "SoftBank" (headings in capitals, like "RATESOvernight", are separated). **Lesson:** a
    warning meant for readers can also show the developer what to fix, and a fix needs a look at its real output.

25. **Clean quotes that still made no sense.** The live page quoted "Its bromine production declined 35%", without saying whose. **Causes:** the rule
    knew "It" but not "Its", nothing looked for "the company" without a name, and the sentence splitter didn't know curly quote marks, so
    two sentences were joined. **Fix:** the rules in section 5 (`insight.py`). Banning words wasn't enough, though: in a story about UJIN Pharma the app quoted
    a clear sentence about Carlsberg. So it now prefers a sentence that mentions something from the headline. **Checked:** I read every quote from 88 live
    stories, before and after. Vague or wrongly joined quotes went from 22 of 84 to 4 of 77. **Be honest about it:** I judged them myself and
    improved the rules on those same stories, so new stories may do a little worse. **The cost:** 7 fewer quotes, because no quote is better than a confusing one.
    **Also found:** "shares fell, extending losses" was never quoted as bad news, because a rule for "losses narrowed" caught it. **Lesson:** test a rule on
    real text that it hasn't seen, and look for a better signal before adding more exceptions.

26. **One web page could freeze the app for everybody.** A second code review tried a page made of 200,000 "<" signs. It took 26 seconds, and every visitor's page stopped as well.
    **Cause:** the pattern that removes HTML tags, `<[^>]+>`, searched to the end of the text again for every "<". The time grows with the square of the length (**quadratic time**), and Python can't run
    anything else during a pattern search. The name for this weakness is **ReDoS** (regular expression denial of service). My 15-second limit didn't help, because it covered only the download.
    **Fix:** `<[^<>]+>` stops at the next "<", and only the first 20,000 characters of the data are cleaned. A test fails if a hostile page takes over 3 seconds. **Lesson:** a limit on one step doesn't protect the next one.

27. **Half an emoji could break a whole briefing.** Some sites cut a text at a fixed length, sometimes in the middle of an emoji. The half that is left (a **lone surrogate**) isn't valid text, so the
    tokenizer raised an error and nobody got a briefing. **Fix:** every downloaded text is cleaned in one place (`_whole`). **Lesson:** one bad item in a batch must never stop the batch.

28. **A guard that hid real bad news.** The rule from section 5 that stops "inflation rose" from counting as good news looked at the whole sentence. So "Wipro shares have declined 31%, extending their losses to 32%" could never be quoted as
    bad news, and "US stocks rose as inflation eased" could never be good news. Story 25 had fixed only one wording of this. **Fix:** the rule now looks at the right part of the sentence, and "losses" has its own rule. **Checked:** on the 88 saved
    live stories no quote was lost, and one changed, for the better. **Lesson:** when the same rule needs a second exception, the rule itself is wrong.

29. **A paid article was only half protected.** The app skipped articles marked as not free when it read them from JSON-LD, but not when the same text was in normal paragraphs. In the review, 6 of 11 BusinessLine
    stories were marked that way and were still read in full. **Fix:** one check for the whole page. **The cost:** a few stories are now only short descriptions. In a live check afterwards, 52 of 56 stories were still read in full.

**What the code reviews were for.** Stories 20 to 23 came from one review of the whole code base, along with 16 smaller points. Among them: a
briefing with no title that stayed on the page after a failed search, an API key that could appear in an error message, and "$2.5
million" turning into "$2.5 billion" without a warning. All were fixed. Most have an automated test.

A second review, on 27 December, looked only at what had changed since the first. It made 12 points, and I reproduced each one before changing anything. Stories 26 to 29 are the four that mattered most. The other eight were smaller: names such as "mmBtu" cut in two, a
page check on GitHub that would have passed with a broken app, one-word company names that weren't recognised, and similar. All 12 are fixed.

A good way to tell any of these: **symptom → investigation → root cause → fix →
how you prevented it coming back (a test)**.

---

## 10. Real results

**Sample data (10 articles, CPU):**

- All 10 kept by the filter.
- Mood: **positive**, net tone **+0.46** (7 positive, 2 negative, 1 neutral).
- Sectors: Technology +0.48 (3 articles), Macro & Policy +0.19 (3), Energy &
  Commodities +0.71 (2), Auto & EV +0.99 (1), Banking +0.95 (1).
- Most positive story: Tesla shares jump. Most negative: Asian markets slide (96% negative).
- Summary checks vs. source: ROUGE-1 0.785, ROUGE-2 0.753, ROUGE-L 0.785;
  number faithfulness 100%; novel bigrams 4%; compression 65%.
- Time: summarise 36.7 s, sentiment 2.9 s, total about 40 s.

These are from full-precision BART. With the 8-bit model the app now uses, the same samples give ROUGE-1/2/L
0.797 / 0.773 / 0.797, novel bigrams 2% and compression 67% on Windows, and 0.770 / 0.742 / 0.770, 3% and 64% in the Linux container. The mood and sector scores are identical, because
the tone model reads the articles, not the summaries.

**The live app on Streamlit's servers (24 December 2026):**

| | Whole market | "Nvidia" |
|---|---|---|
| Stories | 12 | 7 |
| Mood and net tone | Cautiously positive, +0.20 | Cautiously positive, +0.12 |
| Positive / negative / neutral | 4 / 1 / 7 | 3 / 2 / 2 |
| ROUGE-1 / 2 / L against the source | 0.297 / 0.276 / 0.287 | 0.345 / 0.324 / 0.341 |
| Figures found in the article | 100% | 100% |
| New word pairs | 7% | 7% |
| Length compared with the article | 19% | 23% |
| Time | about 2 minutes, including the first model download | 61 s |

The Nvidia run spent 47.6 s finding news, 10.5 s summarising (1.5 s a story) and 2.6 s on tone. So with the
8-bit model **the slow part of a company search is finding the news, not running the AI**.

**The same live app after the latest update (26 December 2026), topic "Inflation":**

| | Result |
|---|---|
| Stories | 10 of the 11 found, all read in full |
| Mood and net tone | Mixed, +0.02 |
| Positive / negative / neutral | 3 / 4 / 3 |
| ROUGE-1 / 2 / L against the source | 0.221 / 0.204 / 0.213 |
| Figures found in the article | 96%, with 1 summary flagged |
| New word pairs | 8% |
| Length compared with the article | 13% |
| Time | 60.6 s finding news, 22.3 s summarising, 4.4 s on tone |

Two things to notice. ROUGE against the source is lower than before, but that isn't a worse model: the articles are now longer, so each summary is a
smaller part of its article (section 7.2). And the flagged summary was a **real mistake that the check caught**: BART wrote a gold price as "$3.630.90",
and the article said $3,630.90.

**Older live run with NewsAPI (30 articles, full-precision BART, laptop CPU):**

- Filter: 30 fetched → 1 junk, 3 off-topic, 14 not financial → 12 kept. After the
  stricter relevance rule from that run, those 12 became 9 (the bail story, the book
  list and a borderline EV-battery piece were removed).
- Mood: cautiously positive, +0.17 (4 positive, 0 negative, 8 neutral). Most live
  financial news is factual, so **neutral dominates**, which is realistic.
- vs. source: ROUGE-1 0.412, ROUGE-2 0.390, ROUGE-L 0.403; number faithfulness 100%
  (0 flagged); novel bigrams 5.3%; compression 29.5%.
- Time: summarise 83.6 s, sentiment 4.9 s, total 88.6 s. **BART is the bottleneck**
  (roughly 4-8 s per article with 4 beams); the tone model is fast. The 8-bit model has since changed this.

**Reference-based benchmark (63 CNN/DailyMail test articles, CPU):**

These are the numbers to quote when asked for ROUGE, because they compare each
summary with a **human-written** one. Don't quote the BART paper's numbers as yours.

| Metric (mean F1) | BART | Lead-3 | Difference | 95% CI of the difference | BART better on |
|---|---|---|---|---|---|
| ROUGE-1 | **0.442** | 0.405 | +0.037 | +0.011 to +0.064 | 39 of 63 |
| ROUGE-2 | **0.237** | 0.201 | +0.037 | +0.009 to +0.066 | 36 of 63 |
| ROUGE-L | **0.330** | 0.269 | +0.061 | +0.033 to +0.090 | 45 of 63 |

(Differences are calculated before rounding.)

- **8-bit vs original:** the table is for the 8-bit BART the app uses. Full-precision BART
  scored 0.445 / 0.240 / 0.329 on the same articles. The 95% range of the difference
  between the two includes zero on all three metrics, so there's no measurable loss.

- **Windows and Linux:** the table was measured on a Windows laptop. In the Linux container, the same 8-bit model scored 0.449 / 0.243 / 0.333 and beat Lead-3 on
  40, 38 and 45 of the 63 articles. Only 14 of the 63 summaries were word for word the same. A likely reason is that the two versions of CTranslate2 use different maths routines, so tiny rounding
  differences sometimes lead beam search to another sentence. The 95% range of the difference includes zero on all three metrics, so neither is better. The lower figures are the ones published.

- **What the interval means:** I resampled the 63 articles with replacement many times
  and recomputed the BART-minus-Lead-3 difference each time (a *paired bootstrap*).
  The middle 95% of those differences stays above zero for all three metrics, so the
  lead is unlikely to be luck in which articles were picked. `benchmark.py` does this in
  `bootstrap_range`.
- **Length:** BART averaged 61 words, Lead-3 78, and the human summaries 54. Being
  closer to the human length probably helps BART's F1 a little.
- **Number faithfulness:** 100% across the 54 summaries that contained numbers.
- **Finance-only check:** 32 of the 63 also pass the app's own filter. On those, BART
  scored 0.473 / 0.278 / 0.378 and Lead-3 0.418 / 0.216 / 0.282. Quote the 63-article
  result as the main one, since that is the full benchmark.

Caveats to say out loud:

- The sample is small: only 63 of the 11,490 test articles pass the keyword rule, and
  some of those aren't really finance (a few are about football).
- `bart-large-cnn` was fine-tuned on the *training* split of this dataset. The test
  articles were held out, but they're the same kind of article, so this doesn't show
  how well BART does on live news.
- ROUGE-L here is the plain version (`rougeL`). Summarisation papers usually report a
  version that works sentence by sentence (`rougeLsum`), so don't compare 0.330
  directly with the paper's 40.9.

---

## 11. Advantages, limitations and future work

### 11.1 Advantages and disadvantages of the whole system

| Advantages | Disadvantages |
|---|---|
| Turns up to 30 articles into one page in one to two minutes | Reads only what its feeds and open pages provide |
| Shows good and bad news side by side | Can still quote a sentence the model misread |
| Every claim links to its source | You still need to open the source for anything important |
| Both models were tested against answers written by people | Those tests aren't live news, so live quality is only partly known |
| Free, with no key or account | The free host sleeps, and is slow to wake |
| The same code runs online, in a terminal or on a schedule | One report at a time, so it isn't ready for many visitors |
| Every rule and score can be explained | Rules need updating by hand when wording changes |
| Tested on every push, and runs anywhere with Docker | A failed test warns, but doesn't stop the live update |

### 11.2 Limitations (say these honestly when asked)

- No reference summaries for live news, so the app's ROUGE is only a sanity check. The
  reference-based benchmark uses 63 CNN/DailyMail articles, not live news.
- BART can still hallucinate; the figure, size and currency checks don't catch wrong names or claims.
- The model in the app was trained before the leakage check was corrected. The test posts it could have seen are left out of the
  score, but its held-back score (92.0%) still includes a few copies.
- Scraping fails on paywalled sites, and on JavaScript-heavy ones that don't include their text as JSON-LD; then only the short feed
  summary is available.
- Company searches cover only the last few days, and a quiet company may have no results.
- NewsAPI's free plan: development use only, 100 requests/day, truncated content, and
  articles arrive 24 hours late.
- Filtering and sector tagging are keyword-based; a cleverly worded off-topic
  article can slip through, and unusual phrasings of real news can be missed.
- The app gives **article-level** sentiment. An article saying "Apple fell while
  Microsoft rose" gets one mixed score instead of one per company.
- Full-precision BART on a CPU is slow (≈ 4-8 s per article). The 8-bit model took about 1.5 s on the live host.
- The same article can get a slightly different summary on Windows and on Linux (section 10). The scores match within noise.
- A few quotes under "Before you decide" still need their article to make sense: 4 of 77 when I checked by hand (section 9.2, story 25).
- The tone model is unsure about rising numbers that are bad news, such as inflation (section 7.6).
- The free host sleeps when unused, and forgets past reports when it restarts.
- The automatic tests use stand-ins for the models, and the live app updates even if they fail (section 4.9).
- Each article is summarised separately; there's no single combined summary
  across all articles.

### 11.3 Future work (good answers to "how would you improve it?")

This is the short list. [Section 20](#20-future-scope-better-models-more-users-production) has the full plan, including how to handle many users.

1. **Fine-tune** BART (or PEGASUS/T5) on a financial summarisation dataset to make
   it finance-aware, and show loss curves and before/after ROUGE.
2. **Semantic deduplication** with sentence embeddings (e.g. MiniLM) and cosine
   similarity, which catches rewritten versions of the same story.
3. **Named Entity Recognition** to tag companies and tickers, then
   **entity-level (aspect-based) sentiment**: tone per company, not per article.
4. **ML-based relevance classifier** instead of keyword rules (e.g. zero-shot or a
   small fine-tuned classifier).
5. **Factual consistency models** (NLI- or QA-based) to check claims beyond numbers.
6. **Multi-document summarisation**: one paragraph for the whole day.
7. **Speed:** a faster source for company news (now the slowest step), then batched generation.
8. **Human evaluation:** rate summaries for accuracy and usefulness; hand-label
   whole articles to measure the accuracy of the article tone score.
9. **Price overlay:** show tone next to the index move (as context, not prediction).

### 11.4 Responsible use: risks and how they are handled

| Risk | What is done about it | What remains |
|---|---|---|
| Someone trades because of a "positive" label | No buy or sell wording, disclaimers, "Check these yourself" | A reader can still ignore the warnings |
| A summary says something false | Figure and currency checks, a link to the source | Wrong names or claims aren't caught |
| The news itself is one-sided | One story is taken from each feed in turn | Five feeds, mostly Indian and American, aren't the whole world |
| The model has learned a bias | Tested label by label, not only overall | Not tested for bias towards particular companies or countries |
| Publishers' rights | Short extracts and links, never whole articles | RSS is for personal use, so a paid product would need permission |
| Visitors' privacy | No accounts and no names. Reports are kept by topic only | Topics typed in are sent to GDELT and listed under Past reports for all visitors |
| A leaked key | None is needed online. Local keys are never committed | The old key must be replaced by its owner |
| A harmful headline attacks the page | All web text is escaped, only normal links allowed, both tested | |

---

## 12. Running, testing and deploying

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

That's enough. To use NewsAPI while developing, run `copy .env.example .env` and put your
key in `.env`.

```powershell
streamlit run app.py          # web app at http://localhost:8501
python main.py --mock         # CLI with sample data
python main.py --topic Nvidia # CLI, one company
pip install -r requirements-dev.txt
pytest                        # 200 tests
python benchmark.py           # reference-based ROUGE
python benchmark_tone.py      # tone accuracy against human labels
python train_tone.py          # fine-tune RoBERTa again (about 90 minutes)
```

The first run downloads about 2 GB of model weights to the Hugging Face cache
(`~/.cache/huggingface`); later runs load from disk.

**With Docker**, no Python setup is needed:

```powershell
docker build -t stockn .
docker run -p 8501:8501 -v stockn-data:/data stockn
```

Then open <http://localhost:8501>. Give Docker at least 3 GB of memory.

| Part | Meaning |
|---|---|
| `build -t stockn .` | Follow the `Dockerfile` in this folder and name the result `stockn` |
| `-p 8501:8501` | Connect port 8501 of the computer to port 8501 of the container |
| `-v stockn-data:/data` | Keep the models and saved reports in a **volume**, which stays when the container is removed |
| `-e MAX_STORIES=6` | Optional: change a setting from `config.py` |

**What was checked** (Docker on Windows, held to 2 processors and 2.7 GB of memory, like the free host): the image takes 1.9 GB of disk space. The first start, including the model download, the conversion of BART and a 10-story sample briefing, took 3 minutes 35 seconds.
The same briefing with the models already in the volume took 44 seconds. It was never stopped for using too much memory. All the tests also passed on Linux with Python 3.11 and 3.14.

**The automatic tests** need no commands. After a push, open the **Actions** tab on GitHub. A green tick means that all 200 tests passed on Python 3.11 and 3.14,
and that the Docker image was built, its AI libraries loaded, the page's code ran without an error and the page answered. A red cross opens the log with the failing test.
The first run, on 27 December 2026, passed. The three jobs run side by side, and the longest one, the Docker check, took about two and a half minutes.

**Deploy to Streamlit Community Cloud (free):** push to GitHub, sign in at
share.streamlit.io, create an app pointing at `app.py`, and press Deploy. No secrets are
needed, and a NewsAPI key shouldn't be added (its free plan doesn't allow deployed apps).

What had to change to fit a free host, and why:

| Problem | Fix |
|---|---|
| BART + FinBERT needed about 2.9 GB; the limit is about 2.7 GB | 8-bit BART through CTranslate2 |
| PyTorch's normal Linux package includes several GB of GPU libraries | Direct links to the CPU-only build in `requirements.txt` |
| NewsAPI's free plan forbids deployed apps | RSS feeds and GDELT, no key needed |
| Several visitors could start BART at once | One report at a time, finished reports shared for 15 minutes |

**Rehearsal** (a clean copy on Ubuntu, limited to 2 CPUs and 2.7 GB of memory with no swap,
empty model cache, no API key):

- First start: about 3 minutes, mostly downloading 2 GB of models.
- Memory: 2.2 GB at the peak (while converting BART), about 1.4 GB afterwards, measured again with RoBERTa.
- A live 12-story report: 58 s. The same report again: instant.

**The real deployment** matched it: packages installed in under a minute, the first report including the model
download took about 2 minutes. It later ran out of memory once, after an update (section 9.2, story 18). The host clears the model cache and saved
reports whenever the app restarts, so the first visitor after a quiet spell waits longer.

**Updating the live app:** push to the `main` branch on GitHub. Streamlit notices and redeploys by itself, while GitHub Actions runs the tests.

The README has the full setup guide, a table of every setting and fixes for common problems.

---

## 13. Question bank

### Basics

**Q: What does your project do?**
It turns daily stock-market news into a briefing: abstractive summaries with BART,
sentiment with a fine-tuned RoBERTa, an aggregated market mood with a sector breakdown, and
quality checks on the summaries. It is live as a web app and also runs from the terminal or on a schedule.

**Q: Is this a deep-learning project?**
Yes. Its core is two transformer neural networks: BART (encoder-decoder, about 400M
parameters) for generation and RoBERTa (encoder-only, about 125M) for
classification. I fine-tuned RoBERTa's top layers myself, and I control truncation, decoding and how the
outputs are combined.

**Q: Did you train anything yourself?**
Yes. I fine-tuned the top 6 of RoBERTa's 12 layers and a new classifier on 8,320 labelled finance posts. It scores 89.3% on
2,194 posts it had never seen, against 72.0% for the ready-made FinBERT I started with. BART is used as published, because
training a summariser needs hundreds of thousands of examples and a lot of GPU time.

**Q: Does it predict stock prices or give advice?**
No. It describes the tone of news coverage. The app shows a disclaimer.

### Models

**Q: Why BART for summarisation?**
Summarisation is a sequence-to-sequence task, and BART is an encoder-decoder:
a bidirectional encoder understands the article, an autoregressive decoder writes
the summary, and cross-attention connects them. It was pre-trained as a denoising
autoencoder (reconstructing corrupted text), which suits generation, and
`bart-large-cnn` is fine-tuned on CNN/DailyMail news, the same domain.

**Q: Why not T5 or PEGASUS?**
Both are also good. PEGASUS was pre-trained specifically for summarisation (gap
sentence generation). BART-large-CNN is a strong, widely used news summariser
available ready to use. The model name is a config setting, so swapping in another
seq2seq model is a one-line change, and comparing them with `benchmark.py` would be
a good extension.

**Q: Why RoBERTa and not FinBERT?**
I started with FinBERT because it's made for finance. Ready to use, it got 72.0%, and fine-tuned, 86.4%. RoBERTa, trained on
the same posts, got 89.3%. It learned from about ten times more text than BERT, which FinBERT is built on. It also has an MIT
licence, while FinBERT is non-commercial.

**Q: Why not a larger model, such as RoBERTa-large?**
It might score higher, but it's about three times bigger, and the free host only gives about 2.7 GB for everything.

**Q: Explain self-attention.**
Each token makes a query, key and value vector. The query is dot-producted with all
keys, scaled by √d_k and softmaxed into weights, and the output is the weighted
sum of the values: `softmax(QKᵀ/√d_k)V`. It lets every word draw information from
every other word, in parallel. Multi-head attention runs several of these with
different learned projections.

**Q: Encoder vs. decoder?**
An encoder sees the whole input in both directions and produces contextual vectors
(BERT). A decoder generates left-to-right, seeing only previous tokens (GPT).
Encoder-decoder models (BART) do both and connect them with cross-attention.

**Q: What is beam search and why 4 beams?**
At each step it keeps the 4 best partial sequences instead of only the best one
(greedy), so it can recover from a locally good but globally poor choice. 4 is the
setting BART-CNN was tuned with; more beams are slower with small gains.

**Q: What do `length_penalty` and `no_repeat_ngram_size` do?**
Beam scores are divided by `length^2.0`; since log-probabilities are negative, this
favours longer outputs, countering beam search's bias toward short ones.
`no_repeat_ngram_size=3` forbids repeating any 3-token sequence, preventing loops.

**Q: What happens with articles longer than BART's limit?**
The tokenizer truncates at 1024 tokens. Because news puts key facts first, the cut
part is usually the least important. I also cap scraped text at 4000 characters,
roughly that limit.

**Q: What's a token? Why does it matter?**
A subword unit. Models have fixed token limits (BART 1024, BERT 512) and generation
lengths are in tokens. 1 token ≈ 0.75 words.

**Q: What is softmax and why do you use probabilities, not labels?**
Softmax turns raw logits into probabilities that sum to 1. Probabilities tell me how
sure the model is, so I can weight confident articles more and compute a continuous
net score, P(positive) − P(negative).

**Q: Why score sentiment per sentence?**
The model was trained on short posts, so short texts are where it's accurate; it also
avoids the 512-token cut-off and captures mixed articles. I average the sentence
probabilities, with the headline counted twice.

**Q: What does `model.eval()` and `torch.no_grad()` do?**
`eval()` turns off dropout so outputs are deterministic. `no_grad()` stops PyTorch
from tracking operations for backpropagation, saving memory and time during inference.

### Data and preprocessing

**Q: Where does the data come from?**
Business sites' RSS feeds (CNBC, The Economic Times, Mint, BusinessLine, BBC), plus GDELT
for company searches, or NewsAPI in development. Those give headlines and short summaries,
so I scrape each article URL with requests and BeautifulSoup, falling back to the headline
and summary if scraping fails.

**Q: Why not just use NewsAPI?**
I started with it, but its free plan is for development only and its articles arrive a day
late. RSS needs no key, is allowed to be read by programs, and gives more relevant stories.

**Q: How do you scrape the article text?**
Remove script, style, nav, header, footer, aside and form tags; take the `<article>`
or `<main>` element; keep paragraphs longer than 60 characters; and cap at 4000
characters. If that gives fewer than 60 useful words, I use the article text in the page's JSON-LD. A page
that its publisher marks as not free is never read in full. If there still isn't enough, I use the feed's short description and tell the reader.

**Q: What is JSON-LD, and why did you need it?**
It's a block of data that a site puts in its page so that programs, such as search engines, can read the headline, date and
sometimes the full text. The Economic Times doesn't keep its articles in normal paragraphs, so my scraper found only a few words. With
JSON-LD, the stories read in full went from 8 to 18 out of 20. I noticed it because the live app warned that 7 of 11 stories "could only be read
as short descriptions".

**Q: What is the worst bug you found?**
A web page made of thousands of "<" signs could freeze the app for every visitor. My pattern for removing HTML tags took quadratic time, and Python can't do anything else during a pattern search. I changed the
pattern so that its time grows in line with the length, limited the text, and added a test with a time limit. The weakness is called ReDoS.

**Q: How do you treat articles behind a paywall?**
I don't use them. Many sites mark them in the page's data with `isAccessibleForFree: false`. If I see that, I use only the short description from the feed, even when the full text is technically there.

**Q: What stops one slow web site from blocking everybody?**
A limit on the whole download: about 15 seconds and 3 MB. The usual timeout isn't enough, because it only limits each wait for more data, and a page
can keep sending a little at a time.

**Q: Why parallel scraping? Why threads?**
Downloads are I/O-bound; the GIL is released while waiting on the network, so threads
give near-linear speed-up. Processes would add overhead without benefit.

**Q: How do you filter irrelevant news?**
A rule-based pipeline: strip boilerplate sentences; reject notices and opinion
pieces; require ≥35 words and 2 sentences; reject crypto (1 match) or lifestyle
(2 matches); require market relevance (keyword in headline, or 4+ distinct market
keywords); remove near-duplicates. All matching is whole-word.

**Q: Why rules instead of an ML classifier?**
They're fast, transparent, need no labelled data, and every rejection has a
readable reason (shown on the Left out page). The downside is brittleness, so an ML
relevance classifier is listed as future work.

**Q: How does deduplication work?**
Each article's first 80 words become a set of 3-word shingles; if the Jaccard
similarity (intersection over union) with any already-kept article is ≥ 0.5, it's
a duplicate.

**Q: Why 0.5? Why 3-word shingles?**
Syndicated copies share most phrases (well above 0.5), while different stories on
the same topic share single words but few 3-word sequences. 0.5 is a conventional
midpoint; with labelled pairs it could be tuned.

### Evaluation

**Q: How did you evaluate the summaries?**
Three ways. In the app, ROUGE-1/2/L against the source article as a sanity check,
plus a number-faithfulness check and an abstractiveness measure. For standard
evaluation, `benchmark.py` computes ROUGE against human-written references on
CNN/DailyMail test articles and compares BART with the Lead-3 baseline.

**Q: What ROUGE scores did you get?**
On 63 finance-filtered CNN/DailyMail test articles, BART scored 0.442 / 0.237 / 0.330
on ROUGE-1/2/L, against 0.405 / 0.201 / 0.269 for Lead-3. The 95% bootstrap interval
of the difference is above zero on all three. It's a small sample from the dataset
family BART was fine-tuned on, so I don't claim the same scores on live news.

**Q: Isn't comparing a summary with its own article meaningless?**
It isn't a quality score in the usual sense, and I label it that way. It tells you
how much the summary draws from the article and how condensed it is. The true
reference-based score comes from the benchmark.

**Q: Explain ROUGE-1, ROUGE-2 and ROUGE-L.**
Unigram overlap, bigram overlap, and longest-common-subsequence overlap between a
candidate and reference, reported as precision, recall and F1.

**Q: What are ROUGE's weaknesses?**
It counts word overlap, so a correct paraphrase with different words scores low,
and a fluent summary with a wrong number can score high. That's why I added the
number-faithfulness check.

**Q: What is Lead-3 and why compare with it?**
The first three sentences of the article. News is written most-important-first, so
it's a strong baseline. A neural summariser should beat it to justify its cost. Here
BART did, on all three ROUGE scores (0.442 vs 0.405 on ROUGE-1).

**Q: What is hallucination and how do you handle it?**
Content not supported by the source. I extract and normalise all numbers in each
summary and flag any not found in the article. In the sample run, the live run and the
benchmark, 100% of summary numbers were supported.

**Q: Your ROUGE was 0.79 on sample data and 0.41 on live data. Why?**
Because it's measured against the source: the sample articles are about 50 words,
so the summary covers most of them, while live articles are hundreds of words, so a
3-sentence summary covers a smaller fraction. It reflects article length, not model
quality.

**Q: How abstractive is BART here?**
About 4-5% novel bigrams: it mostly selects and trims sentences. That matches what's
known about BART-CNN and helps factual accuracy.

### Sentiment and insight

**Q: How is the market mood calculated?**
Each article gets a net score P(positive) − P(negative) from the tone model. The mean score
decides the mood (≥ 0.25 positive, ≥ 0.08 cautiously positive, and the mirror for
negative), unless at least 30% of articles are positive *and* at least 30% negative,
which is "mixed".

**Q: Why not just count positive and negative labels?**
A barely positive article would count the same as a strongly positive one, and the
counts can't express how sure the model is. Averaging probabilities fixes both.

**Q: How do you detect sectors?**
Whole-word keyword lists for 7 sectors. A sector is only described as upbeat or weak
if it has at least 2 articles and its mean score is at least ±0.2.

**Q: How accurate is your sentiment model?**
89.3% on 2,194 finance posts labelled by people, with a macro F1 of 0.861. The ready-made FinBERT got 72.0% and 0.661, and
always answering "neutral" gets 66.1%. It swaps good and bad in 0.7% of posts.

**Q: How did you improve it?**
In two steps. I looked at the mistakes first: 59% were neutral posts called positive or negative, because FinBERT had learned
from formal sentences, not short posts. Fine-tuning its top layers on such posts gave 86.4%. More training only made it
memorise, so I changed the base model to RoBERTa and trained it on the same posts, which gave 89.3%.

**Q: How do you know the improvement is real?**
Three things. I left out test posts that resemble a training post. I chose the best round on separate held-back
posts, not on the test. And a paired bootstrap puts the total gain between 15.3 and 19.3 points.

**Q: What is data leakage, and did you have any?**
It's when test examples slip into training, so the score looks better than it is. And yes, I had some. 53 of the 2,388 test posts were
in the training file, and I removed them before training. A later review found about 60 more, where one copy had a ticker in front. I fixed the
check and left 194 lookalikes out of the test. Accuracy went from 89.6% to 89.3%, so I corrected the figure everywhere.

**Q: Why train only the top layers?**
The lower ones already understand English. Freezing them lowers the risk of overfitting and forgetting, and lets the
training run on a laptop: their output is computed once and reused.

**Q: Why stop at round two?**
After it, training loss still fell but the held-back score dropped from 0.892 to 0.870. That's overfitting.

**Q: Why is the test score lower than the held-back score?**
92.0% was the best of five rounds on 920 posts, so it's slightly lucky by design. The test posts played no part in that
choice, so 89.3% is the honest number.

**Q: Is it 89.3% accurate on news articles?**
I can't claim that. The test uses short posts, and the app averages several sentences of an article. To measure it I'd
hand-label 100 to 200 whole articles. That's my next step.

### Engineering

**Q: How is the code structured?**
One module per stage, plus `pipeline.py` that runs them in order and returns a report
dict. The CLI, scheduler and Streamlit app all call that one function.

**Q: Walk me through the architecture.**
A request goes to one pipeline. It fetches up to 30 articles, filters them to about 12, summarises each with BART, scores each
sentence with RoBERTa, checks the summaries, and combines everything into one report. The page, the terminal and the
scheduler all use that same pipeline. Reports are shared for 15 minutes, and only one is built at a time.

**Q: What was your biggest trade-off?**
Free hosting. It made me shrink BART, build one report at a time and accept a slow first start. In return, anyone can open the
app without paying or signing up, and I learned how to measure whether a smaller model is still as good.

**Q: What would break first if a thousand people used it?**
The queue. Reports are built one after another, so people would wait. I'd put requests in a queue with several workers, keep
reports in a shared database, and prepare the popular ones in advance.

**Q: What happens if part of it fails?**
Each failure has a planned answer (section 4.7). If the result is still honest, it carries on. If it's weaker, it says so. If it
would be wrong, it stops.

**Q: How do you choose which sentences to quote?**
The tone model scores each sentence. I keep the ones that are clearly good or bad (0.5 or more), drop those that need the sentence before them, such as "Its
production fell", and prefer one that mentions something from the headline. On 88 live stories, confusing quotes went from 22 of 84 to 4 of 77, judged by me.

**Q: Why rules, and not another AI model, to decide if a sentence makes sense alone?**
The proper name for the problem is **coreference resolution**: working out what "its" or "the company" refers to. A model for that would need more memory than the
free host has, and it could also link the wrong company, which is worse than leaving a quote out. My rules take no time, and each one has a test.

**Q: Your figure check passed a summary with a wrong price. How?**
The number was right but the currency wasn't: £481.10 instead of $481.10. I found it by reading the live site. Now the currency is
compared too, and such a summary is replaced. It caught all 42 signs I swapped on purpose, with no false alarms on 177 summaries.

**Q: How does caching work in the app?**
Streamlit reruns the script on every interaction. `st.cache_resource` keeps the models
loaded once per server, and holds a shared store that reuses finished reports for 15
minutes; `st.session_state` keeps each visitor's latest report across reruns.

**Q: How did you fit a 400M-parameter model on a free server?**
Quantisation. I store BART's weights as 8-bit integers instead of 32-bit floats and run
them with CTranslate2, which cuts BART's memory from about 2.3 GB to 0.7 GB. I re-ran the
benchmark to check quality: the scores match the original within noise. PyTorch's own
8-bit mode was tested first and produced nonsense, which is why it matters to check
the output and not just the memory.

**Q: How do you keep the API key safe?**
It's read from `.env` or Streamlit secrets, both git-ignored. An `.env.example`
documents the format. Earlier the key was in the code; I removed it and the key
should be rotated.

**Q: How did you test it?**
200 pytest tests covering filtering edge cases (including regression tests for real
bugs), news fetching, aggregation, evaluation, the web page and an end-to-end pipeline run
with the models stubbed via monkeypatch. Plus full runs on real models with sample and live data.

The same tests run on GitHub after every push, on Python 3.11 and 3.14.

**Q: What does your CI do, exactly?**
CI means continuous integration: checking every change automatically. On each push, GitHub Actions starts three clean Linux machines. Two install the packages and run all 200
tests, on the oldest and newest Python I support. The third builds the Docker image, loads the AI libraries, runs the page's code and waits for the page to answer. The whole check takes about three minutes.

**Q: Does a failed test stop the live app from updating?**
Not today. Streamlit watches the main branch itself, so a failure warns me but doesn't block. The fix is to work on a branch and use a **branch protection** rule that only
allows a merge when the tests pass. For one developer I kept it simple, and I know what it costs.

**Q: Why use Docker?**
So it runs the same everywhere. The image holds the right Python, the packages and the code, so "it works on my machine" stops being a problem. It also means I'm not tied to Streamlit's host.

**Q: Is the live app running in Docker?**
No. Streamlit's free host installs from `requirements.txt` itself. The image is for running it anywhere else, and CI checks that it still builds and starts.

**Q: How did you make the image small and safe?**
It starts from the slim Python image and uses the processor-only PyTorch, which avoids several GB of graphics-card libraries. The models go into a volume, not the image. It runs as a normal user, and `.dockerignore`
blocks everything except the files on a short list, which leaves out the files that can hold a key.

**Q: What's the difference between an image, a container and a volume?**
The image is the packed app, which never changes. A container is one running copy of it. A volume is storage outside the container, so the models and reports survive when the container is replaced.

**Q: Why not Kubernetes or Docker Compose?**
Compose starts several containers together, and Kubernetes runs many across machines. I have one container and no database, so they'd add work and solve nothing. I'd add them with the queue and workers in section 20.4.

**Q: Why don't the CI tests use the real models?**
They'd download 2 GB on every push and be slow, and a tiny wording change could fail a test for no good reason. The tests check my code. The benchmarks check the models, and I run those when a model changes.

**Q: What's the slowest part and how would you speed it up?**
It used to be BART, at 4-8 s per article. After 8-bit quantisation it takes about 1.5 s on the live host, and
for company searches the slowest part is now finding the news (48 of 61 seconds in one run), because GDELT
limits how often you can ask. I'd look for a faster news source first.

**Q: What is quantisation, and how do you know it didn't hurt quality?**
Storing each weight as an 8-bit whole number instead of a 32-bit decimal. I ran the same 63-article benchmark
on both versions: 0.442/0.237/0.330 for 8-bit and 0.445/0.240/0.329 for the original. The bootstrap range of
the difference includes zero on all three.

**Q: Why not use a smaller model, like DistilBART?**
That would also fit, but it's a different model that I'd have to evaluate again. Quantising keeps the same
model, and the benchmark showed the same quality.

**Q: What happens when several people use the app at once?**
They share one copy of the models. Reports are built one at a time behind a lock, and a finished report is
reused for 15 minutes, so two people asking the same thing only cost one run.

**Q: How do you stop a malicious headline from attacking your page?**
Every piece of web text is escaped before it goes into HTML, and only http and https links are allowed. Tests
try a `<script>` headline and a `javascript:` link.

**Q: How did you test the deployment before going live?**
I rehearsed it on Linux with the host's limits (2 processors, 2.7 GB of memory, empty cache, no key). That
caught an installer problem that never appeared on my laptop.

**Q: How does the scheduler work, and is it production-ready?**
A loop that runs the pipeline and sleeps, catching errors so one bad run doesn't
stop it. For production I'd use cron or Task Scheduler, which survive restarts.

**Q: What happens with no API key or no internet?**
No key is needed. With no internet it falls back to 10 built-in sample articles and says
so, so the whole pipeline still runs once the models are downloaded.

**Q: What happens if a summary fails?**
That article gets its first two sentences instead, marked "lead-2 fallback", so
every list stays aligned. The same happens if the summary gives a price in the wrong currency.

### Design and product

**Q: How does this help someone make a decision about a stock?**
It speeds up the research. It shows what happened, quotes the clearest good and bad facts next to each other, and
warns when the evidence is thin or mixed. It deliberately doesn't say buy or sell, because news tone alone
can't support that, and I haven't tested whether tone predicts prices.

**Q: Why not add a buy or sell signal?**
I'd have to prove it works: collect tone and prices over a long time, test on data the method hasn't seen, and
include trading costs. Without that, a signal would be a guess that looks like a fact.

**Q: How are the good and bad facts chosen?**
The tone model scores every sentence. Each story offers its most positive and most negative one, only clear ones count
(at least 0.5 either way), and the top three per side are shown. They are quotes, so nothing is made up.

**Q: Can that go wrong?**
Yes. The model can misread a sentence, for example one about rising inflation, and a quote loses its context.
That's why each one names its source and story, and the box says what to check.

**Q: Tell me about a bug you found while testing that feature.**
Live news broke it in ways the sample data didn't. It quoted "core PCE rose to a three-year high" and a fund that bets
against Nvidia going up, both as good news. I added rules for both. Then a rule that skips sentences starting with
"it" also removed "IT stocks led the gains", because it ignored capital letters. I noticed by comparing two runs
of the same sample report, fixed it, and added a test for each case.

**Q: Why is the page laid out like this?**
It follows how traders read charts: big timeframe first, then smaller ones. The market comes first, sectors
explain it, and the facts and stories are the evidence.

**Q: What does the tone chart show?**
One candle per story. The bar is the story's average tone and the line runs from its most negative sentence to its
most positive one. A short line means the story is consistent; a long one means mixed news.

**Q: Could someone mistake them for price candles?**
That's a real risk, so the scale runs from -1 to +1 and the note under the chart says they are not share prices.

**Q: How did you make the colours accessible?**
I checked the green and red with a colour-blindness simulation and changed them until they stayed apart. Colour
is never the only signal: bars also point up or down, and every story has a written label.

### Statistics

**Q: Explain your confidence interval.**
I resampled the 63 article-by-article differences with replacement thousands of times and took the middle 95% of
the averages. For ROUGE-1 it is +0.011 to +0.064. It doesn't include zero, so the lead probably isn't luck.

**Q: Is 63 articles enough?**
Enough to show that BART beats Lead-3 on this kind of text, not enough for a precise size of the gap. That's why
I report the range and not only the average.

### Fine-tuning in depth

**Q: Is RoBERTa better than FinBERT, then?**
In my two runs it scored 2.9 points higher, and the bootstrap says that isn't luck in the test posts. But the runs weren't identical: 6 layers and 5 rounds for RoBERTa, 4 and 4
for FinBERT. So I'd say my RoBERTa setup beat my FinBERT setup, not that RoBERTa is always better.

**Q: Which fine-tuning method did you use?**
Supervised partial fine-tuning, also called layer freezing. I froze the embeddings and the lower 6 of RoBERTa's 12 encoder layers, and trained the
top 6 with a new classification head: 43 of 125 million weights. The loss was cross-entropy and the optimiser AdamW.

**Q: Why not LoRA?**
LoRA mainly saves memory when a model is too large to train directly. RoBERTa-base isn't. Freezing the lower half gave me something LoRA
doesn't: I could compute that half once and reuse it, which mattered most on a laptop. I didn't test LoRA, so I can't say which would score higher.

**Q: Why not train the whole model?**
Every layer would have to run forwards and backwards in every round, which is far slower on a processor. With 8,320 posts there's also more risk
of overfitting. I haven't measured whether it would score better.

**Q: What learning rate did you use, and why two?**
0.00003 for the pre-trained layers and 0.0001 for the head. These are called discriminative learning rates. The layers already hold useful
knowledge, so they should change gently. The head starts with random weights, so it needs larger steps.

**Q: Why warm-up and decay?**
At the start, the random head gives large and noisy gradients, and a high learning rate could damage the pre-trained layers. Warm-up starts small. Decay
makes smaller steps near the end, so the model settles. I used 130 warm-up steps out of 1,300.

**Q: What is AdamW, and how is it different from Adam?**
Adam gives each weight its own step size, based on its recent gradients. AdamW applies weight decay separately from that step, so the decay works as
intended. It's the usual choice for transformers.

**Q: How did you prevent overfitting?**
Five ways: frozen layers, 10% dropout, weight decay of 0.01, few epochs, and keeping the round with the best held-back score. I could see overfitting
begin after round 2, when training loss kept falling but held-back F1 dropped.

**Q: What are gradient clipping and vanishing or exploding gradients?**
Gradients can grow very large or shrink to almost nothing as they pass back through many layers. Clipping limits their total size to 1.0, which
stops one unusual batch from causing a huge change. Residual connections and layer normalisation help against vanishing gradients.

**Q: Your classes are unbalanced. What did you do about it?**
About 65% of the posts are neutral. I didn't weight the classes. I reported macro F1 as well as accuracy, picked the best round by macro F1, and checked each
label separately. Class weights would be a fair next experiment, since recall is lowest for the negative class at 0.803.

**Q: Did you tune the hyperparameters?**
No systematic search. I made two attempts, FinBERT and then RoBERTa, with common starting values. The second also trained more layers and used a separate rate for the head. I'd be careful to tune only on the held-back
posts, never on the test set.

**Q: What does the classification head look like?**
It takes RoBERTa's 768 numbers for the first token, `<s>`, passes them through a 768-wide layer with tanh, applies dropout, and maps them to 3 logits. Softmax turns those into probabilities.

**Q: What kind of quantisation did you use for BART?**
Post-training INT8 quantisation: symmetric, with one scale for each row of a weight matrix. No retraining was needed. Quantisation-aware training is the
alternative, and it's only worth the effort if quality drops, which the benchmark didn't show.

**Q: Which precision did you use where?**
BART's weights are 8-bit. RoBERTa was trained and runs in 32-bit. Its trained layers are stored in 16-bit to halve the file, and turned back to 32-bit when loaded. The test gave the
same 2,388 answers afterwards.

### Reflection

**Q: What was the hardest part?**
Data quality. The models worked out of the box, but live news brought celebrity,
crypto and duplicate stories that distorted the sentiment. Getting the filter right,
including fixing the substring bug, mattered more than any model setting.

**Q: What would you do differently?**
Start with evaluation: set up the reference benchmark and a small hand-labelled set
early, so every change could be measured.

**Q: What did you learn?**
That a model is only one part of an ML system: data collection, filtering,
evaluation design, failure handling and honest reporting of metrics decide whether
the output is trustworthy.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **Ablation** | Changing one part and measuring the effect |
| **Abstractive summarisation** | Writing new sentences to summarise |
| **AdamW** | Optimiser that adapts each weight's step and applies weight decay separately |
| **Attention** | Mechanism letting each token weigh information from other tokens |
| **Attention mask** | Tells the model which tokens are padding and should be ignored |
| **Backpropagation** | Working out how each weight affected the loss, from the output back to the input |
| **BART** | Encoder-decoder transformer pre-trained by denoising; used for summaries |
| **Batch** | Several inputs processed in one forward pass |
| **Beam search** | Decoding that keeps the k best partial outputs at each step |
| **BERT** | Encoder-only transformer pre-trained with masked language modelling |
| **Bootstrap** | Resampling your own results many times to see how much an average could vary |
| **BPE** | Byte-Pair Encoding, the subword tokenisation of BART and RoBERTa |
| **Checkpoint** | A saved set of model weights |
| **CI (continuous integration)** | Testing every change automatically when it is pushed |
| **Classification head** | The small layers on top of a model that turn its output into labels |
| **Class imbalance** | When some labels are much more common than others |
| **[CLS]** | BERT's special first token; its output is used for classification |
| **Compression** | Summary length ÷ source length |
| **Confidence** | Probability of the predicted class |
| **Confidence interval** | A range that likely contains the true value |
| **Confusion matrix** | Table of true labels against predicted labels |
| **Container** | One running copy of a Docker image, separate from the rest of the computer |
| **Contextual embedding** | A token vector that depends on the surrounding words |
| **Cross-attention** | Decoder attending to the encoder's outputs |
| **Cross-entropy** | Loss function used to train classifiers and language models |
| **Cross-site scripting (XSS)** | An attack that hides code in text shown on a web page |
| **CTranslate2** | C++ engine that runs transformers quickly on ordinary processors |
| **Data leakage** | Test examples slipping into the training data, which makes a score look too good |
| **Deduplication** | Removing near-identical articles |
| **Discriminative learning rates** | Different learning rates for different parts of a model |
| **Docker image** | An app packed with everything it needs to run |
| **Domain shift** | When a model meets text unlike what it was trained on |
| **Dropout** | Switching off random connections in training to reduce overfitting |
| **Early stopping** | Ending training when the held-back score stops improving |
| **Embedding** | Vector representation of a token |
| **Encoder / decoder** | Reads input into vectors / generates output tokens |
| **Epoch** | One pass through all the training examples |
| **Extractive summarisation** | Copying the most important sentences |
| **F1 / F-measure** | Harmonic mean of precision and recall |
| **Financial PhraseBank** | Labelled financial sentences used to train FinBERT |
| **FinBERT** | BERT adapted to financial text for 3-class sentiment; this project's first tone model |
| **Fine-tuning** | Further training a pre-trained model on a specific task |
| **FP16 / INT8** | 16-bit decimal / 8-bit whole number formats for weights |
| **GDELT** | Free index of world news, used here for company searches |
| **GIL** | Python's Global Interpreter Lock; released during I/O, so threads help with downloads |
| **GitHub Actions** | GitHub's service that runs checks on its own machines, used here for CI |
| **Gradient clipping** | Limiting the size of gradients so one batch can't cause a huge step |
| **Hallucination** | Generated content not supported by the source |
| **Health check** | A small regular request that shows whether an app is still answering |
| **Hold-out split** | Setting aside data for validation and testing |
| **Hyperparameter** | A setting chosen before training, such as the learning rate |
| **Inference** | Using a trained model to make predictions |
| **Jaccard similarity** | Intersection ÷ union of two sets |
| **JSON-LD** | Data inside a web page that describes it for programs: headline, date, sometimes the full article |
| **Layer freezing** | Keeping some layers unchanged during fine-tuning |
| **LCS** | Longest common subsequence (used by ROUGE-L) |
| **Lead-3** | Baseline summary: the first three sentences |
| **Learning rate** | How large a step each update takes |
| **Length bucketing** | Batching texts of similar length to waste less padding |
| **Logits** | Raw model scores before softmax |
| **LoRA** | Fine-tuning small added matrices instead of the original weights; not used here |
| **Macro F1** | The plain average of the F1 scores of all classes |
| **Multi-head attention** | Several attention operations in parallel |
| **Net score** | P(positive) − P(negative), from −1 to +1 |
| **N-gram blocking** | Forbidding repeated runs of n tokens while generating |
| **Novel bigrams** | Share of summary word pairs not in the source |
| **Number faithfulness** | Share of summary numbers found in the source |
| **Overfitting** | Memorising the training examples instead of learning the pattern |
| **Partial fine-tuning** | Training only some layers of a pre-trained model; the method used here |
| **PEFT** | Parameter-efficient fine-tuning, such as LoRA and adapters |
| **Precision / recall** | Correct share of output / covered share of reference |
| **Pre-training** | Self-supervised training on a large general corpus |
| **Quantisation** | Storing weights with fewer bits to save memory |
| **ReDoS** | An attack, or accident, where a certain text makes a search pattern take extremely long |
| **Regularisation** | Anything that discourages overfitting, such as dropout and weight decay |
| **RoBERTa** | BERT's design with better training and more text; this project's tone model, fine-tuned |
| **ROUGE** | Overlap-based summarisation metric (ROUGE-1, -2, -L) |
| **RSS** | A list of a site's newest stories, published for programs to read |
| **Self-attention** | Attention where a sequence attends to itself |
| **Seq2seq** | Model mapping an input sequence to an output sequence |
| **Shingle** | A run of n consecutive words |
| **Softmax** | Turns logits into probabilities that sum to 1 |
| **Stemming** | Reducing words to a root form so variants match |
| **Token / tokenisation** | Subword unit / splitting text into them |
| **Tone candle** | This app's chart mark: a story's tone (bar) and its sentence range (line) |
| **Transfer learning** | Reusing a model trained on one task for another |
| **Transformer** | Neural architecture built on self-attention |
| **Truncation** | Cutting input to the model's maximum length |
| **TTL cache** | Stored results that expire after a set time |
| **Validation set** | Held-back data for choosing between versions, separate from the test set |
| **Volume** | Storage outside a container that stays when the container is removed |
| **Warm-up** | Raising the learning rate gradually at the start of training |
| **Weight decay** | Pulling weights slightly towards zero to reduce overfitting |
| **WordPiece** | BERT's subword tokenisation |

---

## 15. Using the app: a guide for visitors

**Get a briefing**

1. Open the [live app](https://stockn.streamlit.app/).
2. Type a company or sector, or leave the box empty for the whole market. Use the everyday name: Nvidia, not NVDA.
3. Press **Get the briefing** and wait one to two minutes. If the app was asleep, the first one takes longer.
4. Start at the top: Market for the mood, Sectors for where it comes from.
5. Read **Before you decide**.
6. Open a headline to read the full article before relying on any figure.

**Use it for a decision**

1. Find out **what happened**: read the good and bad facts.
2. Read **the side you disagree with** first. If you like a company, start with its bad news.
3. Follow the warnings. A story with both good and bad news needs reading in full.
4. Check **what isn't here**: the share price, the valuation, and how much you can afford to lose.
5. Decide for yourself, or talk to a qualified adviser.

**Read the tone**

| Net tone | Mood shown |
|---|---|
| +0.25 or more | Positive |
| +0.08 to +0.25 | Cautiously positive |
| -0.08 to +0.08 | Neutral |
| -0.25 to -0.08 | Cautiously negative |
| -0.25 or less | Negative |
| Between -0.25 and +0.25, with at least 3 in 10 stories positive and 3 in 10 negative | Mixed |

The percentage beside a story is how sure the model is of its label. It is **not** a chance of the price moving.

**A walk through the sample report.** Press **Show a sample briefing** under Options and you get these ten
stories every time, which makes it a safe demo:

- Mood: positive, +0.46, from 7 positive, 2 negative and 1 neutral story.
- Sectors: Technology +0.48 and Energy & Commodities +0.71 are upbeat. Macro & Policy is close to balanced at +0.19.
- Story 4 is the clearest bad news: "Asian markets slide on weak China PMI", 96% negative. Its candle is a long bar
  with a very short line, so nearly every sentence agrees.
- Story 8 is labelled positive, but its line runs from -1.00 to +1.00. It has both kinds of news (oil prices jumped, airline
  shares fell), so read it before trusting the label.

**For a live demo:** open the app five minutes early and generate the report you plan to show. Asking for the
same thing again within 15 minutes is instant.

---

## 16. The design of the web page

The page went through three versions, which makes a good story about listening to feedback:

| Version | What it was | Why it changed |
|---|---|---|
| 1 | Streamlit's standard look, with a side panel, number boxes and emojis | It looked like every other demo |
| 2 | "TickerTone", a hand-drawn notebook based on a chart-reading poster | The handwriting wasn't serious enough for financial news |
| 3 | **StockN**, a plain dark research page | Current version, approved as a picture before it was built |

**What stayed from the poster:** the order, from the big picture down to the detail, and the candles.

**Decisions worth explaining:**

- **The name.** StockN is short for "stock news". The N sits in its own block, like a ticker symbol, and the line
  beside it starts with "Stock news", so new visitors understand it.
- **The font.** IBM Plex Sans, a plain font with clear numbers. A narrower version is used for headings.
- **Green and red only ever mean good and bad news.** Nothing else on the page uses them, not even buttons.
- **Thin lines instead of boxes.** Only "Before you decide" has a box, because it's the part to read first.
- **Settings sit in a menu.** Most visitors only need the search box and the button.
- **It never shows "buy" or "sell" as advice.**
- **Phones:** the columns stack, and each story's details move under its summary.

**Colours:** background `#14181B`, box `#1C2226`, text `#E4E8EA`, positive `#40B27F`, negative `#CF3F4C`,
neutral `#8E9490`. The green and red pass a colour-blindness check.

---

## 17. Presenting the project

**For a resume (full version):**

> **StockN: AI stock news briefings** | Python, PyTorch, Hugging Face Transformers, CTranslate2, Streamlit, Docker, GitHub Actions, pytest
> Live: stockn.streamlit.app | Code: github.com/shaeve/stock-summarizer
>
> - Built and deployed an end-to-end NLP pipeline that turns live market news into a one-page briefing: concurrent scraping, rule-based filtering, near-duplicate removal, BART abstractive summarisation and RoBERTa sentiment analysis.
> - Fine-tuned RoBERTa on 8,320 labelled finance posts by partial fine-tuning (6 of 12 encoder layers frozen, discriminative learning rates, AdamW with warm-up), raising accuracy from 72.0% (ready-made FinBERT) to 89.3% and macro F1 from 0.661 to 0.861 on 2,194 unseen posts.
> - Found and removed train/test leakage by excluding 194 test posts that resembled training data, and confirmed the gain with a paired bootstrap (95% interval: 15.3 to 19.3 points).
> - Benchmarked BART against a Lead-3 baseline on 63 finance-related CNN/DailyMail articles: ROUGE-1/2/L of 0.442/0.237/0.330 vs 0.405/0.201/0.269.
> - Cut BART's memory from 2.3 GB to 0.7 GB with post-training INT8 quantisation and no measurable ROUGE loss, fitting both models on a free 2.7 GB host.
> - Added hallucination checks for figures and currencies; the currency check caught all 42 injected errors with no false alarms on 177 summaries.
> - Containerised the app with Docker and set up CI with GitHub Actions: every push runs 200 automated tests on Python 3.11 and 3.14 and checks that the image builds and starts.

**Short version (three lines):**

> - Built and deployed StockN, a live NLP app that summarises market news with BART and scores its tone with a fine-tuned RoBERTa.
> - Raised tone accuracy from 72.0% to 89.3% (macro F1 0.661 to 0.861) with partial fine-tuning on 8,320 finance posts, tested on 2,194 unseen posts.
> - Cut BART's memory by about 70% with INT8 quantisation, added hallucination checks, and packaged it with Docker and CI (200 automated tests on every push).

**If there's no room for seven bullets,** keep the pipeline, the fine-tuning, the quantisation and the Docker and CI bullets. They show four different skills.

**Don't claim** that you trained the models from scratch (you fine-tuned RoBERTa's top layers), that it predicts prices, that
the app's article scores are 89.3% accurate (that figure is for short posts), that the ROUGE scores are for live news, or that the live app runs in Docker.

### 17.1 Every resume bullet explained

An interviewer will usually pick a word from a bullet and ask about it. For each bullet, this section gives the meaning, a short way to say it, and the
questions it invites. Practise the "say it" lines aloud, in your own words.

#### Bullet 1: the pipeline

> Built and deployed an end-to-end NLP pipeline that turns live market news into a one-page briefing: concurrent scraping, rule-based filtering,
> near-duplicate removal, BART abstractive summarisation and RoBERTa sentiment analysis.

**Say it:** "You type a company, or leave it empty for the whole market. The app collects recent articles, throws away the ones that aren't market news, removes
repeats, writes a short summary of each story, and scores how positive or negative each one is. Then it puts everything on one page, with links to the sources."

| Words in the bullet | What they mean here |
|---|---|
| **End-to-end** | Everything from fetching raw news to the finished page, not just a model in a notebook |
| **Deployed** | Anyone can open it at stockn.streamlit.app |
| **NLP** | Natural language processing: working with human text |
| **Concurrent scraping** | 8 article pages are downloaded at the same time |
| **Rule-based filtering** | Written rules decide what counts as market news. No model is involved |
| **Near-duplicate removal** | The same story from two sites is kept once, even if some words differ |
| **Abstractive summarisation** | BART writes new sentences. Copying existing sentences would be *extractive* |
| **Sentiment analysis** | RoBERTa labels text positive, negative or neutral |

**Q: Walk me through what happens when I press the button.**
It checks for a report from the last 15 minutes. If there isn't one, it reads RSS feeds, downloads the pages, cleans the text, filters, removes repeats, and keeps up to 12 stories.
BART summarises each one, RoBERTa scores the sentences, and rules combine the scores into a mood, sectors, and facts on each side.

**Q: Why threads, when Python has the global interpreter lock (GIL)?**
Downloading is mostly waiting for other servers. Python releases the lock while it waits, so threads do speed it up. For heavy calculation in Python itself, I'd use separate processes.

**Q: How do you detect near-duplicates?**
I take the first 80 words of each article and make every run of three words, called shingles. Two articles are compared with Jaccard similarity: shared shingles divided by all
shingles. At 0.5 or more, the second one is dropped.

**Q: Why rules for filtering and not a model?**
I had no labelled examples, and rules are fast and easy to explain: the page can show why a story was left out. The weakness is that rules miss unusual wording. With labels, I'd train a small classifier.

**Q: Why BART and RoBERTa?**
They suit different jobs. BART has an encoder and a decoder, so it can read and write, which a summary needs. RoBERTa has only an encoder, which suits labelling text.

**Q: What if a news site blocks you or is down?**
The feed's short description is used if it's long enough. If one source fails, others continue. If no live news can be reached at all, the page shows sample articles and clearly says so.

#### Bullet 2: the fine-tuning

> Fine-tuned RoBERTa on 8,320 labelled finance posts by partial fine-tuning (6 of 12 encoder layers frozen, discriminative learning rates, AdamW with
> warm-up), raising accuracy from 72.0% (ready-made FinBERT) to 89.3% and macro F1 from 0.661 to 0.861 on 2,194 unseen posts.

**Say it:** "The ready-made finance model got 72.0% on short finance posts. I looked at its mistakes, and most were neutral posts it called good or bad. So I trained the
top half of RoBERTa on labelled posts of that kind and kept the bottom half fixed. Accuracy went up to 89.3% on posts it had never seen."

| Words in the bullet | What they mean here |
|---|---|
| **Fine-tuned** | Continued training a model that already understands English, for one specific task |
| **Labelled** | People had already marked each post as positive, negative or neutral |
| **6 of 12 encoder layers frozen** | The lower half was not changed. The top half and a new classifier learned |
| **Discriminative learning rates** | 0.00003 for the existing layers and 0.0001 for the new classifier |
| **AdamW** | The method that updates the weights, with weight decay kept separate |
| **Warm-up** | The learning rate starts near zero and rises over the first 130 of 1,300 steps |
| **Accuracy** | Share of posts labelled correctly: 1,960 of 2,194 |
| **Macro F1** | The F1 of each label, averaged equally, so the small classes matter as much as neutral |

**Q: Is the comparison fair? FinBERT never saw this kind of text.**
Good point, and it's why I say "ready-made". FinBERT learned from formal news, and the test is short posts. When I fine-tuned FinBERT on the same posts, it reached 86.4%. So most of the gain, 14.4 points,
came with training on the right kind of text, and the last 2.9 with the RoBERTa setup.

**Q: Why freeze the lower layers?**
They hold general knowledge of language, which I want to keep. Freezing also means their output can be computed once and reused in every round, so I could train on a laptop in about 90 minutes.

**Q: Why these numbers, such as 6 layers and 0.00003?**
They are common starting values for models of this size, limited by what a laptop could do. I didn't run a full search, so better values may exist.

**Q: Where did the data come from?**
A public, MIT-licensed set of finance posts from Twitter, `zeroshot/twitter-financial-news-sentiment`. I trained on its training file and tested on its separate validation file, without the posts that resemble training posts.

**Q: Why report macro F1 as well as accuracy?**
About 66% of the test posts are neutral, so always answering "neutral" scores 66.1% accuracy. Its macro F1 would be only about 0.27, which exposes the trick.

**Q: Does 89.3% apply to your live app?**
Not directly. It's for short posts. The app averages several sentences from a news article, and I don't have labelled articles to measure that. It's the first thing I'd add.

**Q: How did you know when to stop?**
I ran five rounds and kept the second, which had the best macro F1 on 920 held-back posts. After that, training loss kept falling but the held-back score dropped, which is overfitting.

**Q: What does it still get wrong?**
It made 234 mistakes. In 123, a good or bad post was called neutral. In 96, a neutral post was called good or bad. Only 15 confused good with bad, the most serious kind.

#### Bullet 3: leakage and the bootstrap

> Found and removed train/test leakage by excluding 194 test posts that resembled training data, and confirmed the gain with a paired bootstrap (95% interval: 15.3 to 19.3 points).

**Say it:** "I checked that the test was honest. Some test posts were also in the training file. I removed the ones I found, and when a review showed that my check had missed some, I fixed it and left out every test post that began like a training post. Then I checked that the
improvement wasn't just luck in which posts were picked."

| Words in the bullet | What they mean here |
|---|---|
| **Leakage** | Test examples slipping into training, which makes a score look better than it is |
| **Excluding 194 test posts** | They start with the same six words as a post in the training file, so the test uses 2,194 of 2,388 posts |
| **Resembled** | Compared after removing links, tickers and punctuation. Before training, 53 exact copies, repeats and near-copies had been removed too: 9,543 posts became 9,240 |
| **Paired** | Both models are compared on the same posts |
| **Bootstrap** | Redrawing the test posts at random many times, to see how much the result moves |
| **95% interval** | The middle 95% of those results: a gain between 15.3 and 19.3 points |

**Q: How did you find the leak?**
I put both files in the same plain form (no links, lower case, words only) and looked for matches. 53 test posts were in the training file too.
A later review compared them again and found about 60 more, where one copy had a ticker such as `$TAP` in front.

**Q: Did the leak change your result?**
Barely. It was 89.6% on all 2,388 posts and is 89.3% on the 2,194 clean ones. I corrected it because the test should be beyond doubt, not because the score needed it.

**Q: Why not train again without those posts?**
Leaving them out of the test already makes the score honest, and it doesn't change the model that is live. The training code is fixed, so the next run will use the
cleaner split: 8,165 posts to train on and 903 held back.

**Q: Why the first six words?**
Many posts are templates with a different ending or link. Matching the start catches those, which an exact match would miss. The cost is that a few harmless posts were removed too.

**Q: Explain the bootstrap simply.**
Imagine writing each of the 2,194 results on a card. Draw 2,194 cards, putting each one back after drawing it, and work out the gain. Do it 50,000 times and look at the middle 95% of the answers.
If that range doesn't include zero, luck in choosing the posts doesn't explain the gain.

**Q: What does the interval not cover?**
Luck in training, because I used one random seed, and other kinds of text, because every post comes from the same source.

**Q: Which gain is 15.3 to 19.3?**
From the ready-made FinBERT to the final RoBERTa: 17.3 points. It fixed 484 mistakes and made 104 new ones.

#### Bullet 4: the summary benchmark

> Benchmarked BART against a Lead-3 baseline on 63 finance-related CNN/DailyMail articles: ROUGE-1/2/L of 0.442/0.237/0.330 vs 0.405/0.201/0.269.

**Say it:** "I compared BART's summaries with ones written by people. For news, simply copying the first three sentences is surprisingly good, so that's what I had to beat. BART beat it on all three scores."

| Words in the bullet | What they mean here |
|---|---|
| **Benchmark** | A test on public data with known answers, which anyone can repeat |
| **Baseline** | The simple method a model has to beat |
| **Lead-3** | The first three sentences of the article |
| **CNN/DailyMail** | A public set of news articles with human-written highlights |
| **ROUGE-1** | Overlap of single words with the human summary |
| **ROUGE-2** | Overlap of word pairs, so word order matters more |
| **ROUGE-L** | The longest run of words in the same order, with gaps allowed |

**Q: Isn't 0.442 low? It's under 50%.**
It isn't a percentage of correct answers. Two people summarising one article also choose different words. Strong published models score about 0.44 for ROUGE-1 on this data, so it's in the expected range.

**Q: Why only 63 articles?**
Most of that dataset is general news. Only 63 articles in its test set use at least three finance keywords, and I took all of them. It's small, so I added bootstrap ranges. For ROUGE-1 the gain is between 0.011 and 0.064, which is above zero.

**Q: Did BART see these articles in training?**
It was trained on the training part of CNN/DailyMail, and these come from the test part. So it's a fair test, but on a familiar kind of text. Live news may be harder.

**Q: What are ROUGE's weaknesses?**
It only counts matching words. A correct summary in different words scores low, and one wrong number barely changes the score. That's why I added the figure and currency checks.

**Q: Did you fine-tune BART?**
No. I used the published version and changed only how its weights are stored.

#### Bullet 5: the quantisation

> Cut BART's memory from 2.3 GB to 0.7 GB with post-training INT8 quantisation and no measurable ROUGE loss, fitting both models on a free 2.7 GB host.

**Say it:** "The model was too big for a free server. I stored its weights as 8-bit whole numbers instead of 32-bit decimals, which cut the memory by about 70%, and the benchmark showed no clear loss."

| Words in the bullet | What they mean here |
|---|---|
| **Quantisation** | Storing numbers with less precision |
| **INT8** | 8-bit whole numbers, from -127 to 127 here |
| **Post-training** | Done to the finished model, without more training |
| **No measurable ROUGE loss** | 0.442 against 0.445 on ROUGE-1. The small gap is within the noise |

**Q: How does it work?**
For each row of a weight matrix, find the largest value and divide 127 by it. That's the scale. Multiply each weight by it, round, and store the whole number. Dividing by the scale gives almost the original weight back.

**Q: Why isn't memory cut by exactly four times?**
The weights shrink about four times, from 1.6 GB to 0.4 GB. The program also needs working memory that doesn't shrink, so the total went from 2.3 to 0.7 GB.

**Q: Is it faster too?**
Usually, because processors handle several small whole numbers at once. My reason was memory, though.

**Q: Why CTranslate2 and not PyTorch's own quantisation?**
I tested PyTorch's 8-bit mode first and it produced nonsense for BART. CTranslate2 is built for this type of model and matched the original's scores.

**Q: Did anything go wrong?**
Yes. The first CTranslate2 output was poor, because BART expects every summary to begin with a special start token. Adding it fixed the problem. The lesson is to check the output, not only the memory.

**Q: Why isn't RoBERTa quantised too?**
It wasn't needed to fit. RoBERTa takes about 0.5 GB, and the whole app settles at about 1.4 GB. It would be a sensible next step, but I'd have to measure its accuracy again.

**Q: Did it really fit?**
In normal use, yes. In a Linux rehearsal limited to 2.7 GB, the first start peaked at 2.2 GB while converting BART, then stayed near 1.4 GB over several briefings. The live app did run out of memory once, though. That led me to a
bug in how it handled updates, explained in the last part of this section.

#### Bullet 6: the hallucination checks

> Added hallucination checks for figures and currencies; the currency check caught all 42 injected errors with no false alarms on 177 summaries.

**Say it:** "A summary that invents a number is dangerous in finance. So every figure is compared with the article. Once, the live app changed dollars to pounds and my first check missed it, so I added a second one and tested it by
swapping currencies on purpose."

| Words in the bullet | What they mean here |
|---|---|
| **Hallucination** | The model writes something the article doesn't say |
| **Injected errors** | Mistakes I put in on purpose, by swapping currency signs |
| **False alarm** | A correct summary flagged as wrong |

**Q: What happens when a check fails?**
A figure that isn't in the article gets a warning next to the summary. With a wrong currency, the summary isn't used and the article's first two sentences are shown.

**Q: Why treat them differently?**
A figure check can be wrong about harmless differences, such as "2.5 million" written as "2,500,000". A currency that differs from the article for the same number is almost always a real mistake.

**Q: What can these checks miss?**
A real number attached to the wrong thing, a wrong name, or "rose" instead of "fell". An inference model that compares each claim with the article would be the next step.

**Q: Does catching 42 of 42 mean it's perfect?**
No. Those were simple swaps that I made. It shows the check works on the kind of mistake it was built for.

#### Bullet 7: Docker and CI

> Containerised the app with Docker and set up CI with GitHub Actions: every push runs 200 automated tests on Python 3.11 and 3.14 and checks that the image builds and starts.

**Say it:** "I packed the app so it runs the same on any computer with Docker. And each time I push code, GitHub runs all my tests on two versions of Python, builds the image and checks that the page answers. So I find out
within minutes if a change broke something."

| Words in the bullet | What they mean here |
|---|---|
| **Containerised** | Packed with its Python version, packages and code into one Docker image |
| **CI** | Continuous integration: every change is tested automatically |
| **GitHub Actions** | GitHub's own service for running such checks |
| **Every push** | Each time new code is sent to the main branch, and on each pull request |
| **200 automated tests** | Small programs that check the code, run with one command |
| **Python 3.11 and 3.14** | The oldest and newest versions the project supports |

**Q: What do the 200 tests cover?**
Cleaning, filtering, fetching, tone rules, the checks, training helpers, the page itself, and the whole pipeline. The AI models are replaced by simple stand-ins, so the tests are quick and always give the same result.

**Q: Did adding this find any problems?**
All the tests passed, but running real briefings in the container showed something new: BART's wording isn't identical on Windows and Linux. I ran the 63-article benchmark on both. Only 14 summaries were
word for word the same, but the ROUGE scores matched within noise (0.449 on Linux, 0.442 on Windows). The tone scores of the sample briefing were identical. I publish the lower figures.

**Q: How do you know the Docker check itself works?**
At first it didn't, fully. It only asked whether the server answered, and Streamlit answers even when the app's code is broken, because that code runs only when somebody opens the page. A review pointed this out. Now the check runs the page's
code as well. I tested it by removing a file on purpose: the old check would have passed, and the new one failed.

**Q: Is this CI/CD, or only CI?**
Both parts exist, but they aren't joined. GitHub Actions does the testing. Streamlit does the deployment, whenever the main branch changes. Joining them, so that only tested code goes live, is the next step.

**Q: What would you need to run the image on AWS or Google Cloud?**
Push the image to a registry, then run it on a service that accepts containers, with at least 3 GB of memory and a disk for `/data`. I haven't done this, so I'd say "it's ready for that", not "it runs there".

#### Questions about the whole project

**Q: Isn't this just a ready-made dataset and a ready-made model?**
The posts I trained on are a public dataset, but the app itself works on live news. It collects stories from feeds, downloads pages with different layouts, removes junk and repeats, and copes with
sites that are slow, blocked or broken. And I didn't take the labelled data on trust: I found copies of test posts in the training file and removed them.

**Q: What limits did you have to work within, besides accuracy?**
Memory, time and cost. The free host gives about 2.7 GB, so I cut BART from 2.3 GB to 0.7 GB and checked that ROUGE didn't drop. A summary took about 1.5 seconds a story on the live host, and a whole briefing usually takes one to
two minutes. Hosting and news cost nothing. The price of that is a slow start after the app has been asleep, and one briefing at a time.

**Q: What was the hardest part?**
Keeping it running on a small free server. After one update, the live app went over its memory limit. I repeated real use on Linux and measured each case. Normal use was steady at 1.4 GB, but an update that arrived while a
briefing was being built left two sets of models in memory, and it reached 3.4 GB. Now an update waits for the briefing to finish, and the same test peaks at 1.5 GB. I couldn't see the live server's log, so I say
"this can cause it", not "this certainly did".

**Q: What did you do yourself, and what was ready-made?**
The two base models, the datasets and the libraries are public. The pipeline, filtering rules, fine-tuning, benchmarks, checks, page and deployment are this project's work.

**Q: Did you use AI tools to help you build it?**
Answer this truthfully. Say what you used them for, then show that you understand the result by explaining one decision, one number and one limit in detail.

**Q: What would you do differently?**
Label real articles at the start, so every change could be measured on the right kind of text, and watch the live app's memory from the first day.

### 17.2 A two-minute demo


1. Say the problem: too much market news, and much of it is noise or repeats.
2. Show a report you prepared. Go from Market to Sectors to **Before you decide**, and read one fact from each side.
3. Point at a candle with a long line and explain why one label isn't enough.
4. Open **Left out** to show the filter at work.
5. Open **Summary check** and explain the figure check: a wrong number is the worst mistake in finance.
6. Finish with the benchmark and one honest limit, such as the inflation headline.

---

## 18. The story of the project: what was done and why

### 18.1 Stage by stage

```mermaid
flowchart TD
    A["1. First version: it runs"] --> B["2. Rebuild: it can be trusted"]
    B --> C["3. Benchmark: it is measured"]
    C --> D["4. Deploy: anyone can use it"]
    D --> E["5. Redesign: it helps with decisions"]
    E --> F["6. Fine-tune: it is more accurate"]
    F --> G["7. Live checks: it catches its own mistakes"]
    G --> H["8. Review: its claims hold up"]
    H --> I["9. Automate: every change is checked"]
```

| Stage | Why it was needed | What was done | Result |
|---|---|---|---|
| **1. First version** | Prove the idea works | NewsAPI, BART, FinBERT, ROUGE against the article | A working script, with hidden bugs |
| **2. Rebuild** | Good stories were thrown away, summaries could land on the wrong article, and the key was in the code | One shared pipeline, whole-word filters, a safe place for the key, tests | Correct and testable |
| **3. Benchmark** | "It looks good" isn't evidence | 63 articles with human summaries, compared with Lead-3, with bootstrap ranges | BART ahead on all three scores |
| **4. Deploy** | A project nobody can open is easy to ignore | 8-bit BART, RSS and GDELT, a Linux rehearsal, Streamlit Cloud | Live and free |
| **5. Redesign** | It looked like every other demo and didn't say how it helps | The StockN page, tone chart, **Before you decide**, a visitor guide | A briefing with a purpose |
| **6. Fine-tune** | 72.0% was too low | Leakage check, FinBERT training, then RoBERTa | 86.4%, then 89.3% |
| **7. Live checks** | Real use shows what tests don't | A reload fix, freed memory, a currency check | An app that survives updates and catches wrong prices |
| **8. Review** | Fresh eyes find what the author misses | A review of the whole code: 20 findings fixed, a stricter accuracy test, full Economic Times articles | 89.3% that can be defended, and quotes that make sense alone |
| **9. Automate** | Tests only help if they are run, and the app was tied to one host | GitHub Actions on every push, a Docker image, every published model score checked again | Mistakes show up within minutes, and it can run anywhere |

**Why this order?** Each stage needed the one before it. Without tests, the rebuild could have broken things unnoticed. Without the
benchmark, there'd be no way to know that 8-bit BART was as good. Without a tone test, nobody would have seen the 72.0%.

### 18.2 The project before and after

| | First version | Now |
|---|---|---|
| News | NewsAPI, needs a key | RSS and GDELT, no key |
| Filter | Looked for letters inside words | Whole words, six kinds of check, repeats removed |
| BART | Full size, 2.3 GB | 8-bit, 0.7 GB |
| Tone model | Ready-made FinBERT, 72.0% | RoBERTa trained for this project, 89.3% |
| Mood | Counted labels | Average of confidence-weighted scores, with a "mixed" rule |
| Article text | Paragraphs only, with no limit on slow pages | Paragraphs, then JSON-LD, with a limit on time and size |
| Summary checks | ROUGE against the article | Also figures, their size (million or billion), currencies, and a human-written benchmark |
| Where it runs | One laptop | Online for anyone, or on a laptop |
| Tests | None | 200, run by GitHub on every push |
| Packaging | Setup by hand | Setup by hand, or one Docker image |

### 18.3 What changed since the earlier guide

**Corrected**

| The earlier guide said | Now |
|---|---|
| The reference-based benchmark hadn't been run, so don't claim BART beats Lead-3 | It has been run: BART is ahead on all three scores (section 10) |
| News comes from NewsAPI and needs a key | RSS feeds and GDELT, no key. NewsAPI is optional, for local use |
| Use DistilBART on a small host | The same BART in 8 bits, about 0.7 GB |
| BART is the slowest step | For company searches, finding the news is |
| The app has a side panel and four tabs | A search bar and five tabs, including a guide |
| The fetched news is cached for 15 minutes | Whole finished reports are, for all visitors |

**New**

- **Before you decide**: the clearest facts on both sides, and what to check (section 5, `insight.py`).
- The name StockN, the new design, the tone chart and the How to use page (sections 15 and 16).
- The live deployment and its measured results (sections 10 and 12).
- Quantisation and the bootstrap explained from the basics (sections 3.12 and 7.7).
- What is and isn't checked about the articles, and what hasn't been measured (sections 7.8 and 7.9).
- More bug stories, now 29 in total (section 9.2), and more interview questions (section 13).
- Resume lines and a demo script (section 17).
- **A tone model trained for this project**: 72.0% to 86.4% (FinBERT) to 89.3% (RoBERTa), with the full story in section 7.6.
- A check for wrong currencies in summaries (sections 7.3 and 9).
- A code review with 20 findings, all fixed, including a corrected accuracy (section 9.2, stories 20 to 23).
- A second review with 12 findings, all fixed, including a page that could freeze the app (section 9.2, stories 26 to 29).
- Full text from The Economic Times, and a limit on slow pages (section 9.2, stories 22 and 24).
- Quotes that name what they are about (section 9.2, story 25).
- 200 automated tests, run by GitHub Actions on every push (section 12).
- A Docker image (section 12), the reasons behind it (section 8.1, decision 14) and a resume bullet for both (section 17.1).
- 95% ranges for the tone model worked out again. The largest change was 0.1 points (section 7.6).
- **This edition:** architecture diagrams and a table of every component (section 4), strengths, weaknesses and alternatives
  of each model (section 3.13), the other options behind each big decision (section 8), the challenges (section 9.1), risks
  (section 11.4), the project's story (this section), the exact fine-tuning method (section 3.14), every method with its proper
  name (section 19), each resume bullet explained (section 17.1), and the plan for better models and more users (section 20).

### 18.4 Timeline

| Date | Step |
|---|---|
| May 2026 | First version |
| 3 December 2026 | Rebuilt pipeline, tests and the first guide |
| 25 December 2026 | Benchmark, 8-bit model, new news sources, live deployment, redesign as StockN, fine-tuned FinBERT |
| 26 December 2026 | Fine-tuned RoBERTa replaces FinBERT, currency check, memory fix, a review of the whole code with 20 fixes, full Economic Times articles, clearer quotes, and this extended guide |
| 27 December 2026 | Automatic tests on GitHub, a Docker image, all published model scores checked again, and a second code review with 12 fixes |

---

## 19. Every method used, with its proper name

This is the list to revise the night before. It follows the data from start to finish. Each row gives what the project does in plain words, the term
an interviewer would use, and where to find it.

### 19.1 Collecting the news

| What it does | Proper term | Where |
|---|---|---|
| Fetches, cleans and stores news in fixed steps | An **ETL-style pipeline** (extract, transform, load) | `pipeline.py` |
| Reads news lists that sites publish for programs | **RSS**, parsed as **XML** | `fetch_news.py` |
| Pulls the article text out of a web page | **Web scraping** with **HTML parsing** (BeautifulSoup) | `fetch_full_article` |
| Finds the main text by tag and paragraph length | **Heuristic content extraction** | `fetch_full_article` |
| Reads the article text a site publishes for programs | **Structured data extraction** from **JSON-LD** (schema.org's `articleBody`) | `_body_from_data` |
| Downloads 8 pages at once | **I/O-bound concurrency** with a **thread pool** | `scrape_items` |
| Takes one story from each feed in turn | **Round-robin** merging | `fetch_rss_items` |
| Waits 8, then 12 seconds when GDELT is busy | **Retry with increasing back-off** after **HTTP 429** (rate limiting) | `fetch_gdelt_items` |
| Uses the short description when a page fails | **Graceful degradation**, or a **fallback** | `scrape_items` |
| Finds the company's name as a whole word, with a check on capitals | **Rule-based entity matching** (not named entity recognition) | `_mentions` |

### 19.2 Cleaning and filtering

| What it does | Proper term | Where |
|---|---|---|
| Fixes `&amp;`, spaces and leftovers | **Text normalisation** | `clean_text` |
| Splits text at full stops with a pattern | **Rule-based sentence segmentation** | `split_sentences` |
| Drops cookie and sign-up lines | **Boilerplate removal** | `strip_boilerplate` |
| Matches whole words only | **Regular expressions** with **lookbehind and lookahead** | `_compile` |
| Decides if a story is market news | A **rule-based classifier** (keyword heuristics) | `is_financial_news` |
| Counts "share" and "shares" once | Light **singularisation** (not full stemming) | `_singular` |
| Finds copies of the same story | **Near-duplicate detection**: **word 3-gram shingles** and **Jaccard similarity**, threshold 0.5 | `deduplicate` |

### 19.3 Summarising

| What it does | Proper term | Where |
|---|---|---|
| Writes a short version in new sentences | **Single-document abstractive summarisation** | `summarizer.py` |
| Uses BART as it was published | **Inference with a pre-trained, already fine-tuned checkpoint** | `load_summarizer` |
| Splits text into pieces | **Subword tokenisation** (byte-level BPE) | the tokenizer |
| Cuts the article at 1,024 tokens | **Token-level truncation** | `generate` |
| Keeps the 4 best drafts while writing | **Beam search**, a **deterministic decoding** method, width 4 | `generate` |
| Discourages very short summaries | **Length penalty** (2.0) | `generate` |
| Never repeats three tokens in a row | **N-gram blocking** (`no_repeat_ngram_size=3`) | `generate` |
| Begins every summary with `<s>` | **Forced decoder prefix** (`target_prefix`) | `CTranslate2Bart` |
| Stores weights as 8-bit whole numbers | **Post-training quantisation**: INT8, symmetric, one scale for each row (section 3.12) | `convert_model.py` |
| Uses the first sentences if BART fails | **Extractive fallback** (Lead-2) | `lead_sentences` |

### 19.4 Scoring the tone

| What it does | Proper term | Where |
|---|---|---|
| Labels text positive, negative or neutral | **Sentiment analysis**, a **multi-class text classification** task | `sentiment.py` |
| Teaches RoBERTa from labelled posts | **Supervised partial fine-tuning**, a form of **transfer learning** (section 3.14) | `train_tone.py` |
| Turns raw scores into probabilities | **Softmax** over **logits** | `score_sentences` |
| Scores 16 sentences together | **Batched inference** with padding and an attention mask | `score_sentences` |
| Averages the sentences, headline counted twice | **Weighted averaging of probabilities**, similar to **soft voting** | `aggregate` |
| Positive minus negative | A **net sentiment** (polarity) score from -1 to +1 | `aggregate` |
| Skips "inflation rose" as good news | **Rule-based post-processing** | `quotable` |
| Skips "Its production fell" and "the company said" | A rule-based way around **coreference** (a word that refers to something named elsewhere) | `_leans_on_context` |
| Prefers a sentence that shares a word with the headline | **Lexical overlap** as a **relevance** signal, with a **stop-word list** | `_clearest`, `_about_headline` |

### 19.5 Turning scores into a briefing

| What it does | Proper term | Where |
|---|---|---|
| Averages the stories into one mood | **Aggregation** with fixed **thresholds** | `_mood` |
| Tags each story with sectors | **Keyword-based multi-label tagging** | `detect_sectors` |
| Quotes the clearest sentence on each side | **Extractive evidence selection** | `before_you_decide` |
| Shows what to be careful about | **Uncertainty communication**, based on rules | `before_you_decide` |

### 19.6 Measuring quality

| What it does | Proper term | Where |
|---|---|---|
| Compares BART with human-written summaries | **Reference-based evaluation** with ROUGE-1, ROUGE-2 and ROUGE-L (F1, with stemming) | `benchmark.py` |
| Compares BART with the first three sentences | An **extractive baseline** (Lead-3) | `benchmark.py` |
| Compares tone with "always neutral" | A **majority-class baseline** (66.1%) | `benchmark_tone.py` |
| Counts correct labels, and per label | **Accuracy, precision, recall, F1, macro F1, confusion matrix** | `benchmark_tone.py` |
| Gives a range around each result | **Percentile bootstrap, 95% confidence interval** (5,000 resamples for ROUGE, 2,000 for each accuracy, 50,000 for the gain between two models) | `bootstrap_range`, `accuracy_range` |
| Compares two systems on the same items | A **paired** bootstrap | `compare` |
| Keeps training and test posts apart | **Data leakage prevention** (decontamination) | `clean_split`, `unseen` |
| Checks how often it is right when very sure | **Accuracy at a confidence threshold**. A full **calibration** study wasn't done | `benchmark_tone.py` |
| Looks at which mistakes it makes | **Error analysis**, which revealed **domain shift** | section 7.6 |
| Finds figures that aren't in the article | A **rule-based faithfulness check** (hallucination detection) | `evaluation.py` |
| Swaps currency signs on purpose to test the check | **Fault injection** (synthetic errors) | section 9.2, story 17 |
| Changes one thing and compares (8-bit against 32-bit) | A **controlled comparison**, close to an **ablation** | section 10 |

### 19.7 Building and running the app

| What it does | Proper term | Where |
|---|---|---|
| One job for each file | **Modular design**, or **separation of concerns** | all files |
| Two ways to run BART behind one method | The **strategy pattern** (interchangeable back ends) | `summarizer.py` |
| Loads models only when first needed, then keeps them | **Lazy loading** and **memoisation** (`lru_cache`) | `load_summarizer` |
| The pipeline reports progress through a function it's given | A **callback**, which keeps it independent of the page | `run_pipeline` |
| Keeps reports for 15 minutes | A **cache with a time limit (TTL)** | `ReportStore` |
| Builds one report at a time | A **mutual exclusion lock** (mutex) | `one_at_a_time` |
| Makes an update wait for a report in progress | Preventing a **race condition** | `forget_old_modules` |
| Returns freed memory to the system | Reducing **heap fragmentation** (`malloc_trim`) | `give_back_memory` |
| Checks the cache before and after waiting | **Double-checked locking** | `build_report` |
| Writes the 8-bit model to a temporary folder, then renames it | An **atomic write** | `convert_model.py` |
| Converts BART in a separate program | **Process isolation**, to give memory back | `converted_model_path` |
| Loads new code without a restart | **Hot reloading**, by clearing the module cache | `refresh.py` |
| Shows web text without running it | **Output escaping**, which prevents **cross-site scripting (XSS)** | `ui.py` |
| Uses search patterns whose time grows in line with the text | Protection against **ReDoS** (regular expression denial of service) | `_plain` |
| Gives up on a page after 15 seconds or 3 MB | A **deadline** and a **size limit**, which protect against slow or endless answers | `_download` |
| Accepts only http and https links | An **allow-list** | `safe_url` |
| Fixes the exact RoBERTa version and limits package versions | **Version pinning**, for **reproducibility** | `config.py`, `requirements.txt` |
| Keeps settings and keys out of the code | **Environment-based configuration** and **secret management** | `config.py` |
| Updates the site after a push | **Continuous deployment** through Streamlit Cloud | section 12 |
| Packs the app with everything it needs | **Containerisation** with a **Docker image** | `Dockerfile` |
| Allows only listed files into the image | An **allow-list**, for **secret management** and a small **build context** | `.dockerignore` |
| Runs the container without admin rights | The **principle of least privilege** | `Dockerfile` |
| Asks the page every 30 seconds if it is alive | A **health check** | `Dockerfile` |
| Installs packages before copying the code | **Layer caching** | `Dockerfile` |

### 19.8 Testing

| What it does | Proper term |
|---|---|
| Tests one function at a time | **Unit tests** |
| Downloads from a small web site started by the test | An **integration test** with a local **test server** |
| Runs the whole pipeline with fake models | An **end-to-end test** with **stubs** (`monkeypatch`) |
| Runs one test on many examples | **Parametrised tests** |
| Adds a test for each bug found | **Regression tests** |
| Runs the real page without a browser | A **headless UI test** (Streamlit's `AppTest`) |
| Tries the deployment inside the host's limits first | A **staging rehearsal** |
| Runs all tests on every push | **Continuous integration (CI)** with GitHub Actions |
| Runs them on two versions of Python | A **build matrix** |
| Starts the Docker image and waits for its page | A **smoke test** |

### 19.9 Terms you should not use for this project

| Don't say | Because |
|---|---|
| "I trained BART" | It was used as published, then quantised |
| "I trained RoBERTa from scratch" | It was pre-trained by its authors. You fine-tuned its top half |
| "LoRA", "QLoRA", "RLHF" | None were used |
| "RAG" (retrieval-augmented generation) | Articles are fetched and summarised. No question-answering model looks things up |
| "Agents" or "LLM app" | It uses two task-specific transformers, in a fixed order |
| "Named entity recognition" | Companies and sectors are found with word matching |
| "Quantisation-aware training" | BART was quantised after training |
| "Real-time" | News is fetched when asked for, and a report can be up to 15 minutes old |
| "Predicts the market" | It describes the tone of news |
---

## 20. Future scope: better models, more users, production

Apart from the rows marked "Done" in 20.5, nothing in this section has been built. It's the plan, with the reason for each step and how to tell whether it worked. In an interview, say
"I would" and not "I did".

**The short answer:**

> "I'd do three things. First, label real news articles, because my test set is short posts and I can't improve what I can't measure. Second, process each article once
> in the background and store the result, so the work grows with the number of articles and not the number of users. Third, add monitoring, so I hear about a
> problem before a visitor does."

### 20.1 Making the tone model more accurate

In the order I'd try them, most useful first:

| Step | Why it should help | How to check |
|---|---|---|
| **1. Label 300 to 500 real news articles**, by two people | The current test is short posts, not articles. Everything below depends on this | Measure how often the two people agree (**Cohen's kappa**) |
| **2. Look at the labels in the current data** | Some are debatable, such as "slashes stake" marked neutral. **Label noise** limits any model | Relabel a sample of the mistakes and count how many were really mistakes |
| **3. Train on news sentences too**, such as Financial PhraseBank | Closes the gap between posts and news (**domain shift**) | Accuracy on the new article set |
| **4. Fix known weak spots** with extra examples of inflation, losses and debt | The model is unsure when a rising number is bad | A small **challenge set** with only these cases |
| **5. Handle class imbalance** with class weights or **focal loss** | Negative recall is the lowest, at 0.803 | Recall and macro F1 for each class |
| **6. Tune the settings** (learning rate, layers trained, rounds), with several seeds | Only common starting values were used | Held-back macro F1, average and spread over seeds |
| **7. Try stronger or finance-trained models**: DeBERTa-v3, RoBERTa-large, full fine-tuning, LoRA | More capacity | The same test, with a paired bootstrap |
| **8. Combine models** (an **ensemble**), then teach one small model to copy it (**knowledge distillation**) | Often adds accuracy, and distillation keeps it fast | Accuracy against time and memory |
| **9. Calibrate the confidence** (**temperature scaling**) | Scores are often too close to +1 or -1 | **Expected calibration error**, reliability chart |
| **10. Score each company separately** (**aspect-based sentiment**) | "Apple fell while Microsoft rose" gets one mixed score today | A test set labelled for each company |

**How much better could it get?** I wouldn't promise a number. At 89.3%, some of the remaining mistakes are probably label disagreements, so the realistic goal is
better results on **news articles**, not a slightly higher score on posts.

### 20.2 Making the summaries better

| Step | Why | How to check |
|---|---|---|
| Fine-tune BART or PEGASUS on financial news summaries, perhaps with LoRA | BART learned from general news | ROUGE and people's ratings, before and after |
| Check every claim with a **natural language inference (NLI)** model | Today only figures and currencies are checked | How many planted false claims it catches |
| Compare names in the summary with the article (**named entity recognition**) | Catches the wrong company or person | The same planted-error test |
| Write two summaries and keep the more faithful one (**reranking**) | Fewer mistakes without new training | Share of summaries with a flagged problem |
| Group articles about one event (**clustering**), then summarise the group (**multi-document summarisation**) | One entry instead of four similar ones | People's ratings |
| Ask people to rate accuracy and usefulness | ROUGE can't see meaning | Average rating and agreement |
| Test a large language model as a third option | Better writing, but costs more and can also invent | The same benchmark, plus cost for each briefing |

### 20.3 Better news and filtering

- **Measure the filter:** label 200 kept and 200 dropped articles, then work out its precision and recall.
- **Replace the weakest rules with a small classifier**, trained on those labels. Keep the rules as a safety net.
- **Find rewritten repeats** with **sentence embeddings** and **cosine similarity**, stored in a **vector index** such as FAISS.
- **Use a licensed news source.** RSS feeds are for personal use, and company searches are slow. This matters both legally and for speed.
- **Link companies to tickers** (**entity linking**), so "NVDA" and "Nvidia" find the same news.

### 20.4 Handling many users

**What happens now:** one server does everything while the visitor waits, one briefing at a time. In the Linux rehearsal a 12-story briefing took 58 seconds, so the
limit is **about 60 new briefings an hour**. Repeats within 15 minutes cost nothing.

**The main change: process each article once, not once per visitor.**

```mermaid
flowchart LR
    subgraph BG["In the background, all day"]
        S["Scheduler"] --> F["Fetch new<br/>articles"]
        F --> Q["Queue"]
        Q --> W1["Worker 1<br/>BART, RoBERTa"]
        Q --> W2["Worker 2<br/>BART, RoBERTa"]
        W1 --> DB["Database<br/>articles and results"]
        W2 --> DB
    end
    subgraph ON["When someone visits"]
        U["Visitors"] --> LB["Load balancer"]
        LB --> API["API servers<br/>no AI models"]
        API --> C["Cache"]
        C --> DB
    end
    M["Monitoring"] -.-> BG
    M -.-> ON
```

**Why this scales:** on the live host, a story took about 2 seconds (1.5 for the summary and 0.4 for the tone). So 1,000 new articles a day need about **half an hour of work in total**,
whether 10 or 100,000 people visit. A visit only reads stored results, which normally takes well under a second.

| Part | Job | Possible tool |
|---|---|---|
| **Scheduler** | Looks for new articles every few minutes | Cron, Airflow |
| **Message queue** | Holds waiting work, so a busy hour doesn't lose anything | Redis, RabbitMQ, SQS |
| **Workers** | Run the models. Add more when the queue grows (**horizontal scaling**, **autoscaling**) | Docker containers on Kubernetes or a cloud service |
| **Database** | Keeps articles, summaries, scores and history | PostgreSQL |
| **Cache** | Answers the most common requests from memory | Redis |
| **API** | Gives results to the page. Has no models, so it's small and quick (**stateless**) | FastAPI |
| **Load balancer** | Spreads visitors over several API servers | Nginx, or a cloud one |
| **Front end** | The page itself. Streamlit keeps a session for each visitor, which gets heavy | React or Next.js, with a **CDN** |

**Making each worker faster:** summarise several stories together (**batching**), sort them by length, use **ONNX Runtime** or CTranslate2 for RoBERTa as well, and use a graphics card only if the queue
keeps growing. On a processor, 8-bit models are usually the cheapest choice.

### 20.5 What production needs besides scale

| Area | What to add |
|---|---|
| **Monitoring** | Memory, errors, response time (**p50 and p95 latency**), queue length, and an alert when a limit is near |
| **Model monitoring** | Watch the mix of positive, negative and neutral labels, average confidence and flagged summaries. A sudden change suggests **data drift** or a broken feed |
| **Retraining** | A regular schedule, or when drift appears, always compared with the current model on a fixed test set |
| **Model registry** | Every model version with its data, settings and scores (MLflow, or Hugging Face) |
| **Safe releases** | Run a new model silently beside the old one (**shadow deployment**), then for a few visitors (**canary release**), with a quick way back (**rollback**) |
| **CI/CD** | **Done:** all tests on every push. **Next:** block a release if tests, accuracy or memory get worse |
| **Containers** | **Done:** a Docker image, checked on every push. **Next:** run the same image in production |
| **Reliability** | **Done:** a health check in the Docker image. **Next:** automatic restarts, time limits, and a **circuit breaker** that stops calling a news source that keeps failing |
| **Security** | **Rate limiting** for each visitor, HTTPS, keys in a secret manager, dependency updates |
| **Privacy** | No searches linked to a person, and old logs deleted |
| **Law** | News licences, clear "not financial advice" wording, and advice from a lawyer before adding signals or charging money |
| **Feedback** | A "this looks wrong" button. Each report becomes a new test case or training example (**human in the loop**) |

### 20.6 A realistic order

| Stage | Users | What to do |
|---|---|---|
| **Now** | A few at a time | One free server, one briefing at a time |
| **1. Reliable** | Tens | A small paid server running the Docker image, monitoring, releases blocked by failed tests (the tests already run), saved history |
| **2. Fast** | Hundreds | Background processing, a queue and a database, so visitors don't wait |
| **3. Better** | Hundreds | Labelled news articles, a retrained tone model, claim checking |
| **4. Large** | Thousands or more | Several workers and API servers, autoscaling, a licensed news source, a new front end |

**Why not build stage 4 now?** It costs money and time for users who don't exist yet. Building it early is called **over-engineering**.

### 20.7 Could it ever predict prices?

Only as a separate research project. It would need years of news with exact publishing times, matching prices, a test on later data the method never saw (**walk-forward
validation**), trading costs, and protection against **look-ahead bias** (using information that wasn't known yet). Most simple signals disappear under these checks, so the app makes no such claim.

### 20.8 Interview questions on this topic

**Q: How would you improve accuracy?**
Measure on the right data first. I'd label real news articles, then add news sentences to the training set, fix the weak spots I already know, and only then try larger models. Each step gets the same test and a
paired bootstrap.

**Q: How would you handle 100,000 users?**
Separate reading from processing. Workers summarise and score each article once and store it. Visitors only read from a cache and a database. The AI work then depends on the number of articles, not the number of users.

**Q: What if a big news day brings ten times more articles?**
They wait in the queue while more workers start. If they still can't keep up, I'd process the most searched companies first and show how old the results are.

**Q: How would you know the model is getting worse?**
There are no labels in live use, so I'd watch signals: the mix of labels, average confidence, flagged summaries and visitor reports. I'd also label a small random sample every month to get a true accuracy.

**Q: How would you release a new model safely?**
Test it offline against the current one, run it silently on live articles, give it to a few visitors, then everyone. The old version stays ready for a rollback.

**Q: Would you replace BART with a large language model?**
I'd test it on the same benchmark, with the same fact checks, and compare the cost of each briefing. If I processed each article only once, the cost might be acceptable. I wouldn't switch only because it's newer.

**Q: What would you do first with one month and a small budget?**
Move to a server with more memory, add monitoring, let failed tests block a release, process articles in the background, and label 300 articles.

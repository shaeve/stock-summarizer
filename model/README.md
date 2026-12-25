# Fine-tuned FinBERT layers

`finbert_top_layers.safetensors` holds the top 4 of FinBERT's 12 layers, its pooler and its classifier, in half
precision. `sentiment.py` loads the original FinBERT and lays these on top. `train_tone.py` made the file.

**Adapted from** [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) by Prosus AI (Dogu Araci,
[paper](https://arxiv.org/abs/1908.10063)), revision `0bc2ac1`.
**Change made:** those layers were trained further on 8,320 posts from
[zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT licence).

**Licence:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the same as FinBERT. You may share
and adapt this file for non-commercial use if you credit the authors and keep the same licence.

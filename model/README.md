# Fine-tuned RoBERTa layers

`roberta_top_layers.safetensors` holds the top 6 of RoBERTa's 12 layers and a new three-label classifier, in half
precision. `sentiment.py` loads the original RoBERTa and lays these on top. `train_tone.py` made the file.

**Adapted from** [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base)
([paper](https://arxiv.org/abs/1907.11692)), revision `e2da8e2`, MIT licence.
**Change made:** those layers were trained (partial fine-tuning, the lower half frozen) on 8,320 posts from
[zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT licence).

**Result:** 89.3% accuracy and a macro F1 of 0.861 on 2,194 posts that don't resemble any post in the training file.

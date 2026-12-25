# train_tone.py
"""Fine-tune RoBERTa to judge the tone of finance posts, on an ordinary laptop CPU.

Trains on the training split of zeroshot/twitter-financial-news-sentiment and never
looks at the validation split, which benchmark_tone.py uses as the test:

- Training posts that also appear in the test (or start the same way) are removed.
- A tenth of the training posts is held back to choose the best epoch.

Only the top 6 of its 12 layers and a new classifier are trained. The lower ones stay
frozen, so their output is worked out once and reused, which saves time and memory.

The result is an 86 MB file with just the trained layers, small enough for the GitHub repo.

    pip install -r requirements-dev.txt
    python train_tone.py           # about 90 minutes, writes model/roberta_top_layers.safetensors
    python benchmark_tone.py       # test it
"""
import argparse
import json
import os
import random
import re
import time

import config
from benchmark_tone import DATASET, LABELS, load_samples, report


def normalise(text: str) -> str:
    """Lower case, no links or punctuation, so that copies of a post compare equal."""
    return re.sub(r"[^a-z0-9$%.]+", " ", re.sub(r"https?://\S+", "", text.lower())).strip()


def start_of(text: str, words: int = 6) -> str:
    return " ".join(normalise(text).split()[:words])


def clean_split(texts: list, labels: list, test_texts: list, held_back: float = 0.1, seed: int = 0):
    """(train, dev) lists of (text, label): no repeats, and nothing that resembles a test post."""
    banned, seen, rows = {start_of(t) for t in test_texts}, set(), []
    for t, l in zip(texts, labels):
        key = normalise(t)
        if key and key not in seen and start_of(t) not in banned:
            seen.add(key)
            rows.append((t, l))
    random.Random(seed).shuffle(rows)
    # Posts that start the same way stay together, so the held-back tenth is really new too.
    starts = sorted({start_of(t) for t, _ in rows})
    dev_starts = set(random.Random(seed).sample(starts, int(len(starts) * held_back)))
    return ([r for r in rows if start_of(r[0]) not in dev_starts], [r for r in rows if start_of(r[0]) in dev_starts])


def batches(items: list, size: int, rng=None):
    """Indexes in batches of similar length, so little time is wasted on padding."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]) + (rng.random() * 6 if rng else 0))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(groups)
    return groups


def save_top_layers(model, frozen: int, path: str):
    """Write only what was trained, in half precision."""
    from safetensors.torch import save_file

    top = tuple(f"roberta.encoder.layer.{i}." for i in range(frozen, 12)) + ("classifier.",)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_file({k: v.half().contiguous() for k, v in model.state_dict().items() if k.startswith(top)}, path)


class TopLayers:
    """RoBERTa cut in two: a frozen bottom that runs once and a top that is trained."""

    def __init__(self, model, frozen: int):
        self.model, self.frozen = model, frozen
        self.embeddings, self.layers = model.roberta.embeddings, model.roberta.encoder.layer
        for p in model.parameters():
            p.requires_grad = False
        self.parts = list(self.layers[frozen:]) + [model.classifier]
        self.params = [p for m in self.parts for p in m.parameters()]
        for p in self.params:
            p.requires_grad = True

    def _run(self, layers, x, mask):
        import torch
        attention = (1.0 - mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        for layer in layers:
            x = layer(x, attention_mask=attention)
            x = x[0] if isinstance(x, tuple) else x
        return x

    def bottom(self, ids, mask):
        return self._run(self.layers[:self.frozen], self.embeddings(input_ids=ids), mask)

    def top(self, x, mask):
        return self.model.classifier(self._run(self.layers[self.frozen:], x, mask))


def main():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--frozen", type=int, default=6, help="how many of the 12 layers stay as they are")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-4, help="the classifier starts from nothing, so it learns faster")
    p.add_argument("--limit", type=int, default=None, help="use fewer posts, for a quick try")
    p.add_argument("--out", default=config.TONE_LAYERS)
    a = p.parse_args()
    torch.manual_seed(0)
    rng = random.Random(0)

    ds = load_dataset(DATASET, data_files={"train": "sent_train.csv"}, split="train")
    train, dev = clean_split(list(ds["text"]), [LABELS[i] for i in ds["label"]], load_samples()[0])
    if a.limit:
        train, dev = train[:a.limit], dev[:a.limit // 5]
    print(f"{len(train)} posts to train on, {len(dev)} held back", flush=True)

    base = {"pretrained_model_name_or_path": config.TONE_BASE, "revision": config.TONE_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(**base)
    model = AutoModelForSequenceClassification.from_pretrained(**base, num_labels=len(LABELS)).float().eval()
    order = list(LABELS)
    net = TopLayers(model, a.frozen)

    def encode(rows):
        """Run the frozen layers once and keep the result (half precision, to save memory)."""
        ids = tokenizer([t for t, _ in rows], truncation=True, max_length=96)["input_ids"]
        out = [None] * len(rows)
        with torch.no_grad():
            for group in batches(ids, 32):
                x = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids[i]) for i in group], batch_first=True,
                                                    padding_value=tokenizer.pad_token_id)
                mask = (torch.arange(x.shape[1])[None] < torch.tensor([len(ids[i]) for i in group])[:, None]).long()
                h = net.bottom(x, mask)
                if out[group[0]] is None and group[0] == batches(ids, 32)[0][0]:  # the two halves must equal the whole
                    whole = model(input_ids=x, attention_mask=mask).logits
                    assert torch.allclose(net.top(h, mask), whole, atol=1e-3), "splitting changed the model"
                for row, i in enumerate(group):
                    out[i] = h[row, :len(ids[i])].half().clone()
        return out, torch.tensor([order.index(l) for _, l in rows])

    def stack(features, group):
        x = torch.nn.utils.rnn.pad_sequence([features[i] for i in group], batch_first=True).float()
        mask = (torch.arange(x.shape[1])[None] < torch.tensor([len(features[i]) for i in group])[:, None]).long()
        return x, mask

    def evaluate(features, y):
        model.eval()
        guess = [None] * len(features)
        with torch.no_grad():
            for group in batches(features, 64):
                for i, g in zip(group, net.top(*stack(features, group)).argmax(-1).tolist()):
                    guess[i] = order[g]
        return report([order[i] for i in y.tolist()], guess)

    start = time.time()
    dev_x, dev_y = encode(dev)
    train_x, train_y = encode(train)
    print(f"Frozen layers done in {time.time() - start:.0f}s", flush=True)

    steps = a.epochs * len(batches(train_x, 32))
    optimiser = torch.optim.AdamW([{"params": [p for m in net.parts[:-1] for p in m.parameters()], "lr": a.lr},
                                   {"params": net.parts[-1].parameters(), "lr": a.head_lr}], weight_decay=0.01)
    warm = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    best, history = 0.0, []
    for epoch in range(1, a.epochs + 1):
        for part in net.parts:
            part.train()
        total = 0.0
        for group in batches(train_x, 32, rng):
            loss = torch.nn.functional.cross_entropy(net.top(*stack(train_x, group)), train_y[group])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.params, 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad()
            total += loss.item() * len(group)
        r = evaluate(dev_x, dev_y)
        history.append({"epoch": epoch, "loss": total / len(train_x), "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]})
        print(f"epoch {epoch}   held back: accuracy {r['accuracy']:.3f}, macro F1 {r['macro_f1']:.3f}, "
              f"loss {total / len(train_x):.3f}, {time.time() - start:.0f}s", flush=True)
        if r["macro_f1"] > best:
            best = r["macro_f1"]
            save_top_layers(model, a.frozen, a.out)
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/training_tone.json", "w") as f:
        json.dump({"settings": vars(a), "train": len(train), "held_back": len(dev), "history": history}, f, indent=2)


if __name__ == "__main__":
    main()

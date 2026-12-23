"""Learn two-fact verification, then adapt to three facts using LoRA."""

import argparse
import math
import random

import torch
from torch.nn.functional import cross_entropy

from verifylm.scratch.model import Decoder


# IDs 0..7 are entities, 8..15 values, 16 is CLAIM, 17 is VERDICT.
# 18, 19, 20 mean supported, contradicted and missing respectively.
def dataset(n_docs, facts, seed, device):
    if not 2 <= facts <= 7 or not 0 < n_docs <= math.comb(8, facts) * math.perm(
        8, facts
    ):
        raise ValueError("Invalid number of unique documents or facts")
    rng = random.Random(seed)
    rows, labels, seen = [], [], set()
    while len(seen) < n_docs:
        keys = rng.sample(range(8), facts + 1)
        vals = rng.sample(range(8, 16), facts)
        pairs = list(zip(keys, vals))
        doc = tuple(sorted(pairs))
        if doc in seen:
            continue
        seen.add(doc)
        context = [token for pair in pairs for token in pair]
        i = rng.randrange(facts)
        # Wrong and missing claims also use values present in the context.
        claims = [
            pairs[i],
            (keys[i], rng.choice([v for v in vals if v != vals[i]])),
            (keys[-1], vals[i]),
        ]
        for label, (key, val) in enumerate(claims):
            rows.append(context + [16, key, val, 17])
            labels.append(label)
    return torch.tensor(rows, device=device), torch.tensor(labels, device=device)


def logits(model, x):
    return model(x)[:, -1, 18:21]


@torch.no_grad()
def accuracy(model, data):
    x, y = data
    pred = torch.cat([logits(model, batch).argmax(1) for batch in x.split(128)])
    return round((pred == y).float().mean().item(), 4)


def fit(model, data, steps, lr):
    x, y = data
    params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable parameters", sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=lr)
    for step in range(steps):
        idx = torch.randint(len(y), (64,), device=y.device)
        loss = cross_entropy(logits(model, x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print(step + 1, round(loss.item(), 4), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = Decoder().to(args.device)
    fit(model, dataset(1200, 2, 1, args.device), args.steps, 0.003)
    # Each document contributes three consecutive rows. Split only between documents.
    x, y = dataset(2000, 3, 2, args.device)
    train, valid, test = (
        (x[:4500], y[:4500]),
        (x[4500:5250], y[4500:5250]),
        (x[5250:], y[5250:]),
    )
    print("Base validation accuracy", accuracy(model, valid))
    base_score = accuracy(model, test)
    torch.save(model.state_dict(), "base.pt")
    model.adapt()
    fit(model, train, args.steps, 0.005)
    print("LoRA validation accuracy", accuracy(model, valid))
    print("Held-out accuracy | base", base_score, "| LoRA", accuracy(model, test))
    torch.save(
        {k: p.detach() for k, p in model.named_parameters() if p.requires_grad},
        "adapter.pt",
    )


if __name__ == "__main__":
    main()

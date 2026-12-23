"""Exploratory check of threshold calibration using leave-one-article-out scoring."""

import argparse
import json

import torch
from torch.nn.functional import normalize

from verifylm.qwen.evidence import prepare
from verifylm.qwen.study import experiment, probe, summarize


def crossfit(h, err, groups):
    scores = torch.empty_like(err)
    for group in groups.unique():
        keep = groups != group
        if not keep.any():
            raise ValueError("Need at least two validation articles")
        w, b = probe(h[keep], err[keep])
        scores[~keep] = normalize(h[~keep]) @ w + b
    return scores.median()


def audit(d):
    n = d["n"]
    rows = prepare(n)["validation"]
    assert [r["id"] for r in rows] == d["ids"][2 * n : 3 * n]
    titles = sorted({r["article"] for r in rows})
    groups = torch.tensor([titles.index(r["article"]) for r in rows])
    x, y = d["x"][2 * n :], d["y"][2 * n :]
    results = []
    for seed in [7, 19, 42]:
        report, p = experiment(d, seed)
        primary = (x[:, 0, -1] @ p["heads"][3].T).softmax(1)
        other = (x[n:, 1, -1] @ p["heads"][4].T)[:, [1, 0, 2]].softmax(1)
        errors = (primary.argmax(1) != y).float()
        threshold = crossfit(x[:n, 0, 1], errors[:n], groups)
        score = normalize(x[n:, 0, 1]) @ p["w"] + p["b"]
        route = score > threshold
        verified = torch.where(route[:, None], other, primary[n:])
        before = errors[n:].bool()
        after = other.argmax(1) != y[n:]
        results.append(
            dict(
                seed=seed,
                original_threshold=float(p["threshold"]),
                original_calls=report["online_calls"],
                crossfit_threshold=float(threshold),
                crossfit_calls=int(route.sum()),
                crossfit=summarize(verified, y[n:]),
                always_fixes=int((before & ~after).sum()),
                always_breaks=int((~before & after).sum()),
                both_wrong=int((before & after).sum()),
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache")
    torch.set_num_threads(2)
    print(
        json.dumps(audit(torch.load(p.parse_args().cache, weights_only=True)), indent=2)
    )

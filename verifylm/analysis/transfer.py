"""Isolate precision changes with the native heads and probe held fixed."""

import argparse
import json

import torch
from torch.nn import functional as F

from verifylm.qwen.study import experiment, probe, rank_metrics, summarize


def compare(src, dst):
    if src["digest"] != dst["digest"] or src["ids"] != dst["ids"]:
        raise ValueError("Mismatch between cached questions")
    n = src["n"]
    x = dst["x"][-2 * n :, 0]
    y = dst["y"][-2 * n :]
    output = []
    for seed in [7, 19, 42]:
        baseline, policy = experiment(src, seed)
        p = (x[:, -1] @ policy["heads"][3].T).softmax(1)
        err = (p.argmax(1) != y).float()
        h = x[:, 1]
        w, b = probe(h[:n], err[:n])
        frozen = F.normalize(h[n:]) @ policy["w"] + policy["b"]
        refit = F.normalize(h[n:]) @ w + b
        output.append(
            {
                "seed": seed,
                "native": baseline["metrics"]["dpo"],
                "transfer": summarize(p[n:], y[n:]),
                "original_probe": baseline["ranking"]["layer16"],
                "frozen_probe": rank_metrics(frozen, err[n:]),
                "refit_probe": rank_metrics(refit, err[n:]),
            }
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--to", choices=["int8", "nf4"], default="int8")
    args = p.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            compare(
                *[
                    torch.load(f"runs/{k}-{args.n}.pt", weights_only=True)
                    for k in ("native", args.to)
                ]
            ),
            indent=2,
        )
    )

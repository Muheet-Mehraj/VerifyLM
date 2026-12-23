"""Summarize the fixed test set with paired article bootstrap intervals."""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from verifylm.qwen.evidence import prepare


def interval(rows, results):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        changes = []
        for seed in results:
            p = seed["predictions"][i]
            assert row["id"] == p["id"]
            changes.append(
                int(p["final"] == p["truth"]) - int(p["initial"] == p["truth"])
            )
        groups[row["article"]].append(statistics.mean(changes))
    rng = random.Random(74)
    values = list(groups.values())
    draws = sorted(
        statistics.mean(x for g in rng.choices(values, k=len(values)) for x in g)
        for _ in range(2000)
    )
    return len(groups), draws[49], draws[1949]


def render(path):
    data = json.loads(path.read_text())
    results = data["results"]
    n = data["n"]
    test = prepare(n)["test"]
    articles, low, high = interval(test, results)
    lines = [
        f"# Qwen pilot · {data['precision']} on {data['device']}",
        "",
        f"{2 * n} training, {n} validation and {n} test questions from disjoint articles. Test spans {articles} articles. Values average three head initializations on identical data. Calls count prompt evaluations per question.",
        "",
        "| Policy | Accuracy | Macro-F1 | Brier ↓ | ECE ↓ | Answered | Calls |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def avg(k, metric):
        return statistics.mean(s["metrics"][k][metric] for s in results)

    for k in results[0]["metrics"]:
        vals = [avg(k, v) for v in ["acc", "macro_f1", "brier", "ece", "coverage"]]
        calls = (
            1
            if k in ["zero", "sft", "extra_sft", "dpo"]
            else 2
            if k == "always"
            else 1 + statistics.mean(r["online_calls"] for r in results) / n
            if k == "online"
            else 1 + (n // 2) / n
        )
        lines.append(
            "| "
            + k
            + " | "
            + " | ".join(f"{v:.3f}" for v in vals)
            + f" | {calls:.2f} |"
        )
    lines += [
        "",
        "## Does a second opinion help?",
        "",
        f"Online minus DPO accuracy was {100 * (avg('online', 'acc') - avg('dpo', 'acc')):+.1f} percentage points. The paired 95% article bootstrap interval was [{low * 100:+.1f}, {high * 100:+.1f}] points across 2,000 resamples. It describes sampling variability conditional on these models. With few articles it is approximate.",
        "",
        "| Error signal | AUROC ↑ | AURC ↓ |",
        "|---|---:|---:|",
    ]
    for k in results[0]["ranking"]:
        vals = []
        for m in ["auroc", "aurc"]:
            v = [s["ranking"][k][m] for s in results if s["ranking"][k][m] is not None]
            vals.append(f"{statistics.mean(v):.3f}" if v else "undefined")
        lines.append(f"| {k} | {' | '.join(vals)} |")
    lines += [
        "",
        "## Online routing by seed",
        "",
        "| Seed | Second calls | Corrected | Made wrong |",
        "|---|---:|---:|---:|",
    ]
    for r in results:
        pairs = [
            (p["initial"] == p["truth"], p["final"] == p["truth"])
            for p in r["predictions"]
        ]
        lines.append(
            f"| {r['seed']} | {r['online_calls']} | {pairs.count((False, True))} | {pairs.count((True, False))} |"
        )
    lines += [
        "",
        "## Reading the table",
        "",
        "Zero uses raw label logits. SFT and extra SFT use 24 and 36 updates. DPO uses 24 SFT plus 12 preference updates. Always replaces the first answer with the independent adapter’s reordered answer. Entropy, confidence, layer probes and random route half the batch. Online uses the validation median of the layer 16 error score. A routed answer can change to insufficient evidence. Answered is the fraction choosing A or B. ECE uses five equal-width confidence bins. Brier sums squared errors across all three classes. Lower AURC means fewer errors among retained answers as coverage grows.",
        "",
        "The offline study caches both views for every question. Calls are simulated policy costs, not measured speedups. The interactive demo executes the selected calls.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    path.with_suffix(".md").write_text(render(path))

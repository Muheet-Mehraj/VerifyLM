"""One-token preference learning and selective second opinions on cached states."""

import argparse
import copy
import json

import torch
from torch import nn
from torch.nn import functional as F

from verifylm.scratch.evaluate import metrics
from verifylm.scratch.model import LoRA


def dpo(policy, ref, y, bad, beta=0.2):
    # Single-token log probability differences cancel the log partition.
    i = torch.arange(len(y))
    delta = policy - ref.detach()
    return -F.logsigmoid(beta * (delta[i, y] - delta[i, bad])).mean()


def fit(head, x, y, steps=24, preference=False):
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    ref = head(x).detach()
    bad = ref.masked_fill(F.one_hot(y, 3).bool(), -torch.inf).argmax(1)
    for _ in range(steps):
        scores = head(x)
        loss = dpo(scores, ref, y, bad) if preference else F.cross_entropy(scores, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


def make_heads(data, seed):
    torch.manual_seed(seed)
    w = data["w"]
    base = nn.Linear(w.shape[1], 3, bias=False)
    base.weight.data.copy_(w)
    adapter = LoRA(copy.deepcopy(base), rank=2, alpha=2)
    n = data["n"] * 2
    x, y = data["x"][:n, :, -1], data["y"][:n]
    gen = fit(copy.deepcopy(adapter), x[:, 0], y)
    swap = torch.tensor([1, 0, 2])
    verifier = fit(copy.deepcopy(adapter), x[:, 1], swap[y])
    pref = fit(copy.deepcopy(gen), x[:, 0], y, 12, True)
    extra = fit(copy.deepcopy(gen), x[:, 0], y, 12)
    return [base, gen.merged(), extra.merged(), pref.merged(), verifier.merged()]


def risk_signals(p):
    return {
        "entropy": -(p * p.clamp_min(1e-10).log()).sum(1),
        "confidence": 1 - p.max(1).values,
    }


def probe(h, err):
    # Ridge regression in the dual is cheap when n << hidden dimension.
    z = F.normalize(h)
    a = torch.linalg.solve(z @ z.T + 0.05 * torch.eye(len(z)), err - err.mean())
    return z.T @ a, err.mean()


def summarize(p, y):
    pred = p.argmax(1)
    cm, acc, f1 = metrics(pred, y)
    conf = p.max(1).values
    correct = (pred == y).float()
    ece = sum(
        abs((conf - correct)[(conf * 5).long().clamp_max(4) == i].sum())
        for i in range(5)
    ) / len(y)
    keep = pred != 2
    return dict(
        acc=acc,
        macro_f1=f1,
        ece=float(ece),
        brier=float(((p - F.one_hot(y, 3)) ** 2).sum(1).mean()),
        coverage=float(keep.float().mean()),
        answered_accuracy=float(correct[keep].mean()) if keep.any() else None,
        confusion=cm.tolist(),
    )


def rank_metrics(score, err):
    a, b = score[err.bool()], score[~err.bool()]
    diff = a[:, None] - b
    auc = (
        float(((diff > 0).float() + 0.5 * (diff == 0)).mean()) if diff.numel() else None
    )
    risks = err[score.argsort()].cumsum(0) / torch.arange(1, len(err) + 1)
    return {"auroc": auc, "aurc": float(risks.mean())}


def experiment(data, seed):
    heads = make_heads(data, seed)
    n = data["n"]
    x = data["x"][2 * n :]
    y = data["y"][2 * n :]
    with torch.no_grad():
        base, gen, extra, pref = [head(x[:, 0, -1]).softmax(-1) for head in heads[:4]]
        second = heads[-1](x[:, 1, -1])[:, [1, 0, 2]].softmax(-1)
    # Learn error scores on validation only, after freezing both policies.
    err = (pref.argmax(1) != y).float()
    signals = risk_signals(pref)
    saved = {}
    for layer, k in enumerate([8, 16, 24]):
        h = x[:, 0, layer]
        w, b = probe(h[:n], err[:n])
        signals[f"layer{k}"] = F.normalize(h) @ w + b
        if k == 16:
            saved = dict(w=w, b=b, threshold=signals["layer16"][:n].median())
    test = y[n:]
    methods = {
        key: summarize(p[n:], test)
        for key, p in zip(
            ["zero", "sft", "extra_sft", "dpo", "always"],
            [base, gen, extra, pref, second],
        )
    }
    ranks = {k: rank_metrics(v[n:], err[n:]) for k, v in signals.items()}
    signals["random"] = torch.rand(2 * n, generator=torch.Generator().manual_seed(seed))
    # Offline fixed-count routing sees only first-pass scores for the test batch.
    for k, v in signals.items():
        route = torch.zeros(n, dtype=torch.bool)
        route[v[n:].topk(n // 2).indices] = True
        methods[k] = summarize(torch.where(route[:, None], second[n:], pref[n:]), test)
    route = signals["layer16"][n:] > saved["threshold"]
    final = torch.where(route[:, None], second[n:], pref[n:])
    methods["online"] = summarize(final, test)
    saved.update(
        heads=torch.stack([m.weight.detach() for m in heads]),
        precision=data["precision"],
    )
    predictions = [
        dict(
            id=i,
            truth=int(t),
            initial=int(a),
            second=int(b),
            routed=bool(r),
            final=int(f),
        )
        for i, t, a, b, r, f in zip(
            data["ids"][-n:],
            test,
            pref[n:].argmax(1),
            second[n:].argmax(1),
            route,
            final.argmax(1),
        )
    ]
    return dict(
        seed=seed,
        metrics=methods,
        ranking=ranks,
        online_calls=int(route.sum()),
        predictions=predictions,
    ), saved


def run(n, precision):
    torch.set_num_threads(2)
    key = f"{precision}-{n}"
    data = torch.load(f"runs/{key}.pt", weights_only=True)
    results = []
    for seed in (7, 19, 42):
        row, state = experiment(data, seed)
        if seed == 7:
            from safetensors.torch import save_file

            state.pop("precision")
            state["heads"] = state["heads"] - data["w"]
            save_file(
                state,
                f"runs/policy-{key}.safetensors",
                metadata={"precision": precision, "digest": data["digest"]},
            )
        results.append(row)
    for k in row["metrics"]:
        vals = [r["metrics"][k]["acc"] for r in results]
        print(k, *[round(x, 3) for x in vals])
    with open(f"runs/report-{key}.json", "w") as f:
        json.dump(
            dict(
                n=n,
                precision=precision,
                device=data["device"],
                digest=data["digest"],
                results=results,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--precision", default="native")
    run(**vars(p.parse_args()))

"""Run the online routing policy interactively or benchmark one prompt at a time."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from verifylm.qwen.encode import features, load
from verifylm.qwen.evidence import UNKNOWN, prepare


class Assistant:
    def __init__(self, key):
        torch.set_num_threads(2)
        from safetensors.torch import load_file

        path = Path(f"runs/policy-{key}.safetensors")
        if not path.exists():
            path = Path("reports") / path.name
        self.policy = load_file(str(path))
        self.tok, self.net, base = load(key.split("-")[0])
        self.policy["heads"] += base

    def answer(self, context, question, a, b, mode="adaptive"):
        row = dict(context=context, question=question, options=[a, b])
        if (
            not all(s.strip() for s in (context, question, a, b))
            or a.strip() == b.strip()
        ):
            raise ValueError("Supply a passage, a question and two distinct choices")
        if len(self.tok.encode(context + question + a + b)) > 768:
            raise ValueError("Use fewer than 768 input tokens")
        start = time.perf_counter()
        states = features(self.tok, self.net, [row], False)[0]
        p = self.policy
        risk = float(F.normalize(states[1], dim=0) @ p["w"] + p["b"])
        first = p["heads"][:4] @ states[-1]
        choices = [a, b, UNKNOWN]
        active = mode == "always" or (
            mode == "adaptive" and risk > float(p["threshold"])
        )
        pred = int(first[-1].argmax())
        if active:
            other = features(self.tok, self.net, [row], True)[0, -1]
            pred = int((p["heads"][4] @ other)[[1, 0, 2]].argmax())
        return {
            "answer": choices[pred],
            "choice": "ABC"[pred],
            "second_pass": active,
            "risk_score": round(risk, 4),
            "threshold": round(float(p["threshold"]), 4),
            "first_pass": {
                k: choices[int(v.argmax())]
                for k, v in zip(["base", "sft", "extra_sft", "dpo"], first)
            },
            "milliseconds": round(1000 * (time.perf_counter() - start), 1),
        }


def benchmark(app, key, count):
    rows = prepare(int(key.split("-")[-1]))["test"][:count]

    def run(r):
        return app.answer(r["context"], r["question"], *r["options"])

    run(rows[0])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    results = [run(r) for r in rows]
    times = torch.tensor([r["milliseconds"] for r in results])
    output = dict(
        examples=len(rows),
        adaptive_calls=sum(r["second_pass"] for r in results),
        p50_ms=float(times.median()),
        p95_ms=float(times.quantile(0.95)),
        peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available()
        else None,
        rows=results,
    )
    print({k: v for k, v in output.items() if k != "rows"})
    Path(f"runs/bench-{key}.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", default="int8-24")
    parser.add_argument("--benchmark", type=int, default=0)
    args = parser.parse_args()
    assistant = Assistant(args.key)
    if args.benchmark:
        benchmark(assistant, args.key, args.benchmark)
    else:
        import gradio as gr

        gr.Interface(
            assistant.answer,
            inputs=[
                gr.Textbox(lines=6, label="Evidence"),
                "text",
                "text",
                "text",
                gr.Radio(["adaptive", "always", "never"], value="adaptive"),
            ],
            outputs="json",
            title="VerifyLM • Evidence check",
            description="Pick between two candidate answers or abstain. Higher probe scores trigger a second pass. Scores are not probabilities.",
            examples=[
                [
                    "The company reported revenue of $12 million in 2023 and $10 million in 2022.",
                    "What was revenue in 2023?",
                    "$12 million",
                    "$10 million",
                    "adaptive",
                ]
            ],
        ).launch(share=False)

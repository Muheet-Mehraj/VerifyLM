"""Optional Qwen attention adaptation for free GPUs. Checkpoint each epoch."""

import argparse
import json
from pathlib import Path

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from torch.nn import functional as F

from verifylm.qwen.encode import load
from verifylm.qwen.evidence import prepare, prompt
from verifylm.qwen.study import summarize


def attach(net, rank, targets):
    return get_peft_model(
        net,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
        ),
    )


def score(net, weights, inputs):
    h = net(**inputs, use_cache=False).last_hidden_state[:, -1].float()
    return F.linear(h, weights)


def main(n, rank, precision, seed, epochs, targets):
    if not torch.cuda.is_available():
        raise RuntimeError("Use the GPU runtime for this experiment")
    torch.manual_seed(seed)
    splits = prepare(n)
    tok, net, weights = load(precision)
    weights = weights.cuda()
    if precision == "nf4":
        net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=False)
    net.enable_input_require_grads()
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = attach(
        net,
        rank,
        ["q_proj", "v_proj"]
        + (["gate_proj", "up_proj", "down_proj"] if targets == "all" else []),
    )
    model.print_trainable_parameters()
    directory = Path(f"runs/attention-{precision}-{targets}-r{rank}-n{n}-seed{seed}")
    directory.mkdir(exist_ok=True)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    checkpoint = directory / "training.pt"
    start = 0
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, ck["params"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["epoch"]

    def batch(rows):
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": prompt(r)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in rows
        ]
        inputs = tok(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = score(model, weights, inputs)
        return logits.float(), torch.tensor([r["label"] for r in rows], device="cuda")

    @torch.no_grad()
    def evaluate(rows):
        model.eval()
        chunks = [batch(rows[i : i + 2]) for i in range(0, len(rows), 2)]
        logits, y = [torch.cat(v).cpu() for v in zip(*chunks)]
        return summarize(logits.softmax(-1), y)

    for epoch in range(start, epochs):
        model.train()
        order = torch.randperm(
            2 * n, generator=torch.Generator().manual_seed(seed + epoch)
        )
        for group in order.split(8):
            opt.zero_grad(set_to_none=True)
            for idx in group.split(2):
                scores, y = batch([splits["train"][int(i)] for i in idx])
                scaler.scale(
                    F.cross_entropy(scores, y, reduction="sum") / len(group)
                ).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        print("validation", epoch + 1, evaluate(splits["validation"]))
        temp = directory / "pending.pt"
        torch.save(
            dict(
                params=get_peft_model_state_dict(model),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch + 1,
            ),
            temp,
        )
        temp.replace(checkpoint)
    model.save_pretrained(directory)
    report = evaluate(splits["test"])
    report["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20
    (directory / "test.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--precision", choices=["native", "nf4"], default="nf4")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--targets", choices=["qv", "all"], default="qv")
    main(**vars(p.parse_args()))

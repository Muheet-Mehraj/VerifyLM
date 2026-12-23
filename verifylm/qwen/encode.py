"""Cache prompt features. Only the last position is needed for constrained QA."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from verifylm.qwen.evidence import prepare, prompt

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def load(precision):
    name = os.getenv("VERIFYLM_MODEL", MODEL)
    tok = AutoTokenizer.from_pretrained(name, revision=REV, padding_side="left")
    device = "cuda" if torch.cuda.is_available() and precision != "int8" else "cpu"
    opts = dict(
        revision=REV, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    if precision == "nf4":
        if device != "cuda":
            raise RuntimeError("NF4 needs CUDA")
        from transformers import BitsAndBytesConfig

        opts.update(
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
        )
    llm = AutoModelForCausalLM.from_pretrained(name, **opts).eval()
    ids = [tok.encode(s, add_special_tokens=False) for s in "ABC"]
    assert all(len(v) == 1 for v in ids)
    weights = llm.lm_head.weight.detach()[[v[0] for v in ids]].float().cpu().clone()
    model = llm.model
    if precision == "nf4":
        # PEFT reads the flag from the module passed to get_peft_model.
        # Transformers sets it on the outer causal LM, which we discard.
        model.is_loaded_in_4bit = llm.is_loaded_in_4bit
    if precision == "int8":
        torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
    elif precision != "nf4":
        model.to(device)
    return tok, model, weights


@torch.no_grad()
def features(tok, model, rows, check):
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": prompt(r, check)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    inputs = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    out = model(**inputs, use_cache=False, output_hidden_states=True)
    return (
        torch.stack([out.hidden_states[i][:, -1] for i in (8, 16, 24)], 1)
        .float()
        .cpu()
        .contiguous()
    )


def cache(n, precision, batch):
    torch.set_num_threads(2)
    if batch < 1 or n % batch:
        raise ValueError("Batch size must divide n to keep splits independent")
    splits = prepare(n)
    rows = sum(splits.values(), [])
    digest = hashlib.sha256(
        json.dumps([rows, REV, prompt(rows[0]), prompt(rows[0], True)]).encode()
    ).hexdigest()
    tok, model, w = load(precision)
    print("Loaded", precision, model.device, flush=True)
    folder = Path(f"runs/{precision}-{n}-{model.device.type}-{digest[:10]}")
    folder.mkdir(exist_ok=True)
    parts = []
    start = time.perf_counter()
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        path = folder / f"{i}-{len(r)}.pt"
        if not path.exists():
            z = torch.stack([features(tok, model, r, v) for v in [False, True]], 1)
            torch.save(z, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        parts.append(torch.load(path, weights_only=True))
        print(i + len(r), len(rows), round(time.perf_counter() - start, 1), flush=True)
    torch.save(
        dict(
            x=torch.cat(parts),
            y=torch.tensor([r["label"] for r in rows]),
            w=w,
            n=n,
            ids=[r["id"] for r in rows],
            digest=digest,
            device=model.device.type,
            precision=precision,
        ),
        f"runs/{precision}-{n}.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--precision", choices=["native", "int8", "nf4"], default="native")
    p.add_argument("--batch", type=int, default=4)
    cache(**vars(p.parse_args()))

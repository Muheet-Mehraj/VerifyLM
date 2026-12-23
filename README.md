# VerifyLM

**Can a small language model tell when a second opinion is worth the cost?** This project builds a transformer and LoRA from scratch, then tests adaptive inference with Qwen2.5-0.5B-Instruct on a small, article-disjoint QA benchmark.

[Run the Qwen demo in Colab](https://colab.research.google.com/github/Muheet-Mehraj/VerifyLM/blob/main/Qwen.ipynb) · [Start with the scratch model](https://colab.research.google.com/github/Muheet-Mehraj/VerifyLM/blob/main/VerifyLM.ipynb) · [Technical report](REPORT.md) · [Methods](METHODS.md)

## What the pilot found

On 24 held-out questions, **FP32 supervised fine-tuning got 18 right with one call per question**. Both adaptive and universal verification matched that score at higher cost.

INT8 zero-shot Qwen answered 12 correctly. Always replacing the DPO answer with a second judgment reduced mean accuracy from 47.2% to 31.9%. The online policy made one extra call per seed without changing correctness. This pilot gives little reason to spend the extra compute on this verifier.

[Download the interactive report](https://raw.githubusercontent.com/Muheet-Mehraj/VerifyLM/main/reports/dashboard.html) and open the saved HTML in a browser. Select a precision and seed, then click any numbered example to see both choices and the source passage.

## Run without a GPU

Use the Qwen notebook with ATTENTION disabled to try the saved policy. For local use, run these commands from a fresh checkout on Linux with Python 3.12. The first demo downloads approximately 1 GB of model weights. No paid API is used.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research.txt
make test
make demo
```

The demo shows all first-pass choices, the risk score, the decision to check again and the final answer. For your own question use two distinct plausible answers. The third option is always insufficient evidence.

```bash
python demo.py --context "Dara arrived Monday and left Friday." \
  --question "When did Dara leave?" --a Monday --b Friday
```

For a local web interface install Gradio and run `python serve.py`. Use the notebook or terminal for the dependency-light demo.

## Reproduce the experiments

| Command | Output |
|---|---|
| `make scratch` | Scratch training, paired evaluation, structured control and CPU compression |
| `make pilot` | INT8 feature cache, three-seed adaptation, preference training and routing |
| `make pilot PRECISION=native` | Same study in CPU FP32 or GPU FP16 |
| `python transfer.py` | Fixed FP32 heads applied to INT8 representations after both runs |
| `python sensitivity.py runs/int8-24.pt` | Post-hoc threshold analysis |
| `make bench` | Live single-question INT8 timings |
| `python dashboard.py` | Rebuild dashboard from committed pilot reports |

For full test coverage after downloading the corpus, rerun `make test`. Optional tests skip when their inputs or dependencies are absent. Reports and policies for the two measured runs are under [reports](reports/). New runs write to the ignored runs/ folder. To increase the pilot size use `make pilot N=120`. Keep N divisible by four. This draws another sample from the same articles, so it is unsuitable as an independent replication.

## Free GPU extension

In a CUDA runtime use the installed GPU PyTorch build, install research.txt and bitsandbytes 0.46.1, then run `make attention`. In Qwen.ipynb, ATTENTION uses FP16 LoRA on CUDA by default. Set ATTENTION_PRECISION to 'nf4' before setup for QLoRA. GPU training stops immediately on CPU. Set ATTENTION=False for a CPU demo. Step 3 validates metrics and weights before downloading VerifyLM-attention.zip. This separate experiment tunes rank-8 attention adapters with NF4 weights. Use `python attention_fit.py --precision native --rank 4 --targets qv` for the FP16 alternative. The all target adds MLP projections. Checkpoints resume at epoch boundaries. Start with one epoch and inspect memory before scaling.

The reported CPU experiments adapt the three-token output head. A separate [Colab FP16 attention LoRA run](REPORT.md#colab-attention-lora) scored **17/24 (70.8%)** with 540,672 trainable parameters. It correctly abstained on 2 of 8 unanswerable questions. NF4 remains unmeasured. The pilot uses constrained choices and constructed preferences. It does not measure open-ended generation quality or establish that a model is safe to rely on.

## Data and attribution

The project derives multiple-choice questions from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang, 2018, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original text and adapted examples in the dashboard retain that license. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is available under Apache 2.0. The repository stores compact learned deltas and probes. See [Methods](METHODS.md) for the revision, data transformations and evaluation limits.

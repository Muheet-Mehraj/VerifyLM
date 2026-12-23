# VerifyLM

**When should a language model check its answer twice?**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Transformers](https://img.shields.io/badge/Transformers-4.53.3-FFD21E?logo=huggingface&logoColor=black)](requirements/research.txt)
[![Qwen](https://img.shields.io/badge/Qwen2.5-0.5B_Instruct-6454DB)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA-087F72)](verifylm/qwen/attention_fit.py)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Muheet-Mehraj/VerifyLM/blob/main/notebooks/Qwen.ipynb)

VerifyLM studies the cost and reliability of a second model judgment. It starts with a small decoder built in PyTorch and tests the same question on Qwen using a custom SQuAD 2.0 split. The model chooses between two candidate answers or abstains when the passage provides insufficient evidence.

[Read the results](REPORT.md) · [Inspect the methods](docs/METHODS.md) · [Explore the dashboard](#explore-the-results) · [Reproduce the study](#reproduce-the-study)

## Main finding

**The simplest supervised FP32 policy got 18 of 24 questions right in 24 calls.** Adaptive verification got the same score in 40 calls. Checking every answer took 48 calls. On this small pilot, the additional compute did not improve on supervised tuning.

| Policy | FP32 accuracy | INT8 accuracy | FP32 calls per question |
|:--|--:|--:|--:|
| Zero-shot | 66.7% | 50.0% | 1.00 |
| Supervised output head | **75.0%** | 43.1% | **1.00** |
| Direct preference optimization (DPO) | 70.8% | 47.2% | 1.00 |
| Always verify | 75.0% | 31.9% | 2.00 |
| Randomly verify half | 75.0% | 40.3% | 1.50 |
| Online layer-16 probe | 75.0% | 47.2% | 1.67 |

The table averages seeds 7, 19 and 42 on the same 24 held-out questions. The pilot uses 48 training and 24 validation questions, with no shared articles between splits. Each additional correct test answer changes one seed's score by 4.17 percentage points. The paired bootstrap interval for adaptive verification versus DPO spans −10 to +19 percentage points. The study cannot establish a reliable advantage.

### Where the model failed

In a separate FP16 GPU run, rank-8 LoRA adapted the query and value projections across 24 layers. Training updated **540,672 parameters** and peak PyTorch CUDA allocation reached 1,049.6 MiB. The adapter scored 17/24 with 0.663 macro-F1.

| Evidence | Correct | What happened |
|---|---:|---|
| Answer present | 15/16 | The model selected one incorrect span. |
| Answer missing | 2/8 | The model answered six times when it should have abstained. |

The GPU result uses one seed and a different adaptation method. See the [confusion matrix](REPORT.md#colab-attention-lora) for the breakdown. The repository includes the CPU policies. The Colab notebook trains the GPU adapter and exports it separately.

## How verification works

~~~mermaid
flowchart TD
    Q[Passage, question and two options] --> M[Qwen first pass]
    M --> H[Initial choice and layer 16 state]
    H --> P{Error score above validation threshold?}
    P -->|No| F[Keep initial choice]
    P -->|Yes| V[Second prompt with reversed options]
    V --> S[Separate supervised head]
    S --> R[Map answer back to original order]
    R --> G[Use second choice]
~~~

1. **Choose an answer.** A low-rank update adapts the three output rows for A, B and insufficient evidence. The DPO head learns to prefer the reference token over the highest-scoring incorrect token.
2. **Estimate error risk.** A ridge probe learns from validation errors. The online policy compares its layer-16 score with the validation median. This score is unbounded and should not be read as a probability.
3. **Decide whether to check.** A routed question gets a new instruction and reversed choices. A separate head on the shared backbone makes the final decision. It does not see the first answer.
4. **Measure both directions.** The FP32 online policy corrected two errors and introduced one per seed. Error detection and successful correction are separate capabilities.

## Explore the results

[Download the self-contained HTML dashboard](https://raw.githubusercontent.com/Muheet-Mehraj/VerifyLM/main/reports/dashboard.html) and open the saved file locally. Choose a precision and seed, then select a numbered question to inspect its passage, options, reference and both predictions. No model download is needed.

| Artifact | What to look for |
|---|---|
| [FP32 study](reports/report-native-24.md) · [INT8 study](reports/report-int8-24.md) | Accuracy, macro-F1, calibration, AUROC, risk-coverage and calls |
| [FP32 live benchmark](reports/bench-native-24.json) · [INT8 live benchmark](reports/bench-int8-24.json) | Per-request decisions, P50/P95 latency and peak process memory |
| [Precision transfer](reports/transfer.json) | How FP32 heads and probes behave on INT8 hidden states |
| [Threshold sensitivity](reports/sensitivity-int8.json) | How routing changes when calibration holds out one article at a time |
| [Synthetic baseline](reports/scratch.txt) · [Structured control](reports/binding.txt) | How a presence shortcut can hide failures to bind entities to values |
| [Compression](reports/compression.json) | Serialized size and latency of merged, INT8 and packed 4-bit scratch weights |

Offline experiments cache both views and count calls under each policy. The live benchmark runs one question at a time and executes only the selected calls. Dynamic INT8 can change predictions with batch composition. Timing also depends on how often the second pass runs.

## Quick start

| Notebook | Runtime | Purpose |
|---|---|---|
| [01 · Build the transformer](https://colab.research.google.com/github/Muheet-Mehraj/VerifyLM/blob/main/notebooks/VerifyLM.ipynb) | CPU | Learn causal attention, rotary embeddings, LoRA and paired evaluation in a self-contained notebook. |
| [02 · Run Qwen](https://colab.research.google.com/github/Muheet-Mehraj/VerifyLM/blob/main/notebooks/Qwen.ipynb) | CPU or CUDA | Set `ATTENTION=False` for the saved demo. The default training settings require a GPU. |

### Local CPU setup

Run commands from the repository root. The CPU experiments used Python 3.12 on Linux. The first Qwen demo downloads approximately 1 GB of model weights. No paid inference API is required.

~~~bash
git clone https://github.com/Muheet-Mehraj/VerifyLM.git
cd VerifyLM
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/research.txt
make test
make demo
~~~

Try a question with your own evidence. The output includes the first-pass predictions, risk score, threshold, routing decision and latency.

~~~bash
python -m verifylm.app.demo --mode adaptive \
  --context "Dara arrived Monday and left Friday." \
  --question "When did Dara leave?" --a Monday --b Friday
~~~

Change `--mode` to `never` or `always` to compare policies. For the optional web interface, install Gradio with `python -m pip install gradio` and run `make web`.

## Reproduce the study

| Command | Experiment |
|---|---|
| `make scratch` | Train the small decoder, compare LoRA and full updates, run paired controls and benchmark compression. |
| `make pilot` | Cache INT8 features, train three seeds and write reports under `runs/`. |
| `make pilot PRECISION=native` | Repeat in CPU FP32 or CUDA FP16. |
| `python -m verifylm.analysis.transfer` | Compare frozen heads and refitted probes after both CPU pilots. |
| `python -m verifylm.analysis.sensitivity runs/int8-24.pt` | Re-estimate the threshold with held-out validation articles. |
| `make bench` | Measure single-request performance with the INT8 policy. |
| `make verify` | Check published predictions against references and recompute accuracy. |
| `make dashboard` | Rebuild the interactive HTML from the committed reports. |

Use `N=120` with `make pilot` to increase sample size. N must be divisible by the batch size, four by default. The larger sample uses the same article pool and is not an independent replication. The first dataset download is checksum-verified. Run `make test` again after downloading it to include the data-dependent split test.

### GPU training on Colab

Select a T4 GPU before running the Qwen notebook. Leave `ATTENTION=True` and `ATTENTION_PRECISION='native'` for FP16 LoRA. Step 3 validates the saved adapter, confusion matrix and CUDA metrics before exporting `VerifyLM-attention.zip`. Download it before disconnecting. Extract into `runs/` to resume from a completed epoch.

For the optional NF4 experiment set `ATTENTION_PRECISION='nf4'` before setup. Locally, keep your CUDA-enabled PyTorch installation, install the research requirements and `bitsandbytes==0.46.1`, then run `make attention`. This Make target defaults to NF4. NF4 results remain unmeasured.

## Repository layout

~~~text
VerifyLM/
├── verifylm/
│   ├── scratch/       Decoder, LoRA, synthetic training and compression
│   ├── qwen/          SQuAD preparation, feature caching and adapter training
│   ├── analysis/      Reports, threshold checks, precision transfer and dashboard
│   └── app/           Terminal demo, live benchmark and Gradio interface
├── notebooks/         Scratch and Qwen Colab entry points
├── tests/             Model correctness and experimental safeguards
├── docs/              Detailed methodology
├── reports/           Frozen results, HTML dashboard and CPU policy deltas
├── requirements/      Research dependencies
├── requirements.txt   Core PyTorch dependency
├── Makefile           Experiment commands
└── REPORT.md          Findings and limitations
~~~

The [scratch model](verifylm/scratch/model.py) implements grouped-query attention, RoPE, RMSNorm, SwiGLU, KV caching and LoRA merging. The [study module](verifylm/qwen/study.py) contains the preference loss, probes and routing policies. The [tests](tests/) check causal masking, cached decoding, PEFT parity, label leakage and online call counts.

Generated caches and checkpoints stay under `runs/` or in ignored `.pt` files. A matching policy under `runs/` takes precedence over the published policy. Use a clean checkout to reproduce the published demo.

## Data, attribution and scope

The study adapts the [SQuAD 2.0 development corpus](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang ([2018 paper](https://aclanthology.org/P18-2124/)) into multiple-choice questions. Source text and adapted examples retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is available under Apache 2.0 and downloads separately.

This benchmark tests constrained choices on short passages. Its scores do not establish open-ended factuality, safety in high-stakes decisions or performance on the official SQuAD leaderboard.

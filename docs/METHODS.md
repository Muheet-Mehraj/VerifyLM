# VerifyLM experiment guide

## What counts as verification?

Two experiments ask different questions. The synthetic verifier assigns supported, contradicted or missing to a supplied claim. The natural-language pilot selects between two passage spans or abstention. The second prompt asks the language model to check both options in reverse order. Its answer replaces the initial choice only when routed. It never sees the first decision. This is an independent prediction with shared weights, so both passes can repeat an error. There is no external search or unconstrained text generation in the pilot.

## 1 · From scratch

The synthetic vocabulary maps IDs 0–7 to entities and 8–15 to values. Each row concatenates key/value pairs, a claim delimiter, a query pair and a verdict delimiter. Only three verdict logits enter cross-entropy. The decoder uses two width-48 blocks, four query heads, two KV groups, rotary position encoding, pre-RMSNorm and SwiGLU. The incremental cache stores keys and values before repeating groups. The tests compare arbitrary chunk boundaries against full causal evaluation.

The model first trains on 1,200 two-fact documents. The rank-4 LoRA run updates 1,344 query and value parameters using 1,500 three-fact training documents. Another 250 documents each go to validation and test. Deduplication ignores pair order. Each document yields three claims. The contradicted claim swaps a value with another present value. Presence alone suffices to recognize a missing entity.

The full-update and adapter controls start from the same saved model, with identical seed-7 minibatches. The full update uses a 0.003 learning rate and LoRA uses 0.005, so this compares two recipes. The structured memory control reads keys and values in separate columns. It compares learned query and key embeddings, attends over values with a learned null score, and classifies the null probability and recalled-value similarity. It trains from scratch on the same three-fact training set. Its fresh evaluation continues the deterministic stream past all 2,000 original documents.

## 2 · Natural-language data

The [SQuAD 2.0 development split](https://rajpurkar.github.io/SQuAD-explorer/) is used as a small research corpus under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit to Rajpurkar, Jia and Liang, [Know What You Don't Know](https://aclanthology.org/P18-2124/), 2018. The downloader checks the source SHA-256 in evidence.py. Derived questions and choices retain the same license. The raw corpus is excluded from Git.

This is a custom split, unsuitable for leaderboard comparison. Shuffle articles with seed 505, reserve the final two groups of twelve articles for validation and test, and use the remainder for training. Keep passages up to 145 words. Select at most one answerable and one unanswerable question per paragraph. For answerable questions, pair the first reference span with an answer to a different question in the same paragraph, filtering overlapping normalized strings. For unanswerable questions sample two different distractors. Shuffle option order. One third of the 24-question test set is unanswerable. The correct letter is never inserted in the prompt. Distractors can be semantically ambiguous and pretraining contamination is unknown.

## 3 · Low-cost adaptation

The backbone is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), Apache 2.0. Each view uses the chat template. Cache only the last prompt position at layers 8, 16 and 24. Each split fits an integral number of batches. CPU native uses FP32. CPU INT8 uses PyTorch dynamic quantization of the backbone's linear layers. On CUDA native uses FP16 and NF4 uses bitsandbytes. Keep the same device and batch size when reproducing a run. Quantized activation ranges depend on the batch. In particular, a single interactive prompt can differ from a batched prediction.

Select the three next-token weight rows for A, B and C. Train an additive rank-2 update to this 3 × 896 matrix with scale 1. This is head adaptation. Attention remains frozen. Rank two can express both independent logit contrasts. It need not be more efficient than directly training three rows. Seed 7, 19 and 42 runs reuse the same cached prompts. The second view uses a separate supervised head with swapped labels. Export seed 7 as merged head deltas plus the probe and threshold. The model weights download separately.

For GPU attention adaptation, verifylm/qwen/attention_fit.py trains PEFT adapters directly on the backbone using two examples per microbatch and up to eight per optimizer step. The optional MLP targets add gate, up and down projections. Epoch checkpoints include optimizer and scaler state. This separate ablation uses the original three output rows. It does not replace the deployed heads.

## 4 · Preference learning

Starting from 24 full-batch AdamW updates at 0.001, compare 12 extra supervised steps against 12 DPO steps. Each correct token is preferred to the highest-scoring incorrect token under the frozen SFT reference. All outputs are one token, so the log partition cancels within a pair. The loss is

    -log sigmoid(0.2 × [(chosen - rejected)policy - (chosen - rejected)reference])

These are constructed preferences. No human raters or reward model are involved. The reference and the rejected tokens stay fixed during training.

## 5 · Routing and uncertainty

Fit ridge probes to validation errors of the DPO head, using normalized hidden vectors, a mean-error intercept and dual regularization 0.05. A larger value indicates higher estimated risk. It is unbounded. Layer 16 and the validation median define the online rule before testing. Other scores include negative maximum confidence up to a constant and entropy. Fixed-budget methods give half the test batch a second call. Equal numbers of calls can differ in token count and runtime. The always policy makes two calls even though the second decides the answer.

AUROC compares each error score with each correct score and awards half credit for ties. AURC averages the running error rate from lowest to highest risk. The paired bootstrap resamples whole test articles and averages seed differences within questions. Three seeds estimate optimizer variability only. Scores on 24 questions can change by 4.17 percentage points per example per seed.

## 6 · Efficiency and limitations

The scratch benchmark compares separated adapters, merged FP32, dynamic INT8 and packed signed 4-bit linear weights. It records serialized state bytes including metadata and 100 timed single-row forwards after 10 warmups on one CPU thread. Packed weights are expanded to FP32 at runtime. This measures storage and unpacking overhead. It is distinct from GPU NF4. Embeddings and norms retain their original precision.

The Qwen transfer comparison freezes FP32 heads and measures them on INT8 states. It also refits just the error probe using quantized validation features. The regular INT8 report instead retrains all heads and probes. The live benchmark uses batch size one, excludes model loading, and records process peak RSS including startup. Reported inference times depend on host load. Do not extrapolate them to a GPU.

This is a small mechanism study. It provides no assurance for medical, financial or other consequential decisions. The demo can select an incorrect option with high confidence.

## 7 · Post-hoc threshold check

The primary policy estimates its threshold from the same validation rows that fit the probe. This can make scores on those rows more extreme than scores on unseen inputs. After seeing low routing frequency in the INT8 run, we ran a sensitivity check. Each validation article is held out in turn, a probe is fitted to the remaining articles, and the median of the held-out scores supplies a new threshold for the original probe. This additional test is exploratory. It does not overwrite the deployed policy or replace the primary result. Run `python -m verifylm.analysis.sensitivity` on either cache to inspect corrections and regressions.

## 8 · Reproducibility

All study commands run from the repository root. The experiment files in reports/ are frozen snapshots. Fresh runs write caches, heads and reports under runs/. A matching locally trained head takes precedence in the demo. To use the published head after experimenting, launch the demo from a clean checkout. Local offline model directories can be selected with VERIFYLM_MODEL, which should point to the pinned Qwen snapshot. Change run directories if substituting different weights.

The original notebooks/VerifyLM.ipynb is the self-contained first experiment. Its embedded code predates the KV cache. The repository scripts are the current implementation. notebooks/Qwen.ipynb uses those scripts and includes switches for the reruns. The hosted notebooks and CUDA path require a separate runtime. The published pilot ran in a CPU shell.

The live benchmark JSON also contains selected SQuAD spans. Those spans retain the data attribution and CC BY-SA 4.0 terms above. The saved policies contain only trained output-row deltas and probe parameters. No original Qwen checkpoint is distributed.

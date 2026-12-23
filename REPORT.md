# When does a second opinion help?

**Use the single-pass FP32 supervised head for this benchmark.** It tied the strongest mean accuracy and had lower calibration error than the routed policy. The sample is too small to claim a reliable advantage over the other approaches.

## Question and design

We tested whether a hidden-state probe can decide when a small language model should spend a second inference call. Qwen2.5-0.5B-Instruct chose A, B or insufficient evidence on a custom split of SQuAD 2.0. Each candidate is a passage span. The second view changes the instruction and swaps A and B. A separate trained head chooses the replacement answer. Both share the same frozen backbone.

There were 48 training questions and 24 each for validation and testing. Test questions came from 10 held-out articles. The same split was used for three head initialization seeds. Results reflect 24 distinct test cases. See [experimental details](docs/METHODS.md).

## Accuracy and cost

| Policy | FP32 accuracy | CPU INT8 accuracy | Calls per question, FP32 / INT8 |
|---|---:|---:|---:|
| Zero-shot | 66.7% | 50.0% | 1 / 1 |
| Supervised | 75.0% | 43.1% | 1 / 1 |
| Extra supervised updates | 75.0% | 47.2% | 1 / 1 |
| DPO | 70.8% | 47.2% | 1 / 1 |
| Always verify | 75.0% | 31.9% | 2 / 2 |
| Random half | 75.0% | 40.3% | 1.5 / 1.5 |
| Layer 16, top half | 75.0% | 38.9% | 1.5 / 1.5 |
| Layer 16, online | 75.0% | 47.2% | 1.67 / 1.04 |

### What changed

- **One net correction in FP32.** Online routing checked 16 questions, fixed two answers and spoiled one in each seed. The paired article-bootstrap interval for improvement over DPO was −10.0 to +19.0 percentage points. It includes substantial harm and benefit. The simple SFT head achieved the same accuracy without a second pass. Its five-bin calibration error was 0.045 versus 0.125 online.
- **Prediction and intervention are different problems.** FP32 entropy ranked errors with AUROC 0.751, compared with 0.681 for the layer 16 probe. At 12 extra calls their accuracies matched random routing averaged across seeds. Identifying a hard question is useful only when a second answer has a good chance of fixing it.
- **The INT8 gate rarely opened.** The threshold selected on fitted validation scores triggered once per seed and never changed correctness. The resulting zero-width bootstrap difference is an artifact of identical outcomes. In a post-hoc check, holding out whole validation articles during threshold estimation increased second calls to 10, 7 and 5. Accuracies were 37.5%, 45.8% and 50.0%. This did not establish a gain.
- **Second opinions can over-abstain.** In the seed-7 INT8 run, the second pass corrected the Scandinavian unionization answer and appropriately declined an unsupported pharmacy question. It lost a correct numeric answer about specialty drugs by abstaining and replaced an economic answer with a year. See examples 7, 15, 6 and 2 in the dashboard. In all, it corrected three answers and made six wrong.

Accuracy is an external outcome. Offline calls are counts under a simulated policy. They do not imply a wall-clock speedup. The benchmark cannot isolate instruction effects from answer order or head choice. Given the small split, treat comparisons as exploratory.

## Why the scratch baseline matters

The tiny decoder reached 66.7%, exactly the accuracy of an entity-presence rule. Neither full fine-tuning nor LoRA got both a supported claim and its swapped counterpart correct on any of 250 validation documents. A structured attention model explicitly separating keys and values got both right for all 1,000 fresh documents in three seeds. The latter receives the schema and knows the pair positions. This shows how structure changes the task, and does not establish a result on text.

| Scratch configuration | Serialized bytes | Median CPU ms | Accuracy |
|---|---:|---:|---:|
| Separate adapters | 189,650 | 1.36 | 66.67% |
| Merged FP32 | 181,866 | 1.40 | 66.67% |
| Dynamic INT8 | 63,708 | 2.18 | 66.93% |
| Packed 4-bit | 39,939 | 2.00 | 66.67% |

The packed state used 78% fewer bytes than merged FP32. Its forward pass unpacked weights and took longer. These figures apply to the scratch model only. The implementation is unsuitable for claims about optimized GPU kernels.

## Separating quantization from retraining

Applying the same FP32 DPO heads to INT8 hidden states yielded 58.3% mean accuracy, down from 70.8% on FP32 states. Retraining the heads on INT8 states yielded 47.2%. Applying the original layer 16 probe after quantization gave a mean error AUROC of 0.425. Refitting it on quantized validation features gave 0.405. Both were below the native 0.681 in this sample. The difference between separate training runs should not be attributed entirely to quantization.

## Colab attention LoRA

One Colab run used Qwen2.5-0.5B-Instruct with rank 8, alpha 16 and query and value adapters across 24 layers. The native CUDA configuration uses FP16 with seed 7 and 48 training questions. The archive contains 96 finite, nonzero adapter tensors totaling 540,672 parameters. PyTorch reported 1,049.6 MiB of peak CUDA allocation. This excludes memory outside the PyTorch allocator.

| Reference | Predicted A | Predicted B | Abstained |
|---|---:|---:|---:|
| A | 8 | 1 | 0 |
| B | 0 | 7 | 0 |
| Insufficient evidence | 1 | 5 | 2 |

The matrix confirms 17/24 accuracy (70.8%) and 0.663 macro-F1. The run answered 22 questions, with 15 correct answers. It got 15/16 answerable cases right but abstained correctly on only 2/8 unanswerable cases. The saved metrics report a Brier score of 0.452 and five-bin ECE of 0.121.

The FP32 zero-shot baseline scored 16/24 and the supervised FP32 output head scored 18/24. The one-question differences cannot isolate an effect of LoRA because training and precision differ. The archive lacks per-question predictions, so the comparison assumes the default split and cannot support paired significance tests. Only accuracy, macro-F1 and coverage statistics can be checked directly from the matrix. For the next experiment, use validation data to tune the abstention threshold and measure both false answers and unnecessary abstentions on fresh articles.

## What was actually run

The original CPU study used PyTorch 2.8.0 CPU, Python 3.12, two CPU threads for Qwen and a separate single-thread scratch benchmark. The evaluated low-rank heads operated on the three label rows of Qwen. The separate FP16 result above comes from the Colab export. NF4 remains unmeasured. Browser dashboard checks covered both precisions at widths of 390 and 1,280 pixels. The terminal demo ran locally. The optional Gradio interface was not benchmarked.

## Live inference

The following table uses the published seed-7 policies and the same 24 prompts, one request at a time after warmup. It includes tokenization and any second pass. Model load time is excluded. RSS is the peak for the whole process and includes model loading.

| Backbone | Correct | Total calls | P50 ms | P95 ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| FP32 | 18/24 | 40 | 2354.8 | 3010.5 | 3238 |
| INT8 | 10/24 | 24 | 622.1 | 890.4 | 3237 |

The batch-one INT8 run never crossed the threshold. With four prompts per batch the same seed checked one question. PyTorch dynamic INT8 uses activation ranges that depend on batch contents. The two live policies also made different numbers of calls, so their latency difference cannot be credited solely to quantization.

[FP32 report](reports/report-native-24.md) · [INT8 report](reports/report-int8-24.md) · [Fixed-head comparison](reports/transfer.json) · [Scratch compression](reports/compression.json)

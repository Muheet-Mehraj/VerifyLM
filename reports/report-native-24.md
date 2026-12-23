# Qwen pilot · native on cpu

48 training, 24 validation and 24 test questions from disjoint articles. Test spans 10 articles. Values average three head initializations on identical data. Calls count prompt evaluations per question.

| Policy | Accuracy | Macro-F1 | Brier ↓ | ECE ↓ | Answered | Calls |
|---|---:|---:|---:|---:|---:|---:|
| zero | 0.667 | 0.593 | 0.496 | 0.171 | 0.958 | 1.00 |
| sft | 0.750 | 0.738 | 0.339 | 0.045 | 0.792 | 1.00 |
| extra_sft | 0.750 | 0.739 | 0.361 | 0.135 | 0.792 | 1.00 |
| dpo | 0.708 | 0.663 | 0.465 | 0.179 | 0.917 | 1.00 |
| always | 0.750 | 0.721 | 0.412 | 0.132 | 0.875 | 2.00 |
| entropy | 0.750 | 0.721 | 0.414 | 0.151 | 0.875 | 1.50 |
| confidence | 0.750 | 0.721 | 0.414 | 0.151 | 0.875 | 1.50 |
| layer8 | 0.750 | 0.695 | 0.411 | 0.112 | 0.917 | 1.50 |
| layer16 | 0.750 | 0.721 | 0.419 | 0.129 | 0.875 | 1.50 |
| layer24 | 0.708 | 0.684 | 0.465 | 0.140 | 0.875 | 1.50 |
| random | 0.750 | 0.721 | 0.418 | 0.114 | 0.875 | 1.50 |
| online | 0.750 | 0.721 | 0.420 | 0.125 | 0.875 | 1.67 |

## Does a second opinion help?

Online minus DPO accuracy was +4.2 percentage points. The paired 95% article bootstrap interval was [-10.0, +19.0] points across 2,000 resamples. It describes sampling variability conditional on these models. With few articles it is approximate.

| Error signal | AUROC ↑ | AURC ↓ |
|---|---:|---:|
| entropy | 0.751 | 0.133 |
| confidence | 0.745 | 0.133 |
| layer8 | 0.412 | 0.429 |
| layer16 | 0.681 | 0.158 |
| layer24 | 0.605 | 0.180 |

## Online routing by seed

| Seed | Second calls | Corrected | Made wrong |
|---|---:|---:|---:|
| 7 | 16 | 2 | 1 |
| 19 | 16 | 2 | 1 |
| 42 | 16 | 2 | 1 |

## Reading the table

Zero uses raw label logits. SFT and extra SFT use 24 and 36 updates. DPO uses 24 SFT plus 12 preference updates. Always replaces the first answer with the independent adapter’s reordered answer. Entropy, confidence, layer probes and random route half the batch. Online uses the validation median of the layer 16 error score. A routed answer can change to insufficient evidence. Answered is the fraction choosing A or B. ECE uses five equal-width confidence bins. Brier sums squared errors across all three classes. Lower AURC means fewer errors among retained answers as coverage grows.

The offline study caches both views for every question. Calls are simulated policy costs, not measured speedups. The interactive demo executes the selected calls.

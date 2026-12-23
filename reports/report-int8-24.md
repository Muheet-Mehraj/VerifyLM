# Qwen pilot · int8 on cpu

48 training, 24 validation and 24 test questions from disjoint articles. Test spans 10 articles. Values average three head initializations on identical data. Calls count prompt evaluations per question.

| Policy | Accuracy | Macro-F1 | Brier ↓ | ECE ↓ | Answered | Calls |
|---|---:|---:|---:|---:|---:|---:|
| zero | 0.500 | 0.417 | 0.755 | 0.240 | 0.917 | 1.00 |
| sft | 0.431 | 0.404 | 0.723 | 0.222 | 0.625 | 1.00 |
| extra_sft | 0.472 | 0.439 | 0.758 | 0.259 | 0.681 | 1.00 |
| dpo | 0.472 | 0.372 | 0.766 | 0.302 | 0.847 | 1.00 |
| always | 0.319 | 0.306 | 0.834 | 0.242 | 0.625 | 2.00 |
| entropy | 0.431 | 0.385 | 0.819 | 0.276 | 0.833 | 1.50 |
| confidence | 0.458 | 0.417 | 0.802 | 0.262 | 0.847 | 1.50 |
| layer8 | 0.431 | 0.385 | 0.843 | 0.232 | 0.736 | 1.50 |
| layer16 | 0.389 | 0.354 | 0.833 | 0.247 | 0.750 | 1.50 |
| layer24 | 0.431 | 0.377 | 0.723 | 0.200 | 0.750 | 1.50 |
| random | 0.403 | 0.363 | 0.804 | 0.266 | 0.792 | 1.50 |
| online | 0.472 | 0.372 | 0.770 | 0.280 | 0.847 | 1.04 |

## Does a second opinion help?

Online minus DPO accuracy was +0.0 percentage points. The paired 95% article bootstrap interval was [+0.0, +0.0] points across 2,000 resamples. It describes sampling variability conditional on these models. With few articles it is approximate.

| Error signal | AUROC ↑ | AURC ↓ |
|---|---:|---:|
| entropy | 0.505 | 0.621 |
| confidence | 0.502 | 0.620 |
| layer8 | 0.512 | 0.520 |
| layer16 | 0.507 | 0.577 |
| layer24 | 0.658 | 0.389 |

## Online routing by seed

| Seed | Second calls | Corrected | Made wrong |
|---|---:|---:|---:|
| 7 | 1 | 0 | 0 |
| 19 | 1 | 0 | 0 |
| 42 | 1 | 0 | 0 |

## Reading the table

Zero uses raw label logits. SFT and extra SFT use 24 and 36 updates. DPO uses 24 SFT plus 12 preference updates. Always replaces the first answer with the independent adapter’s reordered answer. Entropy, confidence, layer probes and random route half the batch. Online uses the validation median of the layer 16 error score. A routed answer can change to insufficient evidence. Answered is the fraction choosing A or B. ECE uses five equal-width confidence bins. Brier sums squared errors across all three classes. Lower AURC means fewer errors among retained answers as coverage grows.

The offline study caches both views for every question. Calls are simulated policy costs, not measured speedups. The interactive demo executes the selected calls.

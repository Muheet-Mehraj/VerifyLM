# VerifyLM

Can a tiny decoder distinguish a false claim from a true one when both use words found in the evidence?

## Run on CPU

Upload VerifyLM.ipynb to Colab and run all cells in a fresh CPU runtime. Alternatively, use Python 3.12 in a virtual environment.

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python train.py --steps 600 --seed 42
python evaluate.py
```

Training writes base.pt and adapter.pt locally. The notebook embeds the source files and overwrites same-named files in its working directory.

## Experiment 01

Each synthetic document contains unique entity-value pairs. For A=red and B=blue, A=red is supported, A=blue is contradicted and C=red has missing evidence. The last token predicts one of three verdicts.

The two-block decoder learns on 1,200 two-fact documents. Rank-4 LoRA then updates 1,344 query and value parameters on 1,500 three-fact documents. Validation and test each contain 250 separate three-fact documents with three claims per document.

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Base | 33.33% | 0.1667 |
| Entity presence rule | 66.67% | 0.5556 |
| LoRA | 66.67% | 0.5732 |

One CPU run with seed 42. See results.txt for confusion matrices, with true labels in rows and predictions in columns, ordered supported, contradicted, missing.

The presence rule accepts every claim about a known entity. LoRA matches its accuracy but gets both the true and false claims right for zero of 250 documents. This exposes a failure to distinguish swapped values. It does not establish which internal mechanism caused the failure.

Next experiment: compare full fine-tuning against LoRA on matched pairs using validation data. Reserve fresh documents for final evaluation. Natural-language verification and adaptive routing remain future work.

PYTHON ?= python
N ?= 24
PRECISION ?= int8

.PHONY: test scratch pilot demo bench attention
test:
	$(PYTHON) -m unittest -v

scratch:
	$(PYTHON) train.py --seed 42 --steps 600
	$(PYTHON) evaluate.py
	$(PYTHON) paired.py
	$(PYTHON) binding.py
	$(PYTHON) compression.py

pilot:
	$(PYTHON) encode.py --n $(N) --precision $(PRECISION)
	$(PYTHON) study.py --n $(N) --precision $(PRECISION)
	$(PYTHON) report.py runs/report-$(PRECISION)-$(N).json

demo:
	$(PYTHON) demo.py --key $(PRECISION)-$(N)

bench:
	$(PYTHON) serve.py --key $(PRECISION)-$(N) --benchmark $(N)

attention:
	$(PYTHON) attention_fit.py --precision nf4 --n $(N)

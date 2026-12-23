PYTHON ?= python
N ?= 24
PRECISION ?= int8

.PHONY: test scratch pilot demo bench attention
test:
	$(PYTHON) -m unittest -v

scratch:
	$(PYTHON) -m verifylm.scratch.train --seed 42 --steps 600
	$(PYTHON) -m verifylm.scratch.evaluate
	$(PYTHON) -m verifylm.scratch.paired
	$(PYTHON) -m verifylm.scratch.binding
	$(PYTHON) -m verifylm.scratch.compression

pilot:
	$(PYTHON) -m verifylm.qwen.encode --n $(N) --precision $(PRECISION)
	$(PYTHON) -m verifylm.qwen.study --n $(N) --precision $(PRECISION)
	$(PYTHON) -m verifylm.analysis.report runs/report-$(PRECISION)-$(N).json

demo:
	$(PYTHON) -m verifylm.app.demo --key $(PRECISION)-$(N)

bench:
	$(PYTHON) -m verifylm.app.serve --key $(PRECISION)-$(N) --benchmark $(N)

attention:
	$(PYTHON) -m verifylm.qwen.attention_fit --precision nf4 --n $(N)

.PHONY: dashboard verify web
dashboard:
	$(PYTHON) -m verifylm.analysis.dashboard

verify:
	$(PYTHON) -m verifylm.analysis.verify_reports

web:
	$(PYTHON) -m verifylm.app.serve --key $(PRECISION)-$(N)

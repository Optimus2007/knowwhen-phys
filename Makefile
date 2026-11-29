PY ?= $(HOME)/.venvs/knowwhen-phys/bin/python

.PHONY: test bench data leakage samples

test:
	$(PY) -m pytest -q

bench:            ## regenerate the frozen test splits (must match bench/manifest.json)
	$(PY) -m src.gen.build --splits test

data:             ## val, sft and dpo training data (needs the bench files)
	$(PY) -m src.gen.build --splits train
	$(PY) scripts/check_leakage.py

leakage:
	$(PY) scripts/check_leakage.py

samples:
	$(PY) scripts/show_samples.py

# Every target uses the Python of the active environment.
PY ?= python

.PHONY: help smoke test test-real data denoisers bench stats figures sample app clean

help:            ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## /\t/' | expand -t 14

smoke:           ## synthetic signals, end to end, less than a minute
	$(PY) scripts/run_benchmark.py --config configs/smoke.yaml --output-dir results/smoke --with-stats

test:            ## the fast test suite, no download needed
	$(PY) -m pytest -q

test-real:       ## compare clean-data accuracy with published numbers (needs `make data`)
	$(PY) -m pytest -q -m real

data:            ## fetch and crop both datasets (3.7 GB of traffic, 0.8 GB kept)
	$(PY) scripts/download_data.py --dataset all

denoisers:       ## train the six learned denoisers (needs torch)
	$(PY) scripts/train_denoiser.py --variant all

bench:           ## the full protocol
	$(PY) scripts/run_benchmark.py --config configs/default.yaml

stats:           ## tests, intervals and the side studies
	$(PY) scripts/run_stats.py
	$(PY) scripts/run_ablations.py

figures:         ## figures, headline and the generated parts of the README
	$(PY) scripts/make_figures.py --all --readme

sample:          ## the small files the app needs
	$(PY) scripts/export_app_sample.py

app:             ## open the app
	$(PY) -m streamlit run streamlit_app.py

clean:           ## remove caches, keep data and results
	rm -rf .pytest_cache .ruff_cache results/.parts results/smoke
	find . -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +

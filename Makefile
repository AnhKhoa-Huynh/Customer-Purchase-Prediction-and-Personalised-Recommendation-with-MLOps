PYTHON ?= python
export PYTHONPATH := src
export MPLBACKEND := Agg
export OMP_NUM_THREADS := 4
.PHONY: train all test serve clean
train:
	$(PYTHON) -m retailiq.pipeline
	$(PYTHON) -m retailiq.recommend
	$(PYTHON) -m retailiq.operations
	$(PYTHON) -m retailiq.replay
	$(PYTHON) -m retailiq.registry_evidence
all: train
	$(PYTHON) -m retailiq.benchmark
	$(PYTHON) -m retailiq.report
	$(PYTHON) -m retailiq.case_study
test:
	$(PYTHON) -m pytest -q
serve:
	$(PYTHON) -m uvicorn retailiq.api:app --host 127.0.0.1 --port 8000
monitor:
	$(PYTHON) -m retailiq.operations
	$(PYTHON) -m retailiq.registry_evidence

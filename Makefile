# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep whichever extras `make setup` / `make setup-ml` installed.
RUN := uv run --no-sync
CONFIG ?= configs/toy.yaml
EVALSET ?= evals/datasets/toy.jsonl
SPLIT ?= test

.PHONY: setup setup-ml hooks test test-slow lint format ingest eval tune report serve

setup:            ## core + LLM SDKs + plotting + API + dev tools; enough for tests and the offline baseline
	uv sync --extra llm --extra evals --extra api
	@test -f .env || cp .env.example .env

setup-ml:         ## + sentence-transformers and CPU torch for real embedders/rerankers
	uv sync --extra llm --extra ml --extra evals --extra api
	@test -f .env || cp .env.example .env

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

test-slow:        ## real embedding/reranker models (needs setup-ml, downloads ~200 MB once)
	RAGKIT_SLOW=1 $(RUN) pytest tests/integration

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format:
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

ingest:           ## build the index for CONFIG (default: offline toy)
	$(RUN) ragkit ingest -c $(CONFIG)

eval: ingest      ## run EVALSET/SPLIT through CONFIG and write runs/<stamp>_<name>_<split>/
	$(RUN) ragkit eval -c $(CONFIG) -e $(EVALSET) --split $(SPLIT)

tune: ingest      ## pick the score threshold on the calib split, write configs/tuned/
	$(RUN) ragkit tune -c $(CONFIG) -e $(EVALSET)

report:           ## comparison table from the newest run per config
	$(RUN) ragkit report --split $(SPLIT) --out artifacts/reports/report_$(SPLIT).md

serve: ingest     ## POST /ask and GET /health on http://127.0.0.1:8000 for CONFIG
	$(RUN) ragkit serve -c $(CONFIG)

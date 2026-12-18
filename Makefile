.PHONY: install install-clip clip pipeline ingest eda train report quick test lint format clean

install:          ## create .venv and install the package with dev extras
	uv venv --python 3.12
	uv pip install -e ".[dev]"

install-clip:     ## add the optional CLIP stage's dependencies (CPU build of torch)
	uv pip install torch --index-url https://download.pytorch.org/whl/cpu
	uv pip install -e ".[dev,clip]"

pipeline:         ## run every stage (~20 min on a T4 GPU, over an hour on CPU; fits are cached)
	uv run --no-sync fashion-dl all

ingest eda train report:
	uv run --no-sync fashion-dl $@

clip:             ## CLIP zero-shot baseline on the test set (needs install-clip)
	uv run --no-sync fashion-dl clip

quick:            ## 1-epoch smoke run of the whole pipeline on a small subsample
	uv run --no-sync fashion-dl all --quick

test:             ## run the test suite
	uv run --no-sync pytest -q

lint:             ## ruff lint + format check
	uv run --no-sync ruff check src tests
	uv run --no-sync ruff format --check src tests

format:           ## auto-format and fix lint issues
	uv run --no-sync ruff format src tests
	uv run --no-sync ruff check --fix src tests

clean:            ## remove generated data, models and caches (keeps committed reports and docs)
	rm -rf data models .pytest_cache .ruff_cache
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +

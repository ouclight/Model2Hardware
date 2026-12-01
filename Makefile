# Deliberately ignore the shell's python/pytest PATH selection.
PROJECT_PYTHON := .venv/bin/python
M0_RECEIPT := evals/m0/baselines/kimi3-c7945ea0
M0_REPORT_DIR ?= outputs/preflight/m0-latest
.DEFAULT_GOAL := check
.PHONY: check-env test lint typecheck check verify-sources audit preflight

check-env:
	@$(PROJECT_PYTHON) scripts/check_environment.py

test: check-env
	@$(PROJECT_PYTHON) -m pytest -q

lint: check-env
	@$(PROJECT_PYTHON) -m ruff check src tests scripts
	@$(PROJECT_PYTHON) -m ruff format --check src tests scripts

typecheck: check-env
	@$(PROJECT_PYTHON) -m mypy

check: test lint typecheck
	@git diff --check

verify-sources: check-env
	@$(PROJECT_PYTHON) evals/m0/collect_kimi3.py --directory $(M0_RECEIPT) --sources-root sources --verify

audit: check-env
	@$(PROJECT_PYTHON) evals/m0/inspect_kimi3.py --directory $(M0_RECEIPT) --sources-root sources --report-directory "$(M0_REPORT_DIR)"

preflight: check audit

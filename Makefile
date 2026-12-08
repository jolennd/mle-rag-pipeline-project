# Local settings: .env is git-ignored, copied from .env.example.
-include .env
export
# Every uv run fails when uv.lock is out of date, instead of quietly re-locking.
# Change dependencies on purpose with uv add or uv lock --upgrade-package, then commit uv.lock.
export UV_LOCKED := 1

-include make/assistant.mk
.PHONY: test-fast test lint format validate-gates check-versions

test-fast:
	uv run pytest -m "not model"
test:
	uv run pytest
lint:
	uv run ruff check --no-cache . && uv run ruff format --check .
format:
	uv run ruff format .
validate-gates: lint test-fast

# Versions: list direct dependencies with a newer release.
check-versions:
	uv tree --outdated --depth 1

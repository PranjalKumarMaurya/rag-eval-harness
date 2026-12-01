# Commands mirror CLAUDE.md exactly. `make check` must pass before every commit.
.PHONY: setup lint format test check

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

test:
	uv run pytest -q

check: lint test

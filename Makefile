# Commands mirror CLAUDE.md exactly. `make check` must pass before every commit.
.PHONY: setup lint typecheck format test test-fast check

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run pyright

format:
	uv run ruff format .

test:
	uv run pytest -q

# Without the tests marked slow (a real PDF parse); CI runs them all.
test-fast:
	uv run pytest -q -m "not slow"

check: lint typecheck test-fast

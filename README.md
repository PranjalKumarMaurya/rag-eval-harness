# rag-eval-harness

A retrieval-augmented generation (RAG) pipeline over Reserve Bank of India (RBI) PDFs, plus an
evaluation harness that measures it honestly: fixed test sets, reported numbers, and a hard cap on
API spend.

**Status: M0 (scaffold).** So far the repo has only the project skeleton: config, a budget-checked
LLM client with a spend ledger, tests and CI. It has no retrieval, no PDFs and no real API calls yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 from `.python-version`.

```sh
uv sync                 # create .venv and install locked dependencies
cp .env.example .env    # then fill in your keys and budget caps (never commit .env)
```

The code reads settings **only from environment variables**. To load `.env` for a command:

```sh
uv run --env-file .env <command>
```

| Variable | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key |
| `VOYAGE_API_KEY` | Voyage AI API key (embeddings, reranking) |
| `BUDGET_TOTAL_USD` | Cap on spend across all runs, as recorded in `runs/ledger.jsonl` |
| `BUDGET_PER_RUN_USD` | Cap on spend within one run |

## Checks

```sh
make check   # ruff check + ruff format --check + pytest (tests cannot touch the network)
```

CI runs the same checks on every pull request and on every push to `main` (job `lint-and-test`).

## Layout

- `src/rag_eval/`: package code
  - `config.py`: settings from env vars
  - `llm/`: the only place that calls paid APIs. It holds the price table, ledger, budget guard and client.
- `tests/`: mirrors `src/`
- `runs/` (gitignored): per-run call logs and the spend ledger
- `docs/sessions/`: one report per build session

## License

MIT. See [LICENSE](LICENSE).

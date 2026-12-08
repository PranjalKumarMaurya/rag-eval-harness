# rag-eval-harness

A retrieval-augmented generation (RAG) project for troubleshooting Minecraft Java Edition servers
running Paper. The evaluation harness is designed around fixed test sets, reported results, and a
hard cap on API spend.

**M1 status.** The PaperMC corpus downloader and the budget-checked LLM client are in place.
Retrieval, answer generation, and evaluation are later milestones.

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

## Corpus

From the repo root, download the three pinned PaperMC guides:

```sh
uv run python scripts/download_corpus.py
```

The downloader requires no API keys. It uses the commit-pinned URLs and SHA-256 hashes in
[`data/manifest.csv`](data/manifest.csv) to save the original Markdown and MDX files under
`data/raw/`, which Git ignores. A rerun verifies matching files locally and fetches only missing
files. A checksum mismatch stops the command. If the error names a local file, inspect it and
remove it before retrying. If a fresh download fails verification, check the source pin and hash
in the manifest before retrying.

## Checks

```sh
make check   # ruff check + ruff format --check + pytest (tests cannot touch the network)
```

CI runs the same checks on every pull request and on every push to `main` (job `lint-and-test`).

## Layout

- `src/rag_eval/`: package code
  - `config.py`: settings from env vars
  - `corpus.py`: manifest validation and corpus downloads
  - `llm/`: the only place that calls paid APIs. It holds the price table, ledger, budget guard and client.
- `scripts/`: command-line entry points
- `data/`: corpus manifest and gitignored downloads
- `tests/`: mirrors `src/`
- `runs/` (gitignored): per-run call logs and the spend ledger
- `docs/sessions/`: one report per build session

## License

Project code is MIT licensed. [Project license](LICENSE)

The corpus contains Getting started, Basic troubleshooting, and Updating by PaperMC and
contributors under CC-BY-SA-4.0. The downloader preserves the source bytes, and the manifest
links each file to its public page and pinned revision. [PaperMC docs license](https://github.com/PaperMC/docs/blob/88d51abcbc3070cefc52c29d4128296ec950bfd8/LICENSE-docs)

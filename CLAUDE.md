# rag-eval-harness

Public proof project: a retrieval-augmented generation (RAG) pipeline over Reserve Bank of
India (RBI) Master Directions for commercial banks, with an evaluation harness.
Owner is Pranjal Kumar Maurya.
Built module by module; the owner designs each module and must be able to explain every line.

## Hard rules
1. **Secrets.** Never read, print, echo, cat, grep or log `.env`. Code loads keys via environment
   variables only. Never write a key into any file, test, log or commit.
2. **Git.** Commit on request only. Claude may push module branches (`mN-*`) to origin to run CI, and
   read the results with `gh`. `gh` is used only when `gh auth status` shows the account PranjalKumarMaurya;
   otherwise read CI from the public API with curl. Never use the ZeFlash account or key. Never push `main`,
   never `--force`, never merge: the owner opens and merges pull requests. Remote is the personal account via
   the `github-personal` SSH alias. Small commits with messages that explain why.
3. **Scope.** One module per session. Touch only the files the session's task names; anything else,
   ask first.
4. **Spend.** No paid API call outside the budget-checked client. Tests never call a paid API
   (mock it). State the expected cost before any real run.
5. **Evidence.** "Done" means a test or command ran and its output is shown. No claims without output.
6. **Explain.** After each change, say in plain words what it does and why, and name the
   alternative you didn't take.
7. **Public repo.** Nothing from any employer's codebase, data or prompts.
8. **RBI documents.** The PDFs in `data/raw/` are exact copies of RBI's: never edit them, and change
   them only through `scripts/lock_corpus.py --refresh` when RBI publishes a new version. Credit RBI
   wherever they are described (`data/raw/NOTICE.md`, the manifest, the README). Never commit
   converted RBI text (parsed pages, vision answers); recipes hold only the parser's corrections.
   If RBI asks for removal, remove them.

## Stack
<!-- Fixed for the whole project. Change only by an explicit decision logged in projects.md. -->
- Python 3.12 · uv for dependencies, venv and lock file (never pip, never poetry)
- pydantic-settings for config · pytest + pytest-socket for tests · ruff for lint and format
- Libraries for later modules (LlamaIndex, Qdrant, bm25s, Voyage, Anthropic) are added only in the
  module that needs them. Look up their current APIs with Context7; don't rely on memory.

## Commands
<!-- Claude runs these exact commands; it must not invent alternatives. -->
- Setup: `uv sync`
- Test: `uv run pytest -q` (all tests, as CI runs them)
- Fast tests, as in `make check`: `uv run pytest -q -m "not slow"` (markers: unit, integration, slow)
- Lint: `uv run ruff check . && uv run ruff format --check .`
- Type check: `uv run pyright` (src/, mode "standard")
- Format: `uv run ruff format .`
- All checks (run before every commit): `make check` (ruff, pyright, tests without `slow`)
- Reproduce everything and compare with the build computer: `uv run python scripts/reproduce.py`

## Layout
<!-- Where each kind of file goes. -->
- `src/rag_eval/` package code; one file (or subpackage) per pipeline stage
- `src/rag_eval/llm/` the only place that imports provider SDKs (the budget-checked client)
- `tests/` mirrors `src/`: `tests/test_<module>.py`
- `scripts/` command-line entry points (download corpus, build index, run eval)
- `data/` corpus manifest and the RBI PDFs (`data/raw/`) committed; parsed pages, vision answers and
  other generated data gitignored
- `runs/` per-run logs and the spend ledger (gitignored); final results tables go in `docs/results/`
- `docs/sessions/` session reports · `docs/specs/` module specs

## Conventions
<!-- House rules that a test, lint or review can check. -->
- Type hints on every public function; short docstring stating input -> output
- Every paid call goes through `rag_eval.llm`; nothing else imports `anthropic` or `voyageai`
- Tests never touch the network (pytest-socket enforces it); paid clients are faked in tests
- Prices live in one table with the date and source URL
- Git: one branch per module named `mN-<name>`; PR into `main`; CI job `lint-and-test` must pass. The
  `Reproduce` workflow runs the reproduce script on Linux, Windows and macOS after each push; the heavy
  runs happen there, and `make check` still runs locally before every commit
- Every module adds its step to `STEPS` in `scripts/reproduce.py` (a step that always needs a paid
  API lists its keys, and is asked for them at the start), records the results with `--record` on
  the build computer, and commits `data/reproduce_baseline.json`
- The README is for strangers who clone the repo: every module keeps its reproduce table, commands and
  update steps current. A short Claude Code prompt goes only with the major sections, next to the
  manual steps, never instead of them

## End of every session
Write `docs/sessions/SNN-<module>.md` from `docs/sessions/TEMPLATE.md`.

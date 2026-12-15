# rag-eval-harness

A retrieval-augmented generation (RAG) project over Reserve Bank of India (RBI) Master Directions
for commercial banks. The evaluation harness is designed around fixed test sets, reported results,
and a hard cap on API spend.

**Status.** Built so far: the corpus (M1), the budget-checked LLM client, and parsing with formula
repair (M2). Retrieval, answer generation, and evaluation are later milestones.

## Reproduce our results

One command runs everything built so far on your computer, and compares each result with the
computer it was built on. You need [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.12 and every
library by itself.

| System | Install uv |
|---|---|
| macOS, Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

Then:

```sh
git clone https://github.com/PranjalKumarMaurya/rag-eval-harness.git
cd rag-eval-harness
uv run python scripts/reproduce.py
```

| Step | Module | What it does |
|---|---|---|
| Look at this computer | Start | Reads the versions of Python and of the parsing libraries |
| Check the code | M0 | Runs the style check and all unit tests |
| Get the documents | M1 | Gets the 37 RBI PDFs and checks each one's SHA-256 |
| Turn the PDFs into text, and repair damaged pages | M2 | Parses 2,641 pages and repairs the damaged ones |
| Compare every page | M2 | Compares a fingerprint of every page, so one changed character shows |

- The script says what it is doing at each point, and waits for Enter only at the start and
  before anything would be paid.
- Each result is marked `same` or `different` next to the build computer's, and a summary ends the
  run. Everything shown is also saved under `runs/reproduce/`.
- It needs no API key. If a page still needs a model on your computer, the script shows the
  estimated cost and asks for a key and a spending limit. It checks the key for free first, asks
  again if it is wrong, and never shows or saves it. Press Enter at the key question to skip.
- Parsing takes most of the time: about 25 minutes on our laptop.

If a result is different: when a library version differs, run `uv sync --locked` and try again.
When only some pages differ, the layout model may round differently on your processor. Please open
an issue with the saved output either way, so we can look.

### Or let Claude Code set it up

[Claude Code](https://code.claude.com/docs/en/setup) can check your computer, tell you what is
missing, and explain the results. If you don't have it yet, install it:

| System | Install Claude Code |
|---|---|
| macOS, Linux, WSL | `curl -fsSL https://claude.ai/install.sh \| bash` |
| Windows (PowerShell) | `irm https://claude.ai/install.ps1 \| iex` |

Clone the repo as above, start Claude Code in its folder, and paste the prompt below:

```sh
cd rag-eval-harness
claude
```

```text
I want to reproduce this repo's results. Read the "Reproduce our results" section of README.md.
Check that Git and uv are installed, and tell me how to install anything missing. Run
`uv sync --locked` and `uv run pytest -q`, and tell me if anything fails. Don't read .env or any
API key, and make no paid API call. Then give me the exact command to run the reproduce script
myself: it asks me questions, so it must run in my own terminal. When I paste its summary here,
explain every result marked "different".
```

Claude ends with that command. Run it in a second terminal window, in the same folder. When it
finishes, paste its summary back into Claude Code if anything is different.

### When you add a module

Add its step to `STEPS` in `scripts/reproduce.py`: what it does and why, the facts that show it
worked, and the API keys it always needs (the script asks for those at the start). Add the step to
the table above. Then run `uv run python scripts/reproduce.py --record` on the build computer and
commit `data/reproduce_baseline.json`. Until then, the reproduce run marks the step's results as
`missing`; a test fails if the step is missing from the table.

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

The corpus is 37 RBI Master Directions for commercial banks, kept as the PDFs RBI publishes.
[`data/sources.txt`](data/sources.txt) lists their RBI page IDs. For each one,
[`data/manifest.csv`](data/manifest.csv) records the title, public page, PDF URL, SHA-256 hash,
size, retrieval date, and the "Updated as on" date from the title, when RBI gives one.

From the repo root, download and verify the PDFs:

```sh
uv run python scripts/download_corpus.py
```

The downloader requires no API keys. It saves the PDFs under `data/raw/`, which Git ignores, and
waits at least 1.5 s between requests. A rerun verifies existing files locally and fetches only
missing ones. A checksum mismatch stops the command. If the error names a local file, inspect it
and remove it before retrying.

RBI's PDF server (`rbidocs.rbi.org.in`) may answer scripts with a "verify you are human" page
instead of the file. The downloader detects this and stops. In that case, save the PDFs from a
browser into a folder of your own, outside the repo, and import them:

```sh
uv run python scripts/lock_corpus.py --pdf-dir ~/Downloads/rbi-master-directions
```

The command fetches only the 37 RBI pages. It lists the URL and file name of every PDF missing
from the folder. Once all are present, it checks each file against the manifest checksum, refuses
any that changed, and copies them into `data/raw/`.

### Locking a new version

RBI edits a direction's PDF in place when it amends the direction, so a fresh download can stop
matching the manifest. To rebuild the manifest from `data/sources.txt`:

```sh
uv run python scripts/lock_corpus.py            # stops if any PDF changed since the last lock
uv run python scripts/lock_corpus.py --refresh  # accepts changed PDFs
```

Add `--pdf-dir <folder>` to either command to read browser-saved PDFs instead of downloading them.
The lock script reads each direction's page, takes the PDF the page links as the direction itself,
and checks that the file is a PDF. Without `--refresh`, a changed PDF stops the run and leaves both
the manifest and `data/raw/` unchanged. After a refresh, review the diff of `data/manifest.csv` and
commit it.

## Parsing

Turn the verified PDFs into one cleaned Markdown record per page:

```sh
uv run python scripts/parse_corpus.py
```

The parser first checks every PDF against its manifest checksum. A missing or changed file stops
the command before any parsing, and the error names the document. It then parses each page with
pymupdf4llm (layout engine, no OCR). It drops lines repeated on most of a document's pages, such
as the running "Reserve Bank of India (…) Directions" header and the page numbers. A page left
with under 50 characters is flagged `low_text` and kept. The command writes
`data/parsed/pages.jsonl`, which Git ignores, and the committed report
[`docs/results/m2-parse-report.md`](docs/results/m2-parse-report.md), and prints the JSONL's
SHA-256. A rerun on the same PDFs gives the same bytes. The full corpus takes about 25 minutes
on a laptop CPU.

### Formula repair

In some formulas both the parser and the PDF's own text layer lose symbols or write wrong letters.
The script finds these pages and repairs them in steps, the free ones first:

1. **Text repair** replaces damaged lines with the PDF's plain text, where that is sound.
2. **Glyph repair** corrects the formula font's letters in memory and parses the page again. A page
   is done here only if it has no stacked formula (fraction, root, sub- or superscript), because the
   parser pulls those apart.
3. **Vision** sends the page image and the corrected Markdown to Claude Haiku 5.5.

[`m2-glyph-vs-vision.md`](docs/results/m2-glyph-vs-vision.md) compares this with going straight to
vision.

A guard then checks the answer against the PDF. It must have no damaged characters, at
least 98% of the words outside formulas, exactly the numbers and letters on the page, and the numbers
of each printed row in the same order. The guard reads the page by glyph id (the shape that is
drawn), because the text layer has many formula letters wrong. A page whose answer is rejected gets a
stricter prompt with a sharper image, first on Haiku 5.5 and then on Sonnet 5.5. If that fails too,
the page keeps its text and is marked `flagged`. The guard does not check symbols or layout, so it
cannot prove that a formula is right. `data/guard_overrides.json` lists the places where the PDF
itself is wrong.

Paid answers are stored in `data/vision_cache.jsonl`, so a rerun on the same PDFs makes no API call
and needs no key. That file is converted RBI text, so Git ignores it (see [License](#license)). The
repository commits two files instead:

- `data/vision_manifest.json`: the page, PDF checksum, model, prompt version and guard version of
  each accepted answer, and the SHA-256 of its text.
- `data/vision_recipes.jsonl`: how to rebuild each accepted answer from the parser's own text. A
  recipe keeps ranges of that text and adds only what the parser got wrong, mostly formulas written
  as LaTeX (about 11% of the answers' text).

With a cache, the answers must match the manifest; if they don't, the run stops before any call.
Without one, as on a fresh clone, the run rebuilds each answer from its recipe and keeps it only if
its SHA-256 is the one in the manifest. So a clone gets the same pages as we do, with no key and no
API call. A page whose answer can't be rebuilt, for example because the parser gives other text on
another computer, is treated like any other damaged page: it goes to the models, or without a key it
is flagged.

Only pages without an accepted answer need keys:

```sh
uv run --env-file .env python scripts/parse_corpus.py   # prints the cost estimate before any call
uv run python scripts/parse_corpus.py --no-vision       # makes no API call
```

## Checks

```sh
make check   # ruff check + ruff format --check + pytest (tests cannot touch the network)
```

CI runs the same checks on every pull request and on every push to `main` (job `lint-and-test`).

## Layout

- `src/rag_eval/`: package code
  - `config.py`: settings from env vars
  - `corpus.py`: corpus locking, manifest validation, and PDF downloads
  - `parsing.py`: PDF pages to cleaned and repaired Markdown records, plus the parse report
  - `glyphs.py`: the letters a page really draws, read by glyph id
  - `glyph_repair.py`: parses a damaged page again with the right formula letters
  - `guard.py`: checks a model's answer to a page against the PDF
  - `vision.py`: rereads pages with damaged formulas with a vision model, and keeps the answers
  - `recipes.py`: rebuilds an accepted answer from the parser's text and a small recipe
  - `reproduce.py`: compares a run's results with those of the build computer
  - `llm/`: the only place that calls paid APIs. It holds the price table, ledger, budget guard and client.
- `scripts/`: command-line entry points
- `data/`: corpus sources and manifest, the vision manifest and recipes, the reproduce baseline, and
  gitignored downloads and answers
- `experiments/`: scripts behind a decision or a results table, such as the guard's damage test
- `tests/`: mirrors `src/`
- `runs/` (gitignored): per-run call logs and the spend ledger
- `docs/sessions/`: one report per build session

## License

Project code is MIT licensed. [Project license](LICENSE)

The corpus documents are published by the Reserve Bank of India on
[rbi.org.in](https://www.rbi.org.in/). Text © Reserve Bank of India. This repository does not
redistribute the documents. It commits only each document's public page, PDF URL, and checksum, and
the scripts download the PDFs from RBI's site. The links in `data/manifest.csv` point to RBI's public
pages and PDFs.

RBI's [website policy](https://www.rbi.org.in/Scripts/Disclaimer.aspx) (checked 2026-12-15) says that
its material "may be reproduced accurately and without modification", "subject to appropriate
acknowledgement of the RBI as the source". The parsed pages and the vision answers are converted text:
Markdown, with formulas rewritten as LaTeX. They are not copies without modification, so they stay on
your machine. The repo commits their hashes, and recipes that hold only the short pieces the parser
got wrong, mostly formulas. The reports in `docs/` quote short passages to show
what the parser got right or wrong.

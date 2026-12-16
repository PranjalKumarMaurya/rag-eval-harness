# rag-eval-harness

A retrieval-augmented generation (RAG) project over Reserve Bank of India (RBI) Master Directions
for commercial banks. The evaluation harness is designed around fixed test sets, reported results,
and a hard cap on API spend.

**Status.** Built so far: the corpus (M1), the budget-checked LLM client, parsing with formula
repair (M2), a golden set of 50 questions with RBI's own words as evidence (M3), and chunking with
citations (M4). Retrieval, answer generation, and evaluation are later milestones.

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
| Check the documents | M1 | Checks the 37 RBI PDFs in the repo, and can compare them with RBI's site |
| Turn the PDFs into text, and repair damaged pages | M2 | Parses 2,641 pages and repairs the damaged ones |
| Compare every page | M2 | Compares a fingerprint of every page, so one changed character shows |
| Check the golden set | M3 | Checks the 50 questions' rules and test lock, and finds each quote on its page |
| Cut the pages into chunks | M4 | Cuts every document three ways, checks each comes back whole, and finds each quote in one unit |

- The script says what it is doing at each point. It waits for Enter only at the start, before it
  contacts RBI's site, and before anything would be paid.
- Each result is marked `same` or `different` next to the build computer's, and a summary ends the
  run. Everything shown is also saved under `runs/reproduce/`.
- It needs no API key. If a page still needs a model on your computer, the script shows the
  estimated cost and asks for a key and a spending limit. It checks the key for free first, asks
  again if it is wrong, and never shows or saves it. Press Enter at the key question to skip.
- Parsing takes most of the time. It uses one process per CPU core: on GitHub's 3- and 4-core
  machines the whole run takes about 6 minutes.

If a result is different: when a library version differs, run `uv sync --locked` and try again.
When only some pages differ, the layout model may round differently on your processor. Please open
an issue with the saved output either way, so we can look.

You can also see the results without running anything: the `Reproduce` workflow runs this script
on fresh Linux, Windows and macOS machines after every push, and shows its summary on each run's
page in [GitHub Actions](https://github.com/PranjalKumarMaurya/rag-eval-harness/actions/workflows/reproduce.yml).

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

The corpus is 37 RBI Master Directions for commercial banks. The repo keeps an exact copy of each
PDF, as RBI publishes it, in [`data/raw/`](data/raw/NOTICE.md), so a clone has everything it needs.
[`data/sources.txt`](data/sources.txt) lists their RBI page IDs. For each one,
[`data/manifest.csv`](data/manifest.csv) records the title, public page, PDF URL, SHA-256 hash,
size, retrieval date, and the "Updated as on" date from the title, when RBI gives one.

From the repo root, verify the PDFs against the manifest:

```sh
uv run python scripts/download_corpus.py
```

It needs no API key. It downloads a PDF from RBI only if one is missing, waiting at least 1.5 s
between requests. A checksum mismatch stops it; `git checkout -- data/raw` brings back the repo's
copies.

### Updating to RBI's latest versions

RBI amends a direction by publishing a new PDF, or by editing the PDF in place. We move this repo to
the new versions when RBI publishes them, and you can do the same in your own clone. To see whether
anything changed since the repo's copies were taken (this writes nothing):

```sh
uv run python scripts/check_rbi.py
```

RBI's PDF server usually answers scripts with a "verify you are human" page. So the check compares
what each direction's page says: the PDF it links and its "Updated as on" date. It can't see an edit
that keeps both. To move to the new versions:

1. Save each changed PDF from a browser into a folder outside the repo, under the file name in its
   link. Step 2 lists the link of any PDF it still needs.
2. Lock them. This reads every direction's page, takes the PDFs you saved, keeps the repo's copy of
   every direction whose link hasn't changed, and rewrites `data/manifest.csv` and `data/raw/`:

   ```sh
   uv run python scripts/lock_corpus.py --pdf-dir ~/Downloads/rbi --refresh
   ```

   Without `--refresh`, a changed PDF stops the lock and nothing is written. Without `--pdf-dir`,
   the lock downloads every PDF itself, which RBI's server usually refuses. Review
   `git diff data/manifest.csv` before going on.
3. Parse again. Pages of the changed directions that need a model print a cost estimate first, and
   need keys (see [Setup](#setup)):

   ```sh
   uv run --env-file .env python scripts/parse_corpus.py
   ```

4. Run `uv run python scripts/reproduce.py`. The changed directions now show as `different` from the
   old results, as expected. Run it again with `--record` to make these the results to compare with.
5. Commit the PDFs, the manifests, the recipes, the report and the baseline together.

#### Or with Claude Code

Start Claude Code in the repo folder (see [Reproduce our results](#reproduce-our-results)) and
paste:

```text
Update this repo to RBI's latest Master Directions. Follow "Updating to RBI's latest versions" in
README.md step by step, and tell me what you find at each step. Run
`uv run python scripts/check_rbi.py`; if nothing changed, stop there. For each changed direction,
get its new PDF into a folder outside the repo: if you can control a browser, download it there;
if not, give me the links to save, and wait. After the lock, show me `git diff data/manifest.csv`.
Parsing may make paid calls: never read .env or my keys; give me the command to run myself, and
wait. Don't commit or push until I ask.
```

Whenever a step needs your API key or your answers, Claude stops and gives you the command. Run it
in a second terminal, then tell Claude it has finished.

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
SHA-256. A rerun on the same PDFs gives the same bytes. It parses the documents in one process
per CPU core (`--workers N` to choose); the pages are the same with any number of processes.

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

## Golden set

`data/golden/golden.jsonl` holds the questions the evaluation scores against: 50 questions about the
37 directions, one JSON object per line. Each has a short answer and, if it can be answered from
the directions, its evidence: the document, the page and an exact quote from that page. Evidence
names a page and a quote, not a chunk, so it still holds when later modules split the pages.

| Field | Meaning |
|---|---|
| `type` | lookup 12, number 10, table 8, formula 6, multi 9 (3 of them join two directions), unanswerable 5 |
| `split` | `dev` (35 questions) for tuning; `test` (15) for the reported results, locked |
| `evidence` | document, page and exact quote (20 to 300 characters of the parsed page) |
| `drafted_by`, `verified_by` | who wrote the question, and who checked it against the PDF |

**Who made it.** Claude Haiku 5.5 drafted 108 candidates from sampled pages ($0.0607 in all).
Claude Opus 5.5 checked each one against its PDF page, kept 45, and wrote the 5 unanswerable
questions: banking questions the directions don't answer, to see whether a system says so instead of
inventing an answer. The owner then spot-checked the 15 test questions on 2026-12-16: each quote
found on its PDF page, each answer matching it, all correct (`data/golden/spot_check.jsonl`). No
banking expert checked the set. Each answer is RBI's own text, so you can check any question
yourself: open `data/raw/<doc_id>.pdf` at the page and find the quote.
[`m3-golden-set.md`](docs/results/m3-golden-set.md) gives the counts, the cost, why drafts were
rejected, and the set's limits.

**Rules in force now, and from April 1, 2027.** Some directions take effect later and replace rules
in force now (rbi-13399 beside rbi-13159, for example). A question whose answer could differ between
them names its direction.

Build it again from new drafts (the drafts and decisions stay in `runs/golden/`, which Git ignores):

```sh
uv run python scripts/draft_golden.py --estimate          # the plan and its cost; calls nothing
uv run --env-file .env python scripts/draft_golden.py     # paid (cap $0.50); asks before any call
uv run python scripts/review_golden.py review             # accept, edit or reject each draft
uv run python scripts/review_golden.py add                # write a question yourself
uv run python scripts/review_golden.py finalize           # check, split, write golden.jsonl and test.lock
uv run python scripts/review_golden.py report             # write docs/results/m3-golden-set.md
```

`review` asks four yes/no questions before it accepts a draft. `finalize` refuses a set that breaks a
rule: the counts above, at least 20 documents, at most 4 questions on one document, every quote on
its page, no two questions nearly the same.

**Changing the test split on purpose.** `data/golden/test.lock` holds the SHA-256 of the 15 test
questions; a test and the reproduce step fail when they change. To change them, edit `golden.jsonl`,
run `uv run python scripts/review_golden.py lock`, record the reproduce baseline again (see
[When you add a module](#when-you-add-a-module)), and say why in the commit. Results from before
and after the change can't be compared.

**After an RBI update.** The reproduce step lists every quote that is no longer on its page. Correct
those questions in `golden.jsonl` from the new PDF, or replace them, then run `lock` if a test
question changed.

### Or check it with Claude Code

```text
Check this repo's golden set against the RBI PDFs. Read "Golden set" in README.md. Pick 10
questions from data/golden/golden.jsonl at random. For each, open data/raw/<doc_id>.pdf at its
page, find each quote, and tell me whether the answer says what the quotes say. Don't change any
file, don't read .env, and make no paid API call.
```

## Chunking

Search will not match a whole direction; it matches small pieces of one, called **units**. To cut
them, each direction's parsed pages are joined into one text, so a paragraph that runs across a page
break stays in one piece. Footnotes at the foot of a page are kept apart from the text, and moved
past the sentence the page break cut. Every unit keeps its pages and the exact characters it covers
on each, so an answer can cite the page. Units are grouped into **sections** (the paragraphs under
one heading, at most 8,000 characters) for a reader who needs more than one unit.

Three strategies cut the same text and write the same record, so the evaluation can compare them:

| Strategy | How it cuts | Units |
|---|---|---|
| `structure` (default) | one numbered paragraph or sub-paragraph per unit; tables and footnotes apart; over 3,000 characters, by sub-paragraphs, then sentences, and a table by rows with its header repeated | 7,961 |
| `recursive` | blocks, then lines, then sentences, packed to about 1,800 characters | 3,025 |
| `fixed` | every 1,800 characters, at a space: the baseline | 2,699 |

| Field | Meaning |
|---|---|
| `unit_id`, `kind` | `<doc_id>:0001`; paragraph, subparagraph, table, footnote, contents or text |
| `page_start`, `page_end`, `spans` | the pages, and the exact character ranges on each, of the unit's text |
| `section_path`, `para_numbers`, `context` | where it sits: "title > chapter > section > para N" |
| `text`, `copied_chars` | the text; a later part of a table starts with its header, copied (`copied_chars` long) |
| `prev`, `next`, `parent`, `children` | the units around it, its section, and its sub-paragraphs, tables and footnotes |
| `refs`, `refs_unresolved`, `refs_documents` | structure only: the paragraphs, annexes and footnotes it refers to; the references it could not link (Acts, circulars); other directions named by title |

```sh
uv run python scripts/chunk_corpus.py                  # structure: data/chunks/structure/
uv run python scripts/chunk_corpus.py --strategy all   # all three strategies
uv run python scripts/chunk_corpus.py --report         # all three, and docs/results/m4-chunking.md
```

It reads `data/parsed/pages.jsonl` (run `scripts/parse_corpus.py` first), takes a few seconds, and
calls nothing. A strategy's files are written only if every document comes back whole: its units,
joined, give back every character of every page exactly once. `data/chunks/` holds RBI text, so Git
ignores it and CI fails if any of it is tracked.

**Results.** All three strategies give back all 37 documents whole. Structure and recursive hold
every one of the 72 golden quotes in one unit; fixed holds 65, because it cuts 7 of them in two.
Structure links 95% of its references to paragraphs, annexes and footnotes; references to Acts,
circulars and amendments stay unresolved. [`m4-chunking.md`](docs/results/m4-chunking.md) gives sizes,
kinds, where cuts fall, how much of a unit each quote is (dilution), and the paths between the
evidence of multi questions. Which kinds to search (contents pages, for example) is decided in M6.

**After an RBI update**, run the parse again, then `chunk_corpus.py --report`. The reproduce step
shows the new unit counts and hashes as `different`; check the results page, then record the
baseline again (see [When you add a module](#when-you-add-a-module)).

### Or look at it with Claude Code

```text
Show me how this repo cuts the RBI directions into chunks. Read "Chunking" in README.md. If
data/parsed/pages.jsonl is missing, tell me to run the reproduce script first (it parses the PDFs)
and stop. Otherwise run `uv run python scripts/chunk_corpus.py` (free, no API). Pick 5 units from
data/chunks/structure/units.jsonl at random. For each, open data/raw/<doc_id>.pdf at page_start
and tell me whether the unit's text is on that page and whether its context names the right
chapter and paragraph. Don't change any file, don't read .env, and make no paid API call.
```

## Checks

```sh
make check   # ruff check + ruff format --check + pyright + pytest without slow tests
make test    # every test, slow ones too (tests cannot touch the network)
```

Mutation testing of the guard is run by hand, not in CI; the results and the commands are in
`docs/results/m2b-mutation.md`.

CI runs the same checks on every pull request and on every push to `main` or a module branch (job
`lint-and-test`), and also measures test coverage: the log lists the lines no test runs, and the total
appears as a notice on the run's page. There is no minimum yet. The `Reproduce` workflow then runs
`scripts/reproduce.py --no-rbi-check` on fresh Linux, Windows and macOS machines and compares every
result with `data/reproduce_baseline.json`.
Both are free for a public repository and need no API key. The heavy runs happen there; run
`make check` locally before every commit.

## Layout

- `src/rag_eval/`: package code
  - `config.py`: settings from env vars
  - `corpus.py`: corpus locking, manifest validation, PDF downloads, and the check for newer versions
  - `parsing.py`: PDF pages to cleaned and repaired Markdown records, plus the parse report
  - `glyphs.py`: the letters a page really draws, read by glyph id
  - `glyph_repair.py`: parses a damaged page again with the right formula letters
  - `guard.py`: checks a model's answer to a page against the PDF
  - `vision.py`: rereads pages with damaged formulas with a vision model, and keeps the answers
  - `recipes.py`: rebuilds an accepted answer from the parser's text and a small recipe
  - `golden.py`: the golden set: its format and checks, drafting, review, and its report
  - `chunking/`: pages to units and sections by three strategies, with references, measures and
    the results page
  - `reproduce.py`: compares a run's results with those of the build computer
  - `llm/`: the only place that calls paid APIs. It holds the price table, ledger, budget guard and client.
- `scripts/`: command-line entry points
- `data/`: corpus sources and manifest, the RBI PDFs (`raw/`), the vision manifest and recipes, the
  golden set (`golden/`), the reproduce baseline, and the gitignored parsed pages, answers and
  chunks
- `experiments/`: scripts behind a decision or a results table, such as the guard's damage test
- `tests/`: mirrors `src/`
- `runs/` (gitignored): per-run call logs and the spend ledger
- `docs/sessions/`: one report per build session

## License

Project code is MIT licensed. [Project license](LICENSE)

The corpus documents are published by the Reserve Bank of India on
[rbi.org.in](https://www.rbi.org.in/). Source: Reserve Bank of India. © Reserve Bank of India. The
repo keeps exact, unmodified copies of the 37 PDFs in `data/raw/`, so that anyone can repeat the
results. [`data/raw/NOTICE.md`](data/raw/NOTICE.md) and `data/manifest.csv` credit each one with its
title, its page on RBI's site and its original link; those links point to RBI's public pages and
PDFs. We update the copies when RBI publishes new versions, and will remove them if RBI asks.

RBI's [website policy](https://www.rbi.org.in/Scripts/Disclaimer.aspx) (checked 2026-12-15) says that
its material "may be reproduced accurately and without modification", "subject to appropriate
acknowledgement of the RBI as the source". The parsed pages and the vision answers are converted text:
Markdown, with formulas rewritten as LaTeX. They are not copies without modification, so they stay on
your machine. The repo commits their hashes, and recipes that hold only the short pieces the parser
got wrong, mostly formulas. The reports in `docs/` quote short passages to show
what the parser got right or wrong. The golden set (`data/golden/golden.jsonl`) quotes short
passages as evidence, each with its document and page. The quotes come from the parsed text, so
where the PDF has a table or a formula a quote can hold Markdown or LaTeX.

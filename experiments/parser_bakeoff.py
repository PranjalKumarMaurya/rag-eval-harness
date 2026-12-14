"""Parser bake-off for M2: pdfplumber vs pymupdf4llm on 12 pages of the RBI corpus.

Run with: uv run --with pdfplumber==0.11.11 python experiments/parser_bakeoff.py [--rewrite-doc]
pdfplumber lost the bake-off and is no longer a project dependency; --with adds the version the
committed results came from for this one run.

1. Picks 12 pages from data/raw and saves them to experiments/bakeoff_pages.json. Reruns reuse
   that file; delete it to reselect. pdfplumber's find_tables() and extract_words() decide.
   A "data table" has at least 2 rows with a filled cell; an "empty table" has no filled cell.
   - 5 TABLE pages: most data tables first, at most 2 per document, never a FORM page;
   - 2 FORM pages: at least 80% of the page's tables empty (blank forms of character boxes),
     most empty tables first, at most 1 per document;
   - 5 TEXT pages: no tables, most words first, at most 1 per document, never pages 1-2;
   ties go to the lower document_id, then the lower page.
2. Writes runs/bakeoff/<document_id>_p<page>/ with page.png (150 dpi), pdfplumber.md,
   pymupdf4llm.md and reference.txt (PyMuPDF plain text, the word-recall reference).
3. Prints per-page metrics and writes runs/bakeoff/metrics.csv.
4. Writes docs/results/m2-parser-bakeoff.md with an empty scoring sheet, but only if that file
   does not exist yet, so a rerun cannot wipe the scores (--rewrite-doc regenerates it).

Page numbers are 1-based wherever a person reads them; the PDF libraries count from 0.
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf
import pymupdf4llm
from pdfplumber.page import Page

from rag_eval.corpus import load_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
RAW_DIR = ROOT / "data" / "raw"
PAGES_FILE = ROOT / "experiments" / "bakeoff_pages.json"
OUT_DIR = ROOT / "runs" / "bakeoff"
RESULTS_DOC = ROOT / "docs" / "results" / "m2-parser-bakeoff.md"

TABLE_PAGES = 5
FORM_PAGES = 2
TEXT_PAGES = 5
MAX_TABLE_PAGES_PER_DOCUMENT = 2
MAX_FORM_PAGES_PER_DOCUMENT = 1
MAX_TEXT_PAGES_PER_DOCUMENT = 1
MIN_FILLED_ROWS = 2  # a data table has at least this many rows with a filled cell
FORM_EMPTY_SHARE = 0.8  # a form page has at least this share of its tables empty
FIRST_TEXT_PAGE = 3  # pages 1-2 of each direction are the cover and contents
DPI = 150

WORD = re.compile(r"[^\W_]+")  # letters and digits; Markdown's _ * | # never form a word
SEPARATOR_CELL = re.compile(r":?-+:?")  # one cell of a Markdown table's |---| row
UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


@dataclass(frozen=True)
class PageStats:
    """pdfplumber's table and word counts for one page."""

    document_id: str
    page: int
    tables: int
    empty_tables: int
    data_tables: int
    words: int

    @property
    def is_form(self) -> bool:
        """Whether at least FORM_EMPTY_SHARE of the page's tables are empty."""
        return self.tables > 0 and self.empty_tables / self.tables >= FORM_EMPTY_SHARE


@dataclass(frozen=True)
class Pick:
    """One page chosen for the bake-off; kind is "table", "form" or "text"."""

    document_id: str
    page: int
    kind: str
    tables: int
    empty_tables: int
    data_tables: int
    words: int

    @property
    def label(self) -> str:
        """The page's folder name under runs/bakeoff/, e.g. rbi-13729_p5."""
        return f"{self.document_id}_p{self.page}"


@dataclass(frozen=True)
class Metrics:
    """The automatic measures of one library's output for one page."""

    document_id: str
    page: int
    kind: str
    library: str
    chars: int
    words: int
    tables: int
    empty_tables: int
    cells: int
    word_recall: float


# --- page selection --------------------------------------------------------------------------


def filled_rows(rows: list[list[str | None]] | list[list[str]]) -> int:
    """Table rows -> how many have at least one cell with visible text (0 means empty table)."""
    return sum(any((cell or "").strip() for cell in row) for row in rows)


def scan_document(path: Path, document_id: str) -> list[PageStats]:
    """PDF path -> pdfplumber's table counts (all, empty, data) and word count for every page."""
    stats: list[PageStats] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            filled = [filled_rows(table.extract()) for table in page.find_tables()]
            stats.append(
                PageStats(
                    document_id,
                    number,
                    tables=len(filled),
                    empty_tables=sum(count == 0 for count in filled),
                    data_tables=sum(count >= MIN_FILLED_ROWS for count in filled),
                    words=len(page.extract_words()),
                )
            )
            page.close()  # drop the page's cached characters; 2,641 pages would pile up
    return stats


def take(ranked: list[PageStats], kind: str, count: int, per_document: int) -> list[Pick]:
    """Ranked pages -> the first `count`, skipping a page once its document has `per_document`."""
    picks: list[Pick] = []
    taken = Counter[str]()
    for stats in ranked:
        if len(picks) == count:
            break
        if taken[stats.document_id] < per_document:
            picks.append(Pick(kind=kind, **asdict(stats)))
            taken[stats.document_id] += 1
    return picks


def select_pages(stats: list[PageStats]) -> list[Pick]:
    """Every page's stats -> the TABLE, FORM and TEXT picks (rules in the docstring)."""
    # A form page can also hold a data table (rbi-13164 p51 has a timings grid). Form wins, so
    # the three types never overlap and blank-box pages never enter the TABLE sample.
    table_pages = sorted(
        (page for page in stats if page.data_tables > 0 and not page.is_form),
        key=lambda page: (-page.data_tables, page.document_id, page.page),
    )
    form_pages = sorted(
        (page for page in stats if page.is_form),
        key=lambda page: (-page.empty_tables, page.document_id, page.page),
    )
    text_pages = sorted(
        (page for page in stats if page.tables == 0 and page.page >= FIRST_TEXT_PAGE),
        key=lambda page: (-page.words, page.document_id, page.page),
    )
    return (
        take(table_pages, "table", TABLE_PAGES, MAX_TABLE_PAGES_PER_DOCUMENT)
        + take(form_pages, "form", FORM_PAGES, MAX_FORM_PAGES_PER_DOCUMENT)
        + take(text_pages, "text", TEXT_PAGES, MAX_TEXT_PAGES_PER_DOCUMENT)
    )


def load_or_select(document_ids: list[str]) -> dict[str, Any]:
    """Document IDs -> the saved selection, scanning the corpus to make one if none is saved."""
    if PAGES_FILE.exists():
        print(f"Reusing {PAGES_FILE.relative_to(ROOT)} (delete it to reselect)")
        return json.loads(PAGES_FILE.read_text(encoding="utf-8"))

    stats: list[PageStats] = []
    for document_id in document_ids:
        pages = scan_document(RAW_DIR / f"{document_id}.pdf", document_id)
        tables = sum(page.tables for page in pages)
        empty = sum(page.empty_tables for page in pages)
        print(
            f"Scanned {document_id}: {len(pages)} pages, {tables} tables ({empty} empty)",
            flush=True,
        )
        stats.extend(pages)

    selection = {
        "selected_with": f"pdfplumber {pdfplumber.__version__}",
        "documents": len(document_ids),
        "pages_scanned": len(stats),
        "pages": [asdict(pick) for pick in select_pages(stats)],
    }
    PAGES_FILE.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Saved the selection to {PAGES_FILE.relative_to(ROOT)}")
    return selection


# --- the two parsers -------------------------------------------------------------------------


def markdown_cell(value: str | None) -> str:
    """Table cell text -> one Markdown cell: None becomes "", whitespace runs one space."""
    return " ".join((value or "").split()).replace("|", r"\|")


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Table rows -> a Markdown table whose header is the first row; "" for an empty table."""
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        return ""
    cells = [[markdown_cell(value) for value in row] + [""] * (width - len(row)) for row in rows]
    lines = [cells[0], ["---"] * width, *cells[1:]]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def pdfplumber_markdown(page: Page) -> str:
    """pdfplumber page -> its text lines and Markdown tables, in top-to-bottom order."""
    tables = page.find_tables()
    boxes = [table.bbox for table in tables]

    def outside_tables(obj: dict[str, Any]) -> bool:
        """Keep an object unless its centre lies inside one of the page's tables."""
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in boxes)

    lines = page.filter(outside_tables).extract_text_lines(return_chars=False)
    blocks = [(line["top"], line["text"]) for line in lines]
    # A blank line before and after each table, or Markdown would read it as paragraph text.
    blocks += [(table.bbox[1], f"\n{table_to_markdown(table.extract())}\n") for table in tables]
    blocks.sort(key=lambda block: block[0])  # stable: a line and a table at one height keep order
    return "\n".join(text for _, text in blocks).strip() + "\n"


def pymupdf4llm_markdown(doc: pymupdf.Document, index: int) -> str:
    """Open PDF and 0-based page index -> pymupdf4llm's Markdown for that page."""
    # use_ocr=False: the corpus is born-digital, and OCR would make the output depend on
    # whether Tesseract happens to be installed. Every other option keeps its default.
    return pymupdf4llm.to_markdown(doc, pages=[index], use_ocr=False)


# --- metrics ---------------------------------------------------------------------------------


def words(text: str) -> list[str]:
    """Text -> its words: runs of letters and digits after NFKC normalising and casefolding."""
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def row_cells(line: str) -> list[str]:
    """A Markdown table row such as "| a | b |" -> its cells, honouring escaped pipes."""
    return [cell.strip() for cell in UNESCAPED_PIPE.split(line[1:-1])]


def is_row(line: str) -> bool:
    """Whether a stripped line looks like a Markdown table row."""
    return len(line) > 1 and line.startswith("|") and line.endswith("|")


def markdown_tables(markdown: str) -> list[list[list[str]]]:
    """Markdown -> its pipe tables, each a list of rows of cells, without the |---| row.

    One parser for both libraries' output, so "tables" and "cells" count what chunking will
    receive rather than what each library says it found.
    """
    lines = [line.strip() for line in markdown.splitlines()]
    tables: list[list[list[str]]] = []
    i = 0
    while i + 1 < len(lines):
        header, separator = lines[i], lines[i + 1]
        if not (
            is_row(header)
            and is_row(separator)
            and all(SEPARATOR_CELL.fullmatch(cell) for cell in row_cells(separator))
        ):
            i += 1
            continue
        rows = [row_cells(header)]
        i += 2
        while i < len(lines) and is_row(lines[i]):
            rows.append(row_cells(lines[i]))
            i += 1
        tables.append(rows)
    return tables


def measure(pick: Pick, library: str, markdown: str, reference: set[str]) -> Metrics:
    """One library's Markdown for a page and the reference word set -> its metrics."""
    output_words = words(markdown)
    tables = markdown_tables(markdown)
    return Metrics(
        document_id=pick.document_id,
        page=pick.page,
        kind=pick.kind,
        library=library,
        chars=len(markdown),
        words=len(output_words),
        tables=len(tables),
        empty_tables=sum(filled_rows(table) == 0 for table in tables),
        cells=sum(len(row) for table in tables for row in table),
        word_recall=len(reference & set(output_words)) / len(reference),
    )


# --- running and reporting -------------------------------------------------------------------


def run_page(pick: Pick) -> list[Metrics]:
    """A picked page -> its files in runs/bakeoff/<label>/ and one Metrics per library."""
    out = OUT_DIR / pick.label
    out.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{pick.document_id}.pdf"
    index = pick.page - 1
    with pymupdf.open(path) as doc, pdfplumber.open(path) as pdf:
        doc[index].get_pixmap(dpi=DPI).save(out / "page.png")
        reference = doc[index].get_text()
        outputs = {
            "pdfplumber": pdfplumber_markdown(pdf.pages[index]),
            "pymupdf4llm": pymupdf4llm_markdown(doc, index),
        }
    (out / "reference.txt").write_text(reference, encoding="utf-8")
    reference_words = set(words(reference))
    metrics = []
    for library, markdown in outputs.items():
        (out / f"{library}.md").write_text(markdown, encoding="utf-8")
        metrics.append(measure(pick, library, markdown, reference_words))
    return metrics


def write_metrics_csv(metrics: list[Metrics], path: Path) -> None:
    """Metrics -> a CSV file with one row per page and library."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(Metrics)])
        writer.writeheader()
        for row in metrics:
            writer.writerow({**asdict(row), "word_recall": round(row.word_recall, 4)})


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """Header and rows -> a padded Markdown table that also reads well in a terminal."""
    widths = [max(len(line[i]) for line in [header, *rows]) for i in range(len(header))]

    def render(cells: list[str]) -> str:
        return (
            "| "
            + " | ".join(cell.ljust(width) for cell, width in zip(cells, widths, strict=True))
            + " |"
        )

    separator = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([render(header), separator, *(render(row) for row in rows)])


def metrics_table(metrics: list[Metrics]) -> str:
    """Metrics -> the per-page Markdown table that is printed and put in the results doc."""
    header = [
        "page",
        "type",
        "library",
        "chars",
        "words",
        "tables",
        "empty tables",
        "cells",
        "word recall",
    ]
    rows = [
        [
            f"{row.document_id}_p{row.page}",
            row.kind,
            row.library,
            str(row.chars),
            str(row.words),
            str(row.tables),
            str(row.empty_tables),
            str(row.cells),
            f"{row.word_recall:.1%}",
        ]
        for row in metrics
    ]
    return markdown_table(header, rows)


def results_doc(selection: dict[str, Any], picks: list[Pick], metrics: str) -> str:
    """Selection, picks and the metrics table -> the results doc, scoring sheet left empty."""
    page_list = markdown_table(
        ["page", "type", "document", "page no.", "tables", "empty", "data tables", "words"],
        [
            [
                pick.label,
                pick.kind,
                pick.document_id,
                str(pick.page),
                str(pick.tables),
                str(pick.empty_tables),
                str(pick.data_tables),
                str(pick.words),
            ]
            for pick in picks
        ],
    )
    scoring = markdown_table(
        [
            "page",
            "type",
            "pdfplumber tables intact?",
            "pymupdf4llm tables intact?",
            "reading order ok (each)?",
            "words lost (each)?",
            "form: empty boxes dropped or kept as noise? (each)",
            "notes",
        ],
        [[pick.label, pick.kind, "", "", "", "", "", ""] for pick in picks],
    )
    return f"""# M2 parser bake-off: pdfplumber vs pymupdf4llm

Which library should parse the RBI Master Directions? This compares both on the same 12 pages.
Generated by `experiments/parser_bakeoff.py` on {date.today().isoformat()}; the scoring sheet and
the decision are filled in by hand.

To compare a page, open `runs/bakeoff/<page>/`: `page.png` is the original page at 150 dpi,
next to `pdfplumber.md`, `pymupdf4llm.md` and `reference.txt` (the recall reference).

## Setup

- **pdfplumber {pdfplumber.__version__}** (MIT). Tables come from `find_tables()` with default
  settings, each rendered as a Markdown table whose header is the first row. Text comes from
  `extract_text_lines()` over the characters outside those tables. Lines and tables are ordered
  by their top edge, so each table sits where it appears on the page.
- **pymupdf4llm {pymupdf4llm.__version__}** on PyMuPDF {pymupdf.__version__} (AGPL-3.0 or
  Artifex commercial licence). `to_markdown(doc, pages=[i], use_ocr=False)` with the default
  layout engine; page headers and footers are kept, as pdfplumber keeps them.
- Page images and the recall reference come from PyMuPDF: `get_pixmap(dpi=150)`, `get_text()`.
- No header/footer cleaning and no chunking: both outputs are raw.

## Pages

Scanned {selection["pages_scanned"]} pages of {selection["documents"]} directions with
{selection["selected_with"]}, counting per page the tables `find_tables()` detects, the **empty**
ones (no cell with text) and the **data tables** (at least 2 rows with a cell with text).

- TABLE pages: the most data tables, at most 2 per document; empty tables are ignored, and a
  page that qualifies as FORM is never a TABLE page.
- FORM pages: at least 80% of the detected tables empty (blank forms of character boxes), the
  most empty tables first, at most 1 per document.
- TEXT pages: no tables and the most words per `extract_words()`, at most 1 per document,
  skipping each document's pages 1-2 (cover and contents).

Ties go to the lower document_id, then the lower page. The list is saved in
`experiments/bakeoff_pages.json`. The counts below are pdfplumber's, at selection time.

{page_list}

## Metrics

- **chars**: characters in the Markdown output, markup included.
- **words**: words in the output; a word is a run of letters and digits after NFKC
  normalisation and casefolding, so Markdown markup never counts.
- **tables / cells**: pipe tables in the output and every cell in them (header row included),
  counted by one shared Markdown-table parser for both libraries.
- **empty tables**: tables in the output with no filled cell, such as a row of blank form
  boxes rendered as a table. They count in "tables" too.
- **word recall**: the share of the distinct words in PyMuPDF's plain `get_text()` that also
  appear in the output.

{metrics}

Known biases in these numbers:

- The recall reference is PyMuPDF's own text extraction, which pymupdf4llm is built on, so
  recall favours pymupdf4llm.
- TABLE and FORM pages were chosen by pdfplumber's own table detector, so they are pages where
  pdfplumber already sees tables.
- Recall compares distinct words, so a repeated word that is lost once is not counted.

## Scoring sheet

One row per page, after comparing `page.png` with both outputs. For "(each)" columns, note
pdfplumber / pymupdf4llm. The "form" column is for form rows only.

{scoring}

## Decision
"""


def main(argv: list[str] | None = None) -> int:
    """Run the bake-off end to end and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rewrite-doc",
        action="store_true",
        help=f"regenerate {RESULTS_DOC.relative_to(ROOT)} even if it exists (loses any scores)",
    )
    args = parser.parse_args(argv)

    # pymupdf4llm falls back to its legacy engine without a word if the layout engine cannot
    # load; this bake-off is about the default (layout) engine, so stop rather than compare the
    # wrong thing.
    if not pymupdf4llm._use_layout:
        print("pymupdf4llm's layout engine is not active; stopping", file=sys.stderr)
        return 1

    documents = load_manifest(MANIFEST)
    missing = [
        doc.document_id for doc in documents if not (RAW_DIR / f"{doc.document_id}.pdf").exists()
    ]
    if missing:
        print(
            f"Missing from data/raw: {', '.join(missing)}. Run scripts/download_corpus.py first.",
            file=sys.stderr,
        )
        return 1

    selection = load_or_select([doc.document_id for doc in documents])
    picks = [Pick(**page) for page in selection["pages"]]
    print("Pages:")
    for pick in picks:
        counts = (
            f"{pick.tables} tables, {pick.empty_tables} empty, {pick.data_tables} data, "
            f"{pick.words} words"
        )
        print(f"  {pick.document_id} page {pick.page} ({pick.kind}: {counts})")

    metrics = [row for pick in picks for row in run_page(pick)]
    write_metrics_csv(metrics, OUT_DIR / "metrics.csv")
    table = metrics_table(metrics)
    print(table)
    print(f"Wrote {(OUT_DIR / 'metrics.csv').relative_to(ROOT)}")

    if RESULTS_DOC.exists() and not args.rewrite_doc:
        print(f"Kept {RESULTS_DOC.relative_to(ROOT)} as it is (--rewrite-doc regenerates it)")
    else:
        RESULTS_DOC.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_DOC.write_text(results_doc(selection, picks, table), encoding="utf-8")
        print(f"Wrote {RESULTS_DOC.relative_to(ROOT)}")
    print(f"Side-by-side comparison: {OUT_DIR.relative_to(ROOT)}/<document_id>_p<page>/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

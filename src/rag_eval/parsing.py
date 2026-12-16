"""Parse the verified RBI PDFs into one cleaned, repaired Markdown record per page; report on it."""

import hashlib
import json
import multiprocessing
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal, cast

import pymupdf
import pymupdf4llm

from rag_eval.corpus import Document, read_verified_pdf

LOW_TEXT_CHARS = 50  # a cleaned page shorter than this is flagged, never dropped
CHARS_PER_TOKEN = 4  # rough rule of thumb for English text; the report labels it approximate

_WHITESPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_MARKUP = re.compile(r"</?u>|[*_]")  # pymupdf4llm's underline tags and bold/italic markers
_PAGE_NUMBER = re.compile(r"(?:-\s+)?\d{1,4}")  # "29", or "- 29" when parsed as a list item
_BLANK_RUN = re.compile(r"\n(?:[ \t]*\n){2,}")  # three or more line breaks, spaces between

# How far up the repair ladder a page went. "flagged": still damaged, nothing better was accepted.
Repair = Literal["none", "lines", "page", "glyphs", "vision", "flagged"]

GLUED_HEADER_MIN_CHARS = 30  # a shorter repeated line is too likely to start a real sentence

MATCH_RATIO = 0.95  # a raw line must be at least this similar to the damaged line it replaces
MATCH_MIN_CHARS = 20  # shorter lines are too easy to match by accident
MATCH_MAX_LINES = 12  # one Markdown paragraph may span this many lines of the PDF

_COMMENT = re.compile(r"<!--.*?-->")
_BREAK = re.compile(r"<br\s*/?>")
_INLINE_MARKUP = re.compile(r"</?\w+>|[*_~]")
# List, quote and heading markers at the start of a line.
_LINE_PREFIX = re.compile(r"\s*(?:(?:[-+>]|\*(?!\*)|#{1,6})\s+)*")
_REPLACEMENT = "\ufffd"
# The PDFs store Cambria Math's large symbols (sum, root, brackets, fraction slash) under Malayalam
# and Sinhala code points. This corpus has no text in those scripts, so any such letter is damage.
WRONG_SCRIPT = re.compile(r"[\u0d00-\u0dff]")
_MATH_RUN = re.compile(r"[\U0001d400-\U0001d7ff]+")  # mathematical alphanumerics, such as italic K
# A Hindi word with a letter of another script inside it, such as the raw layer's broken letterhead.
_MIXED_HINDI = re.compile(
    r"[\u0900-\u097f][^\W\d_\u0900-\u097f]|[^\W\d_\u0900-\u097f][\u0900-\u097f]"
)
# The bank's Hindi name in the letterhead: both the parser and the PDF's text layer get it wrong.
_LETTERHEAD = re.compile("भारतीय \ufffdर(?:\u095b|\u091c\u093c?)वर् बैंक")
_LETTERHEAD_FIXED = "भारतीय रिज़र्व बैंक"  # read from the page image


class ParsingError(RuntimeError):
    """pymupdf4llm is misconfigured or returned something the parser cannot trust."""


@dataclass(frozen=True)
class PageRecord:
    """One page of one direction: its cleaned Markdown and its citation (fields = JSON keys)."""

    document_id: str
    page: int
    title: str
    citation_url: str
    text: str
    chars: int
    low_text: bool
    repair: Repair
    damage: int  # what damage() still counts in `text`; 0 on a sound page

    @property
    def pending(self) -> bool:
        """-> whether no rung has repaired this page yet.

        Damage alone does not say so: the glyph repair can fix every letter of a formula and still
        leave its fractions in pieces.
        """
        return self.damage > 0 or self.repair == "flagged"


@dataclass(frozen=True)
class Cleaning:
    """What clean_document removed from one document.

    `patterns` pairs each normalised line removed as repeated with how many lines it removed,
    most first, so a reader can check that only boilerplate went. `glued_headers` counts the same
    lines removed from the start of a body line.
    """

    repeated_lines: int
    page_numbers: int
    patterns: tuple[tuple[str, int], ...]
    glued_headers: int = 0


@dataclass(frozen=True)
class DocumentStats:
    """One parsed document's page count, characters, low-text pages and cleaning."""

    document_id: str
    pages: int
    chars: int
    low_text_pages: tuple[int, ...]
    cleaning: Cleaning


@dataclass(frozen=True)
class ParsedDocument:
    """One document's page records, in page order, and what cleaning and repair found."""

    document: Document
    records: list[PageRecord]
    cleaning: Cleaning
    damaged_pages: tuple[int, ...]  # damaged after cleaning, before any repair

    @property
    def stats(self) -> DocumentStats:
        """The report's numbers for this document, from its records as they are now."""
        return DocumentStats(
            document_id=self.document.document_id,
            pages=len(self.records),
            chars=sum(record.chars for record in self.records),
            low_text_pages=tuple(record.page for record in self.records if record.low_text),
            cleaning=self.cleaning,
        )


@dataclass(frozen=True)
class CorpusTotals:
    """The parse report's corpus-wide totals."""

    documents: int
    pages: int
    chars: int
    approx_tokens: int
    low_text_pages: int
    repeated_lines: int
    page_numbers: int


# --- PDF -> Markdown -------------------------------------------------------------------------


def markdown_pages(content: bytes, document_id: str) -> list[str]:
    """PDF bytes -> pymupdf4llm's Markdown for each page, in page order (OCR off)."""
    # Without its layout engine pymupdf4llm silently falls back to a different, older engine,
    # which is not the one the bake-off chose.
    if not pymupdf4llm._use_layout:
        raise ParsingError("pymupdf4llm's layout engine is not active; refusing to parse")
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        page_count = doc.page_count
        # to_markdown returns one string, or with page_chunks=True a list of dicts.
        chunks = cast(
            list[dict[str, Any]], pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False)
        )
    numbers = [chunk["metadata"]["page_number"] for chunk in chunks]
    if numbers != list(range(1, page_count + 1)):
        raise ParsingError(f"{document_id}: expected pages 1..{page_count}, got {numbers}")
    return [chunk["text"] for chunk in chunks]


def plain_pages(content: bytes) -> list[str]:
    """PDF bytes -> PyMuPDF's plain text for each page: the PDF's own text layer, no Markdown."""
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        return [cast(str, page.get_text()) for page in doc]  # no option: plain text


# --- cleaning --------------------------------------------------------------------------------


def normalise(line: str) -> str:
    """A line -> its comparison key: whitespace runs collapsed, each digit run replaced by #."""
    return _DIGITS.sub("#", _WHITESPACE.sub(" ", line).strip())


def _is_candidate(line: str) -> bool:
    """Whether a line may count as repeated boilerplate: not blank, a table row or a bare number.

    Every bare number normalises to "#", so on a document with page numbers the rule would also
    delete a lone number in the body, such as a table's serial number. Page numbers have their own
    rule instead.
    """
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("|") and not _is_page_number(line)


def _is_page_number(line: str) -> bool:
    """Whether a line is only a page number, such as "29", "- 29" or "<u>64</u>"."""
    return bool(_PAGE_NUMBER.fullmatch(_MARKUP.sub("", line).strip()))


def _drop_trailing_page_number(lines: list[str]) -> bool:
    """Remove the last non-blank line in place if it is a lone page number; say if it was."""
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip():
            if _is_page_number(lines[index]):
                del lines[index]
                return True
            return False
    return False


def clean_document(pages: list[str]) -> tuple[list[str], Cleaning]:
    """One document's page Markdown -> the cleaned pages and what was removed.

    A line is boilerplate when its normalised form appears on more than half of the document's
    pages, and on at least two. Blank lines, table rows and bare numbers are never boilerplate:
    blank lines separate paragraphs, a table's |---| row recurs on every page with a table, and a
    bare number may be body text. Every occurrence of a boilerplate line is removed, also when the
    parser glued it to the start of a body line. Then a lone page number ending a page goes.
    """
    presence = Counter[str]()
    for text in pages:
        presence.update({normalise(line) for line in text.splitlines() if _is_candidate(line)})
    boilerplate = {key for key, count in presence.items() if count >= 2 and count * 2 > len(pages)}
    cleaned, removed, page_numbers = _remove_lines(pages, boilerplate)
    patterns = tuple(sorted(removed.items(), key=lambda item: (-item[1], item[0])))
    unglued = [strip_glued_headers(text, boilerplate) for text in cleaned]
    glued = sum(count for _, count in unglued)
    cleaning = Cleaning(sum(removed.values()), page_numbers, patterns, glued)
    return [text for text, _ in unglued], cleaning


def strip_glued_headers(text: str, boilerplate: Iterable[str]) -> tuple[str, int]:
    """Markdown and normalised boilerplate -> the text without headers glued to a line, and a count.

    Only the header goes: "> _Header, 2026_ where x is" becomes "> where x is". The header must be
    set in emphasis and match with its marks. Without them a sentence that begins with the
    document's title looks the same, so a plain header is left in place.
    """
    removed = 0
    for key in boilerplate:
        if len(key) < GLUED_HEADER_MIN_CHARS or key[0] not in "_*" or key[-1] not in "_*":
            continue
        header = re.escape(key).replace(r"\ ", r"\s+").replace(r"\#", r"\d+")
        glued = re.compile(rf"^({_LINE_PREFIX.pattern}){header}[ \t]+(?=\S)", re.MULTILINE)
        text, count = glued.subn(r"\1", text)
        removed += count
    return text, removed


def clean_plain(pages: list[str], cleaning: Cleaning) -> list[str]:
    """One document's plain text pages and its Markdown's cleaning -> the same lines removed.

    Plain text never decides what is boilerplate: there a list marker such as "(i)" often stands on
    its own line, and would count as repeated.
    """
    boilerplate = {normalise(strip_markup(pattern)) for pattern, _ in cleaning.patterns}
    return _remove_lines(pages, boilerplate)[0]


def clean_page(text: str, cleaning: Cleaning) -> str:
    """One page's fresh Markdown and its document's cleaning -> the same boilerplate removed."""
    boilerplate = {pattern for pattern, _ in cleaning.patterns}
    return strip_glued_headers(_remove_lines([text], boilerplate)[0][0], boilerplate)[0]


def _remove_lines(pages: list[str], boilerplate: set[str]) -> tuple[list[str], Counter[str], int]:
    """Pages and normalised boilerplate -> cleaned pages, lines removed, page numbers removed."""
    removed = Counter[str]()
    page_numbers = 0
    cleaned: list[str] = []
    for text in pages:
        kept: list[str] = []
        for line in text.splitlines():
            key = normalise(line)
            if _is_candidate(line) and key in boilerplate:
                removed[key] += 1
            else:
                kept.append(line)
        if _drop_trailing_page_number(kept):
            page_numbers += 1
        cleaned.append(_BLANK_RUN.sub("\n\n", "\n".join(kept)).strip())
    return cleaned, removed, page_numbers


# --- damage and deterministic repair ---------------------------------------------------------


def strip_markup(text: str) -> str:
    """Markdown -> its text without comments, inline tags and emphasis; <br> becomes a space."""
    return _INLINE_MARKUP.sub("", _BREAK.sub(" ", _COMMENT.sub("", text)))


def is_doubled(run: str) -> bool:
    """Whether a run of math letters is nothing but pairs: "KKhh" is, "loss" (one pair) is not."""
    return len(run) % 2 == 0 and run[::2] == run[1::2]


def damage(text: str) -> int:
    """Text -> how many damaged spots it has; 0 means sound.

    Counts U+FFFD characters, Malayalam or Sinhala letters (misencoded math symbols), runs of math
    letters in which every letter is doubled, and Hindi words with a foreign letter inside.
    """
    bare = strip_markup(text)
    return (
        bare.count(_REPLACEMENT)
        + len(WRONG_SCRIPT.findall(bare))
        + sum(is_doubled(run) for run in _MATH_RUN.findall(bare))
        + len(_MIXED_HINDI.findall(bare))
    )


def has_table(text: str) -> bool:
    """Whether a page's Markdown holds a table (its |---| row)."""
    return any(line.lstrip().startswith("|---") for line in text.splitlines())


def _match_key(text: str) -> str:
    """Text -> what line matching compares: no markup, no U+FFFD, single spaces, casefolded."""
    return _WHITESPACE.sub(" ", strip_markup(text).replace(_REPLACEMENT, " ")).strip().casefold()


def _math_letters(text: str) -> int:
    """How many math letters a text holds."""
    return sum(len(run) for run in _MATH_RUN.findall(text))


def _matching_plain_text(line: str, plain_lines: list[str]) -> str | None:
    """A damaged Markdown line -> the plain text that can replace it, or None.

    The candidates are all runs of 1 to MATCH_MAX_LINES consecutive plain lines. The most similar
    one (difflib ratio on _match_key) is used only if it reaches MATCH_RATIO, is itself sound, and
    would not drop a math letter. A worse match is never tried: that would be another sentence.
    """
    key = _match_key(line)
    if len(key) < MATCH_MIN_CHARS:
        return None
    best_ratio, best = 0.0, ""
    matcher = SequenceMatcher(None, "", key, autojunk=False)
    for start in range(len(plain_lines)):
        candidate = ""
        for part in plain_lines[start : start + MATCH_MAX_LINES]:
            # A PDF line ending in a hyphen continues a hyphenated word ("single-" + "name").
            candidate += part if not candidate or candidate.endswith("-") else f" {part}"
            matcher.set_seq1(_match_key(candidate))
            if matcher.real_quick_ratio() > best_ratio and matcher.ratio() > best_ratio:
                best_ratio, best = matcher.ratio(), candidate
    if best_ratio < MATCH_RATIO or damage(best) or _math_letters(best) < _math_letters(line):
        return None
    return best


def repair_page(text: str, plain: str) -> tuple[str, Repair]:
    """A cleaned page and the same page's cleaned plain text -> the repaired page and the rung used.

    A sound page is returned as it is. Otherwise the known letterhead is fixed, then each damaged
    line outside a table is replaced by its matching plain text. If the page is still damaged, has
    no Markdown table and its plain text is sound, the plain text replaces the whole page.
    """
    if not damage(text):
        return text, "none"
    plain_lines = [line.strip() for line in plain.splitlines() if line.strip()]
    lines = []
    for line in text.splitlines():
        line = _LETTERHEAD.sub(_LETTERHEAD_FIXED, line)
        if damage(line) and not line.lstrip().startswith("|"):
            match = _matching_plain_text(line, plain_lines)
            if match is not None:
                prefix = _LINE_PREFIX.match(line)
                line = (prefix.group() if prefix else "") + match
        lines.append(line)
    repaired = "\n".join(lines)
    if damage(repaired) and not has_table(text) and plain.strip() and not damage(plain):
        return plain, "page"
    return (repaired, "lines") if repaired != text else (text, "none")


def update_record(record: PageRecord, text: str, repair: Repair) -> PageRecord:
    """A record, its new text and the rung that produced it -> the record with its counts redone."""
    return replace(
        record,
        text=text,
        chars=len(text),
        low_text=len(text) < LOW_TEXT_CHARS,
        repair=repair,
        damage=damage(text),
    )


# --- documents and corpus --------------------------------------------------------------------


def parse_document(document: Document, content: bytes) -> ParsedDocument:
    """A manifest document and its verified PDF bytes -> its cleaned and repaired page records."""
    pages, cleaning = clean_document(markdown_pages(content, document.document_id))
    plain = clean_plain(plain_pages(content), cleaning)
    records = []
    for number, (text, plain_text) in enumerate(zip(pages, plain, strict=True), start=1):
        repaired, repair = repair_page(text, plain_text)
        records.append(
            PageRecord(
                document_id=document.document_id,
                page=number,
                title=document.title,
                citation_url=document.citation_url,
                text=repaired,
                chars=len(repaired),
                low_text=len(repaired) < LOW_TEXT_CHARS,
                repair=repair,
                damage=damage(repaired),
            )
        )
    damaged = tuple(number for number, text in enumerate(pages, start=1) if damage(text))
    return ParsedDocument(document, records, cleaning, damaged)


def parse_corpus(
    documents: list[Document], raw_dir: Path, workers: int = 1
) -> Iterator[ParsedDocument]:
    """Manifest documents and the raw PDF folder -> one ParsedDocument each.

    Every PDF is read and checked against the manifest before the first one is parsed, so a
    missing or changed file stops the run in seconds (CorpusError naming the document).
    With one worker the documents come by document_id. With more, each worker process parses
    whole documents, the largest first so the longest one never starts last, and they come in
    the order they finish; a document's pages are the same either way.
    """
    ordered = sorted(documents, key=lambda document: document.document_id)
    jobs = [(document, read_verified_pdf(document, raw_dir)) for document in ordered]
    if workers <= 1 or len(jobs) <= 1:
        for document, content in jobs:
            yield parse_document(document, content)
        return
    jobs.sort(key=lambda job: len(job[1]), reverse=True)  # file size: the best guess of work
    pool = ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)),
        mp_context=multiprocessing.get_context("spawn"),  # the same start on every system
        initializer=_one_thread_per_model,
    )
    try:
        futures = [pool.submit(parse_document, document, content) for document, content in jobs]
        for future in as_completed(futures):
            yield future.result()
    finally:
        pool.shutdown(cancel_futures=True)  # after an error, the documents not started never run


def available_cores() -> int:
    """This process's usable CPU cores (a container or a CPU limit can allow fewer than exist)."""
    if hasattr(os, "sched_getaffinity"):  # Linux
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _one_thread_per_model() -> None:
    """In a worker process: the layout model runs on one core, so workers don't fight over cores.

    pymupdf-layout makes its ONNX sessions on first use with default options, which start one
    thread per core. Its sessions are made with `onnxruntime.SessionOptions()`, so options with
    one thread are handed out from here on; the process parses nothing before this runs.
    """
    import onnxruntime

    make_options = onnxruntime.SessionOptions

    def one_thread() -> onnxruntime.SessionOptions:
        options = make_options()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return options

    onnxruntime.SessionOptions = one_thread


def write_pages(records: Iterable[PageRecord], path: Path) -> str:
    """Page records -> a JSONL file sorted by document_id then page; returns its SHA-256."""
    ordered = sorted(records, key=lambda record: (record.document_id, record.page))
    content = "".join(json.dumps(asdict(record), ensure_ascii=False) + "\n" for record in ordered)
    data = content.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")  # a crash never leaves a half-written file
    temporary.write_bytes(data)
    temporary.replace(path)
    return hashlib.sha256(data).hexdigest()


# --- report ----------------------------------------------------------------------------------


def corpus_totals(stats: list[DocumentStats]) -> CorpusTotals:
    """Per-document stats -> corpus-wide totals."""
    chars = sum(document.chars for document in stats)
    return CorpusTotals(
        documents=len(stats),
        pages=sum(document.pages for document in stats),
        chars=chars,
        approx_tokens=chars // CHARS_PER_TOKEN,
        low_text_pages=sum(len(document.low_text_pages) for document in stats),
        repeated_lines=sum(document.cleaning.repeated_lines for document in stats),
        page_numbers=sum(document.cleaning.page_numbers for document in stats),
    )


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """Header and rows -> a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _code(text: str) -> str:
    """Text -> a Markdown code span, double-fenced if the text itself holds a backtick."""
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def render_report(stats: list[DocumentStats], sha256: str, repair_section: str = "") -> str:
    """Stats, the pages.jsonl hash and the repair section -> the report (no date: reruns match)."""
    stats = sorted(stats, key=lambda document: document.document_id)
    totals = corpus_totals(stats)
    totals_table = markdown_table(
        [
            "documents",
            "pages",
            "chars",
            "approx. tokens (chars / 4)",
            "low_text pages",
            "repeated lines removed",
            "page numbers removed",
        ],
        [
            [
                str(totals.documents),
                str(totals.pages),
                f"{totals.chars:,}",
                f"{totals.approx_tokens:,}",
                str(totals.low_text_pages),
                str(totals.repeated_lines),
                str(totals.page_numbers),
            ]
        ],
    )
    documents_table = markdown_table(
        [
            "document",
            "pages",
            "chars",
            "low_text pages",
            "repeated lines removed",
            "page numbers removed",
        ],
        [
            [
                document.document_id,
                str(document.pages),
                f"{document.chars:,}",
                str(len(document.low_text_pages)),
                str(document.cleaning.repeated_lines),
                str(document.cleaning.page_numbers),
            ]
            for document in stats
        ],
    )
    low_text = [
        f"- {document.document_id}: pages {', '.join(map(str, document.low_text_pages))}"
        for document in stats
        if document.low_text_pages
    ] or ["- none"]
    patterns = [
        f"- {document.document_id}: "
        + "; ".join(f"{_code(pattern)} ×{count}" for pattern, count in document.cleaning.patterns)
        + (
            f"; also cut from the start of {document.cleaning.glued_headers} body line(s)"
            if document.cleaning.glued_headers
            else ""
        )
        for document in stats
        if document.cleaning.patterns
    ] or ["- none"]
    newline = "\n"
    return f"""# M2 parse report

`scripts/parse_corpus.py` parsed every direction in `data/manifest.csv` into
`data/parsed/pages.jsonl`: one record per PDF page with its cleaned Markdown, title and citation
URL. Parser: pymupdf4llm {pymupdf4llm.__version__} on PyMuPDF {pymupdf.__version__}, layout engine,
OCR off. Each PDF is checked against its manifest SHA-256 before parsing.

pages.jsonl SHA-256: `{sha256}`

## Corpus totals

{totals_table}

## Per document

{documents_table}

## Cleaning rules

- A line is removed from a document when, after collapsing whitespace and replacing each run of
  digits with `#`, it appears on more than half of that document's pages (and on at least 2).
  Blank lines, Markdown table rows and bare numbers are never removed this way.
- If the parser glued such a line to the start of a body line, only that part is cut. This needs at
  least {GLUED_HEADER_MIN_CHARS} characters, all in bold or italics, so that a sentence that starts
  with the title is safe.
- A lone page number (1-4 digits, markup and a list dash aside) at the end of a page is removed. A
  bare number anywhere else stays: it may be body text.
- A page with fewer than {LOW_TEXT_CHARS} characters after cleaning is flagged `low_text` and kept.

{repair_section}
## Low-text pages

{newline.join(low_text)}

## Lines removed as repeated

Each distinct normalised line removed, with how many lines it removed in that document.

{newline.join(patterns)}
"""

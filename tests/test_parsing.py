"""Parsing: small PDFs built here with PyMuPDF and parsed offline with pymupdf4llm."""

import hashlib
import json
import string
from collections import Counter
from datetime import date
from pathlib import Path

import pymupdf
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_eval import parsing
from rag_eval.corpus import CorpusError, Document
from rag_eval.parsing import (
    PageRecord,
    ParsedDocument,
    clean_document,
    clean_plain,
    damage,
    normalise,
    parse_corpus,
    repair_page,
    write_pages,
)

HEADER = "Reserve Bank of India (Commercial Banks - Sample Rules) Directions, 2026"
# Distinct sentences: body lines that differed only in digits would normalise to one line.
BODIES = [
    "Every bank shall keep a register of the loans it sanctions, naming each borrower.",
    "A bank shall report large exposures to the supervisor within seven days of quarter end.",
    "x",  # the near-empty page
    "The board shall review the credit policy once a year and record its decision.",
    "Interest shall be charged only on the amount actually drawn by the borrower.",
]
TABLE_PAGE = 2
TABLE = [["Category", "Risk weight", "Limit"], ["Housing", "35%", "10"], ["Retail", "75%", "20"]]


def make_pdf(bodies: list[str], table_page: int | None = None) -> bytes:
    """One A4 page per body: running header, body text, optional ruled table, page number."""
    doc = pymupdf.open()
    for number, body in enumerate(bodies, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 40), HEADER, fontsize=9, fontname="helv")
        page.insert_textbox(pymupdf.Rect(72, 100, 523, 200), body, fontsize=11, fontname="tiro")
        if number == table_page:
            for r, row in enumerate(TABLE):
                for c, text in enumerate(row):
                    cell = pymupdf.Rect(72 + c * 150, 300 + r * 24, 222 + c * 150, 324 + r * 24)
                    page.draw_rect(cell, color=(0, 0, 0), width=0.8)
                    page.insert_text((cell.x0 + 4, cell.y1 - 7), text, fontsize=10, fontname="helv")
        page.insert_text((290, 810), str(number), fontsize=9, fontname="helv")
    return doc.tobytes()


def manifest_document(document_id: str, content: bytes) -> Document:
    """A manifest row whose checksum matches `content`."""
    return Document(
        document_id=document_id,
        title=f"Sample direction {document_id}",
        citation_url=f"https://example.org/{document_id}",
        pdf_url=f"https://example.org/{document_id}.pdf",
        sha256=hashlib.sha256(content).hexdigest(),
        bytes=len(content),
        retrieved_on=date(2026, 12, 11),
        updated_as_on=None,
        license="RBI public document; unmodified copy in data/raw; © Reserve Bank of India",
    )


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Document, ParsedDocument]:
    """A one-document corpus on disk, parsed once for the whole module (the model load is slow)."""
    raw_dir = tmp_path_factory.mktemp("raw")
    content = make_pdf(BODIES, table_page=TABLE_PAGE)
    (raw_dir / "rbi-90001.pdf").write_bytes(content)
    document = manifest_document("rbi-90001", content)
    [parsed] = parse_corpus([document], raw_dir)
    return raw_dir, document, parsed


# --- parsing real PDFs -----------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.slow
def test_running_header_and_page_numbers_are_removed_and_body_is_kept(sample):
    _, _, parsed = sample
    for record, body in zip(parsed.records, BODIES, strict=True):
        assert body in record.text
        assert "Reserve Bank of India" not in record.text
        assert not any(line.strip().isdigit() for line in record.text.splitlines())
    # Only the header and the page numbers went, once per page each.
    assert dict(parsed.stats.cleaning.patterns) == {normalise(HEADER): 5}
    assert parsed.stats.cleaning.page_numbers == 5


@pytest.mark.integration
@pytest.mark.slow
def test_pages_are_one_based_and_continuous_and_carry_the_citation(sample):
    _, document, parsed = sample
    assert [record.page for record in parsed.records] == [1, 2, 3, 4, 5]
    assert {(r.document_id, r.title, r.citation_url) for r in parsed.records} == {
        (document.document_id, document.title, document.citation_url)
    }
    assert all(record.chars == len(record.text) for record in parsed.records)


@pytest.mark.integration
@pytest.mark.slow
def test_near_empty_page_is_flagged_low_text_and_kept(sample):
    _, _, parsed = sample
    assert parsed.records[2].text == "x"
    assert [record.low_text for record in parsed.records] == [False, False, True, False, False]
    assert parsed.stats.low_text_pages == (3,)


@pytest.mark.integration
@pytest.mark.slow
def test_ruled_table_survives_as_markdown_table(sample):
    _, _, parsed = sample
    text = parsed.records[TABLE_PAGE - 1].text
    assert "|Category|Risk weight|Limit|" in text
    assert "|---|---|---|" in text
    assert "|Housing|35%|10|" in text
    assert "|Retail|75%|20|" in text


@pytest.mark.integration
@pytest.mark.slow
def test_two_runs_write_byte_identical_pages_jsonl(sample, tmp_path):
    raw_dir, document, first = sample
    [second] = parse_corpus([document], raw_dir)
    sha_a = write_pages(first.records, tmp_path / "a" / "pages.jsonl")
    sha_b = write_pages(second.records, tmp_path / "b" / "pages.jsonl")

    data = (tmp_path / "a" / "pages.jsonl").read_bytes()
    assert data == (tmp_path / "b" / "pages.jsonl").read_bytes()
    assert sha_a == sha_b == hashlib.sha256(data).hexdigest()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    assert list(rows[0]) == [
        "document_id",
        "page",
        "title",
        "citation_url",
        "text",
        "chars",
        "low_text",
        "repair",
        "damage",
    ]


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing", r"^rbi-90002: .*rbi-90002\.pdf is missing"),
        ("changed", r"^rbi-90002: checksum mismatch"),
    ],
)
def test_missing_or_unverified_pdf_names_the_document_before_any_parsing(
    sample, tmp_path, monkeypatch, problem, message
):
    source_dir, good, _ = sample
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "rbi-90001.pdf").write_bytes((source_dir / "rbi-90001.pdf").read_bytes())
    content = make_pdf(["A second direction with text of its own on its only page."])
    bad = manifest_document("rbi-90002", content)
    if problem == "changed":
        (raw_dir / "rbi-90002.pdf").write_bytes(content + b"\n% edited after locking")

    parsed_ids: list[str] = []
    monkeypatch.setattr(
        parsing, "markdown_pages", lambda _content, doc_id: parsed_ids.append(doc_id)
    )
    with pytest.raises(CorpusError, match=message):
        list(parse_corpus([good, bad], raw_dir))
    assert parsed_ids == []  # rbi-90001 sorts first, yet nothing was parsed


# --- cleaning rules --------------------------------------------------------------------------


def test_line_on_exactly_half_the_pages_is_kept_and_on_more_is_removed():
    pages = ["Annex\nalpha text", "Annex\nbeta text", "gamma text", "delta text"]
    assert clean_document(pages)[0] == pages

    pages[2] = "Annex\ngamma text"
    cleaned, cleaning = clean_document(pages)
    assert cleaned == ["alpha text", "beta text", "gamma text", "delta text"]
    assert cleaning.patterns == (("Annex", 3),)


def test_table_rows_and_blank_lines_are_never_removed():
    pages = [
        f"{word} intro\n\n| Item | Value |\n|---|---|\n| a | 1 |\n\n{word} outro"
        for word in ("first", "second", "third")
    ]
    cleaned, cleaning = clean_document(pages)
    assert cleaned == pages
    assert cleaning.repeated_lines == 0


def test_page_number_is_removed_only_when_it_ends_the_page():
    pages = [
        "First page text\n7",
        "Second page\n12\nmore text after a number",
        "Third page text\n<u>9</u> \n\n",
        "Fourth page text\nSection 4",
    ]
    cleaned, cleaning = clean_document(pages)
    assert cleaned == [
        "First page text",
        "Second page\n12\nmore text after a number",
        "Third page text",
        "Fourth page text\nSection 4",
    ]
    assert (cleaning.page_numbers, cleaning.repeated_lines) == (2, 0)


def test_page_number_written_as_a_list_item_is_removed():
    cleaned, cleaning = clean_document(["First page text\n   - 20", "Second page text\n- item 21"])
    assert cleaned == ["First page text", "Second page text\n- item 21"]
    assert cleaning.page_numbers == 1


def test_a_bare_number_in_the_body_is_kept_when_every_page_has_a_page_number():
    pages = ["alpha text\n\n1", "11\n\nNon-sensitive\n\n2", "gamma text\n\n3"]
    cleaned, cleaning = clean_document(pages)
    assert cleaned == ["alpha text", "11\n\nNon-sensitive", "gamma text"]
    assert (cleaning.page_numbers, cleaning.repeated_lines) == (3, 0)


def test_running_header_glued_to_a_body_line_is_cut_and_the_rest_of_the_line_stays():
    # As on rbi-13399 p72, where the parser ran the header into the first line of the page.
    pages = [
        f"_{HEADER}_\n\nalpha",
        f"_{HEADER}_\n\nbeta",
        f"> _{HEADER}_ where $a_i$ is the weight",
    ]
    cleaned, cleaning = clean_document(pages)
    assert cleaned == ["alpha", "beta", "> where $a_i$ is the weight"]
    assert (cleaning.repeated_lines, cleaning.glued_headers) == (2, 1)


@pytest.mark.parametrize(
    "line",
    [
        f"{HEADER} shall apply to every bank.",  # a sentence that begins with the title
        f"As set out in _{HEADER}_ a bank shall report.",  # a citation inside a sentence
    ],
)
def test_the_title_inside_body_text_is_not_cut(line):
    pages = [f"_{HEADER}_\n\nalpha", f"_{HEADER}_\n\nbeta", line]
    cleaned, cleaning = clean_document(pages)
    assert cleaned[2] == line
    assert cleaning.glued_headers == 0


def test_a_plain_header_or_a_short_one_is_never_cut_from_a_body_line():
    plain = [f"{HEADER}\n\nalpha", f"{HEADER}\n\nbeta", f"{HEADER} shall apply."]
    assert clean_document(plain)[0][2] == plain[2]
    short = ["_Note_\n\nalpha", "_Note_\n\nbeta", "_Note_ that banks report."]
    assert clean_document(short)[0][2] == short[2]


def test_plain_text_loses_the_markdown_header_but_keeps_its_own_repeated_lines():
    markdown = [f"_{HEADER}_\n\n(i) alpha", f"_{HEADER}_\n\n(i) beta"]
    _, cleaning = clean_document(markdown)
    plain = [f"{HEADER}\n(i)\nalpha\n1", f"{HEADER}\n(i)\nbeta\n2"]
    assert clean_plain(plain, cleaning) == ["(i)\nalpha", "(i)\nbeta"]


def test_a_line_must_appear_on_two_pages_to_count_as_repeated():
    cleaned, cleaning = clean_document(["The only page\nwith lines of its own"])
    assert cleaned == ["The only page\nwith lines of its own"]
    assert cleaning.repeated_lines == 0


def test_normalise_collapses_whitespace_and_each_digit_run():
    assert normalise("  Page\t9  of 120 ") == "Page # of #"


# --- damage and deterministic repair ---------------------------------------------------------

SENTENCE = "The exposure amount after risk mitigation shall be calculated by a bank each quarter."
K, H = "\U0001d43e", "\U0001d43b"  # mathematical italic K and H


@pytest.mark.parametrize(
    ("text", "spots"),
    [
        (SENTENCE, 0),
        ("4 5<br>�", 1),
        ("4 5 ൗ", 1),  # the raw layer's fraction slash, stored as a Malayalam letter
        (f"{K}{K}{H}{H} = 2", 1),
        (f"{K} **{K}** {K}{K}", 1),  # emphasis inside a doubled run
        (f"{K}{H}{H}", 0),  # a word with one double letter is spelled that way
        (f"{K}<br>{K}=1", 0),  # two neighbours, not one doubled letter
        ("भारतीय įरज़वर् बैंक", 1),  # the raw layer's letterhead
        ("भारतीय रिज़र्व बैंक", 0),
    ],
)
def test_damage_counts_each_kind_and_nothing_else(text, spots):
    assert damage(text) == spots


def test_sound_page_is_not_repaired():
    assert repair_page(SENTENCE, "some other plain text") == (SENTENCE, "none")


def test_line_repair_restores_the_raw_text_and_keeps_the_list_marker():
    text = f"# Heading\n\n- {SENTENCE.replace('mitigation', 'miti�ation')}\n\nLast line."
    plain = "Heading\n" + SENTENCE.replace("shall be ", "shall be\n")
    assert repair_page(text, plain) == (f"# Heading\n\n- {SENTENCE}\n\nLast line.", "lines")


def test_letterhead_is_corrected_although_the_raw_text_is_wrong_too():
    text = "# **भारतीय �रज़वर् बैंक** RESERVE BANK OF INDIA"
    repaired, repair = repair_page(text, "भारतीय įरज़वर् बैंक\nRESERVE BANK OF INDIA")
    assert (repaired, repair) == ("# **भारतीय रिज़र्व बैंक** RESERVE BANK OF INDIA", "lines")


@pytest.mark.parametrize("raw_symbol", ["ൗ", f"{K}{K}"])
def test_damaged_raw_text_never_replaces_a_damaged_line(raw_symbol):
    text = f"{SENTENCE} �"
    assert repair_page(text, f"{SENTENCE} {raw_symbol}") == (text, "none")


def test_line_repair_never_drops_a_math_letter():
    text = f"{SENTENCE} {K}{K}"
    page = f"{text}\n\n|a|b|\n|---|---|"  # the table rules out the whole-page rung
    assert repair_page(page, SENTENCE) == (page, "none")


def test_whole_page_becomes_plain_text_only_without_a_table():
    damaged = "= � x"  # too short to match a line
    plain = "= (x\nand the rest of the page"
    assert repair_page(damaged, plain) == (plain, "page")

    with_table = f"{damaged}\n\n|a|b|\n|---|---|\n|1|�|"
    assert repair_page(with_table, plain) == (with_table, "none")


@pytest.mark.integration
@pytest.mark.slow
def test_parsed_pages_record_repair_and_damage(sample):
    _, _, parsed = sample
    assert {(record.repair, record.damage) for record in parsed.records} == {("none", 0)}
    assert parsed.damaged_pages == ()


# --- output ----------------------------------------------------------------------------------


def test_pages_jsonl_is_sorted_by_document_then_page(tmp_path):
    def record(document_id: str, page: int) -> PageRecord:
        return PageRecord(document_id, page, "t", "u", "text", 4, True, "none", 0)

    path = tmp_path / "pages.jsonl"
    write_pages([record("rbi-2", 1), record("rbi-1", 2), record("rbi-1", 1)], path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(row["document_id"], row["page"]) for row in rows] == [
        ("rbi-1", 1),
        ("rbi-1", 2),
        ("rbi-2", 1),
    ]


@pytest.mark.integration
@pytest.mark.slow
def test_two_processes_give_exactly_what_one_gives(tmp_path):
    first = make_pdf(BODIES, table_page=TABLE_PAGE)
    second = make_pdf(list(reversed(BODIES)))
    documents = []
    for document_id, content in (("rbi-90011", first), ("rbi-90012", second)):
        (tmp_path / f"{document_id}.pdf").write_bytes(content)
        documents.append(manifest_document(document_id, content))

    alone = list(parse_corpus(documents, tmp_path, workers=1))
    together = list(parse_corpus(documents, tmp_path, workers=2))

    def by_id(parsed):
        return sorted(parsed, key=lambda document: document.document.document_id)

    assert [document.document.document_id for document in alone] == ["rbi-90011", "rbi-90012"]
    assert by_id(together) == by_id(alone)


def test_a_worker_runs_the_layout_model_on_one_thread(monkeypatch):
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "SessionOptions", onnxruntime.SessionOptions)  # undone after
    parsing._one_thread_per_model()
    options = onnxruntime.SessionOptions()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (1, 1)
    assert options.enable_cpu_mem_arena  # everything else keeps its default


def test_usable_cores_are_at_least_one():
    assert parsing.available_cores() >= 1


# --- properties (Hypothesis) ---------------------------------------------------------------------

# Few letters, so that generated lines often differ only in their digits, as running headers do.
BODY_WORD = st.text("abAB", min_size=1, max_size=4)


@st.composite
def documents(draw: st.DrawFn) -> tuple[list[str], list[list[str]]]:
    """-> a document's pages, and each page's body lines: each holds a letter and a number.

    Every page starts with the same header, sometimes in italics, and may end with its number.
    """
    header = draw(st.text(string.ascii_letters + string.digits + " ", min_size=5, max_size=40))
    header = f"_{header.strip()}_" if draw(st.booleans()) else header.strip() or "Header"
    pages, bodies = [], []
    for number in range(1, draw(st.integers(1, 8)) + 1):
        parts = st.tuples(BODY_WORD, st.integers(0, 999), BODY_WORD)
        body = [f"{a} {n} {b}" for a, n, b in draw(st.lists(parts, min_size=1, max_size=5))]
        ending = [str(number)] if draw(st.booleans()) else []
        pages.append("\n".join([header, *body, *ending]))
        bodies.append(body)
    return pages, bodies


@given(document=documents())
def test_cleaning_never_removes_a_body_line_that_holds_a_number(document):
    pages, bodies = document
    cleaned, _ = clean_document(pages)
    # The documented rule: a line is boilerplate only if its normalised form is on more than half
    # of the pages, and on at least two. Every other body line must come out as it went in.
    on_pages = Counter(
        key for text in pages for key in {normalise(line) for line in text.splitlines()}
    )
    for text, body in zip(cleaned, bodies, strict=True):
        for line in body:
            count = on_pages[normalise(line)]
            if count < 2 or count * 2 <= len(pages):
                assert line in text.splitlines()

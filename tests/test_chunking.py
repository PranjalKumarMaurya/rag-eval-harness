"""Chunking on made-up pages: the stream, the outline, the three strategies, the records and the
references. No RBI text, no network."""

import json

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rag_eval import chunking
from rag_eval.chunking import (
    FIXED_CHARS,
    MAX_CHARS,
    STRATEGIES,
    Piece,
    Unit,
    build_document,
    build_stream,
    check_lossless,
    chunk_corpus,
    jsonl_text,
    read_sections,
    read_units,
    streams,
    write_jsonl,
)
from rag_eval.chunking import records as records_module
from rag_eval.chunking.cutting import atoms, carries_on, fine_atoms, pack, sentences
from rag_eval.chunking.fixed import Fixed
from rag_eval.chunking.measure import (
    covers,
    cuts_a_sentence,
    edge_summary,
    ends_mid_sentence,
    evidence_paths,
    hop_bucket,
    integrity,
    locate,
    measure,
    percentile,
    quote_hits,
    sizes,
    unit_starts,
)
from rag_eval.chunking.outline import outline
from rag_eval.chunking.records import check_tiling, context, default_kind, paragraphs_in, sha256
from rag_eval.chunking.refs import Linker, section_label, title_key, title_keys
from rag_eval.chunking.report import chunking_report
from rag_eval.chunking.stream import (
    Span,
    ends_in_math,
    first_block_end,
    footnote_start,
    runs_on,
)
from rag_eval.chunking.structure import first_pass, split_items, split_table
from rag_eval.chunking.text import (
    bare,
    ends_sentence,
    heading,
    is_table_row,
    paragraph_number,
    plain,
    sentence_starts,
    split_lines,
    sub_marker,
)
from rag_eval.golden import Evidence, GoldenItem
from rag_eval.parsing import PageRecord

TITLE = "Reserve Bank of India (Commercial Banks – Made-up Rules) Directions, 2025"
OTHER_TITLE = "Reserve Bank of India (Commercial Banks - Invented Matters) Directions, 2026"
AMENDMENT = "Reserve Bank of India (Commercial Banks - Invented Matters) Amendment Directions, 2026"
CONTENTS = "Contents\n\nChapter I ........ 1\n\nChapter II ........ 2\n\nAnnex I ........ 9\n"
SENTENCE = "A bank shall keep a made-up record of every imaginary event for the test. "


def record(doc: str, page: int, text: str, title: str = TITLE) -> PageRecord:
    """A made-up page record."""
    return PageRecord(
        doc, page, title, f"https://example.org/{doc}", text, len(text), False, "none", 0
    )


def pages_of(doc: str, texts: list[str], title: str = TITLE) -> dict[tuple[str, int], PageRecord]:
    """Page texts -> page records of one made-up document, numbered from 1."""
    return {(doc, n): record(doc, n, text, title) for n, text in enumerate(texts, start=1)}


def stream_of(texts: list[str], doc: str = "rbi-90001"):
    return build_stream(list(pages_of(doc, texts).values()))


def long_text(chars: int, sentence: str = SENTENCE) -> str:
    """Whole made-up sentences, at least `chars` characters in all."""
    return (sentence * (chars // len(sentence) + 1)).strip()


# --- text.py ------------------------------------------------------------------------------------


def test_bare_and_plain_take_the_markup_away():
    assert bare("## **4. National treatment** ") == "4. National treatment"
    assert bare("- (1) <u>made up</u> _text_") == "(1) made up _text"
    assert plain("A <sup>13</sup>**bold**<br>line\n  with   spaces") == "A bold line with spaces"


@pytest.mark.parametrize(
    ("line", "number"),
    [
        ("20. A bank shall", "20"),
        ("- 63C. A bank shall", "63C"),
        ("## **4. National treatment**", "4"),
        ("86.<sup>13</sup> The account", "86"),
        ("1.2 **Regulator** means", "1.2"),
        ("4.1.3 Scope of the rule", "4.1.3"),
        ("   1. an item of a list", None),
        ("|20. a cell|", None),
        ("2025. A year", None),
        ("1.5 per cent of it", None),
    ],
)
def test_a_paragraph_number_starts_a_line_that_is_not_indented(line, number):
    assert paragraph_number(line) == number


def test_sub_markers_give_indentation_label_and_kind():
    assert sub_marker("- (1) first") == chunking.text.Marker(0, "1", "number")
    assert sub_marker("   - (iv) fourth") == chunking.text.Marker(3, "iv", "roman")
    assert sub_marker("(a) first letter") == chunking.text.Marker(0, "a", "letter")
    assert sub_marker("b) second letter") == chunking.text.Marker(0, "b", "letter")
    assert sub_marker("(1)without a space") is not None
    assert sub_marker("Text (1) inside") is None


@pytest.mark.parametrize(
    ("line", "level"),
    [
        ("**Annex I**", 1),
        ("## **Annexure – II: Forms**", 1),
        ("## **Part A3: Made-up return**", 2),
        ("## **Chapter II - Made-up Ratios**", 3),
        ("## **A. Short Title**", 4),
        ("## **IV. Roman section**", 4),
        ("## **A.1 Basic account**", 5),
        ("## **A.1.4 Deeper**", 6),
        ("## Made-up authorities", None),
    ],
)
def test_a_heading_level_comes_from_its_label(line, level):
    found = heading(line)
    assert found is not None and found.level == level


@pytest.mark.parametrize(
    "line",
    [
        "## **4. National treatment**",  # a paragraph's first line
        "## **(1) Financial criteria**",  # a sub-paragraph's
        "## customer resides.",  # text cut by the parser
        "## " + "A long sentence that the parser made a heading. " * 4,
        "**Explanation**",  # bold, but no chapter or annex label
        "   ## indented",
        "plain text",
    ],
)
def test_these_lines_are_not_headings(line):
    assert heading(line) is None


def test_a_long_heading_name_is_cut_with_an_ellipsis():
    found = heading("## " + "Name " * 28)
    assert found is not None and len(found.name) == 100 and found.name.endswith("…")


def test_sentences_end_at_a_stop_before_a_capital_but_not_after_an_abbreviation():
    text = "Rs. 5 lakh is the limit. No. 3 applies, i.e. Not that. Mr. A. Rao signs. The end."
    assert [text[start : start + 3] for start in sentence_starts(text)] == ["No.", "Mr.", "The"]


@pytest.mark.parametrize(
    ("line", "ends"),
    [
        ("the users; ", True),
        ("as under:", True),
        ("the end.**", True),
        ("“a quote.”", True),
        ("in accordance with", False),
        ("(a)", False),
        ("**Annex I**", False),
    ],
)
def test_ends_sentence(line, ends):
    assert ends_sentence(line) is ends


def test_split_lines_keeps_every_character():
    text = "one\n\ntwo\nthree"
    lines = split_lines(text, 10)
    assert [line.text for line in lines] == ["one", "", "two", "three"]
    assert lines[0].start == 10 and lines[-1].end == 10 + len(text)
    assert "".join(text[line.start - 10 : line.end - 10] for line in lines) == text


# --- stream.py ----------------------------------------------------------------------------------


def test_the_trailing_footnotes_of_a_page_are_found():
    text = "5. A bank shall do it.\n\n> 13 Replaced with effect from a made-up date\n> – and more\n"
    assert text[footnote_start(text) :].startswith("> 13 Replaced")
    assert footnote_start("5. A bank shall do it.\n\n121A. A bank may.\n") == len(
        "5. A bank shall do it.\n\n121A. A bank may.\n"
    )
    assert footnote_start("7 A made-up note\n") == len("7 A made-up note\n")  # nothing else


def test_runs_on_needs_an_open_sentence_or_a_table_that_goes_on():
    assert runs_on("5. A bank shall keep", "the record.")
    assert not runs_on("5. A bank shall keep it.", "6. Next.")
    assert not runs_on("5. A bank shall keep", "## **Chapter II**")
    assert not runs_on("5. A bank shall keep", "6. Next.")
    assert runs_on("|a|b|\n|1|2|", "|3|4|")
    assert not runs_on("|a|b|", "Text after.")
    assert not runs_on("## **Annex I**", "text")
    assert not runs_on("", "text")


def test_first_block_end_is_the_line_after_the_first_block():
    assert first_block_end("rest of a sentence.\n\nNext block.\n") == len("rest of a sentence.\n\n")
    assert first_block_end("|1|2|\n|3|4|\nText\n") == len("|1|2|\n|3|4|\n")
    assert first_block_end("one block only") is None
    assert first_block_end("\n\n") is None


def test_footnotes_move_past_a_sentence_cut_by_the_page_break():
    stream = stream_of(
        [
            "5. A bank shall keep the record of\n\n> 1 Inserted on a made-up date\n",
            "every event.\n\n6. A bank shall report.\n",
        ]
    )
    assert stream.text == (
        "5. A bank shall keep the record of\n\n\nevery event.\n\n\n"
        "> 1 Inserted on a made-up date\n\n6. A bank shall report.\n"
    )
    assert [segment.kind for segment in stream.segments] == ["body", "body", "footnote", "body"]
    assert stream.kind_at(stream.text.index("> 1")) == "footnote"
    assert stream.kind_at(stream.text.index("> 1") - 1) is None  # a separator


def test_footnotes_stay_at_the_page_end_when_the_text_does_not_run_on():
    stream = stream_of(["5. A bank shall keep it.\n\n> 1 A note\n", "6. Next.\n"])
    assert stream.text == "5. A bank shall keep it.\n\n\n> 1 A note\n\n6. Next.\n"


def test_footnotes_wait_while_a_paragraph_runs_over_a_whole_page():
    stream = stream_of(
        ["5. It runs\n\n> 1 First note\n", "on and on\n\n> 2 Second note\n", "to here.\n\nEnd.\n"]
    )
    assert stream.text.index("to here.") < stream.text.index("> 1") < stream.text.index("> 2")
    assert stream.text.endswith("End.\n")


def test_footnotes_wait_until_a_formula_that_runs_on_closes():
    stream = stream_of(["1. As follows:\n\n$$\nx =\n\n> 1 A note\n", "y + z\n$$\n\nEnd.\n"])
    assert stream.text.index("> 1") > stream.text.index("y + z\n$$")
    assert first_block_end("y\n\n$$\nEnd.\n", in_math=True) is None  # one block to the end
    assert first_block_end("x\n$$\n\nNext.\n", in_math=True) == len("x\n$$\n\n")
    assert first_block_end("$$\nx\n\ny\n$$\n\nNext.\n") == len("$$\nx\n\ny\n$$\n\n")
    assert ends_in_math("text\n$$\nx\n") and not ends_in_math("x\n$$\n", in_math=True)


def test_a_contents_page_is_a_segment_of_its_own():
    stream = stream_of(["Title page\n", CONTENTS, "1. Text.\n"])
    assert [segment.kind for segment in stream.segments] == ["body", "contents", "body"]


def test_spans_map_the_stream_back_to_every_page_character_once():
    texts = ["5. It runs\n\n> 1 Note\n", "on.\n\nMore.\n"]
    stream = stream_of(texts)
    spans = stream.spans(0, len(stream.text))
    covered = {(span.page, i) for span in spans for i in range(span.start, span.end)}
    assert covered == {(page, i) for page, t in enumerate(texts, start=1) for i in range(len(t))}
    assert len(covered) == sum(span.end - span.start for span in spans)


def test_a_document_needs_a_page():
    with pytest.raises(ValueError):
        build_stream([])


# --- outline.py ---------------------------------------------------------------------------------


def test_the_outline_nests_by_label_rank():
    stream = stream_of(
        [
            "## **Part A: Made-up**\n\n## **Chapter I - One**\n\n## **A. Letter**\n\n"
            "## Unlabelled title\n\n1. Text.\n\n## **Chapter II - Two**\n\n2. Text.\n\n"
            "## **Annex I**\n\n## **Part 1 (made up)**\n\nForm text.\n"
        ]
    )
    found = outline(stream)
    names = lambda offset: [item.name for item in found.path_at(offset)]  # noqa: E731
    assert names(stream.text.index("1. Text")) == [
        "Part A: Made-up",
        "Chapter I - One",
        "A. Letter",
        "Unlabelled title",
    ]
    assert names(stream.text.index("2. Text")) == ["Part A: Made-up", "Chapter II - Two"]
    assert names(stream.text.index("Form text")) == ["Annex I", "Part 1 (made up)"]
    assert names(0) == ["Part A: Made-up"]  # a heading that starts at the offset counts


def test_the_outline_skips_footnotes_contents_and_formulas():
    stream = stream_of(
        [
            "## **Chapter I - One**\n\nIt runs\n\n> ## **Chapter IX** in a note\n",
            "on.\n\n$$\n## Not a heading\n$$\n\nEnd.\n",
            CONTENTS,
        ]
    )
    assert [item.name for item in outline(stream).headings] == ["Chapter I - One"]


# --- cutting.py ---------------------------------------------------------------------------------


def test_atoms_by_line_and_by_block_keep_blank_lines_and_formulas_together():
    text = "\nOne.\nTwo.\n\n$$\nx\n\ny\n$$\nThree.\n"
    by_line = atoms(text, 0, len(text))
    assert [text[a:b] for a, b in by_line] == [
        "\nOne.\n",
        "Two.\n\n",
        "$$\nx\n\ny\n$$\n",
        "Three.\n",
    ]
    by_block = atoms(text, 0, len(text), by="block")
    assert [text[a:b] for a, b in by_block] == ["\nOne.\nTwo.\n\n", "$$\nx\n\ny\n$$\nThree.\n"]


def test_a_sentence_wrapped_over_lines_or_pages_stays_in_one_atom():
    text = "A sentence that goes\non here. Next.\nThis one runs\n\n\nacross a page.\n(a) an item\n"
    assert [text[a:b] for a, b in atoms(text, 0, len(text))] == [
        "A sentence that goes\non here. Next.\n",
        "This one runs\n\n\nacross a page.\n",
        "(a) an item\n",
    ]
    assert carries_on("in accordance with", "- **its** Board policy")
    assert not carries_on("the users;", "next")
    assert not carries_on("|a|b|", "next")
    assert not carries_on("as follows", "(b) the item")
    assert not carries_on("as follows", "|row|")
    assert not carries_on("in accordance with", "The Board")


def test_sentences_cut_a_line_but_not_a_table_row_or_a_formula():
    text = "First one. Second one. Third.\n|A. B|C. D|\n"
    line = (0, text.index("|"))
    assert [text[a:b] for a, b in sentences(text, line)] == [
        "First one. ",
        "Second one. ",
        "Third.\n",
    ]
    row = (text.index("|"), len(text))
    assert sentences(text, row) == [row]
    assert len(fine_atoms(text, 0, len(text), maximum=10)) == 4


def test_pack_fills_to_the_target_reaches_the_minimum_and_merges_a_short_end():
    assert pack([(0, 50), (50, 100), (100, 160)], target=100, minimum=10, maximum=200) == [
        (0, 100),
        (100, 160),
    ]
    # under the minimum, a group may grow past the target up to the maximum
    assert pack([(0, 5), (5, 105)], target=100, minimum=10, maximum=200) == [(0, 105)]
    # a short last group joins the one before
    assert pack([(0, 95), (95, 100)], target=96, minimum=10, maximum=200) == [(0, 100)]
    # an atom over the maximum stays alone
    assert pack([(0, 10), (10, 500)], target=100, minimum=5, maximum=200) == [(0, 10), (10, 500)]


# --- records.py ---------------------------------------------------------------------------------


def test_context_names_one_paragraph_or_a_range():
    assert context("T", ["Chapter I"], ["20"]) == "T > Chapter I > para 20"
    assert context("T", [], ["1", "2", "3"]) == "T > paras 1 to 3"
    assert context("T", ["A"]) == "T > A"


def test_default_kind_and_paragraphs_in():
    stream = stream_of(["Title\n", CONTENTS, "|a|b|\n|1|2|\n\n1. Text.\n\n2. More.\n"])
    contents = next(segment for segment in stream.segments if segment.kind == "contents")
    assert default_kind(stream, contents.at, contents.stop) == "contents"
    table = stream.text.index("|a|")
    assert default_kind(stream, table, stream.text.index("1. Text")) == "table"
    assert default_kind(stream, 0, len(stream.text)) == "text"
    assert paragraphs_in(stream.text) == ("1", "2")


def test_pieces_must_tile_the_stream():
    stream = stream_of(["one two three\n"])
    with pytest.raises(ValueError, match="expected to start at 0"):
        check_tiling(stream, [Piece(1, len(stream.text), "text")])
    with pytest.raises(ValueError, match="end at 4"):
        check_tiling(stream, [Piece(0, 4, "text")])


def test_build_document_links_units_and_sections():
    stream = stream_of(["## **Chapter I - One**\n\n1. Text one.\n\n2. Text two.\n"])
    split = stream.text.index("2. Text")
    pieces = [
        Piece(0, split, "paragraph", ("1",), stream.text.index("1. Text")),
        Piece(split, len(stream.text), "paragraph", ("2",), owner=0, copied="copied\n"),
    ]
    units, sections = build_document(stream, pieces, "structure")
    first, second = units
    assert (first.unit_id, second.unit_id) == ("rbi-90001:0001", "rbi-90001:0002")
    assert (first.prev, first.next, second.prev, second.next) == (
        None,
        second.unit_id,
        first.unit_id,
        None,
    )
    assert first.children == (second.unit_id,)
    assert first.context == f"{TITLE} > Chapter I - One > para 1"
    assert second.text.startswith("copied\n") and second.copied_chars == 7
    assert second.chars == len(second.text) and second.est_tokens == -(-second.chars // 4)
    assert len(sections) == 1 and sections[0].unit_ids == (first.unit_id, second.unit_id)
    assert sections[0].text == first.text + second.text
    assert {unit.parent for unit in units} == {sections[0].section_id}
    assert check_lossless(stream, units).ok


def test_a_section_over_its_cap_is_split_into_parts(monkeypatch):
    monkeypatch.setattr(records_module, "SECTION_CHARS", 30)
    stream = stream_of(["## **A. One**\n\n1. Twenty-one chars.\n\n2. Twenty-one chars.\n"])
    split = stream.text.index("2. ")
    units, sections = build_document(
        stream,
        [Piece(0, split, "paragraph", ("1",)), Piece(split, len(stream.text), "paragraph", ("2",))],
        "structure",
    )
    assert [(section.part, section.parts) for section in sections] == [(1, 2), (2, 2)]
    assert sections[0].next == sections[1].section_id and sections[1].prev == sections[0].section_id
    assert units[1].parent == sections[1].section_id


def test_the_lossless_check_finds_lost_moved_and_doubled_text():
    stream = stream_of(["1. One.\n\n2. Two.\n"])
    units, _ = build_document(stream, [Piece(0, len(stream.text), "text")], "structure")
    assert check_lossless(stream, units).ok
    lost = [units[0].model_copy(update={"text": units[0].text[:-2]})]
    assert "the units, joined, are not the stream" in check_lossless(stream, lost).problems
    moved = [
        units[0].model_copy(update={"spans": (units[0].spans[0].model_copy(update={"start": 1}),)})
    ]
    problems = check_lossless(stream, moved).problems
    assert any("spans are not where" in problem for problem in problems)
    assert any("in no unit" in problem for problem in problems)


# --- the strategies -----------------------------------------------------------------------------


def structure_units(texts: list[str]):
    built = streams(pages_of("rbi-90001", texts))
    return chunk_corpus(built, "structure").units


def test_structure_gives_one_unit_per_paragraph_with_its_heading_and_sub_paragraphs():
    units = structure_units(
        [
            "Front matter of a made-up direction.\n\n"
            "## **Chapter I - One**\n\n## **A. Scope**\n\n1. These are made-up rules.\n\n"
            "- (1) first;\n\n- (2) second.\n\n_Explanation_: an aside.\n\n2. Second paragraph.\n"
        ]
    )
    assert [(unit.kind, unit.para_numbers) for unit in units] == [
        ("text", ()),
        ("paragraph", ("1",)),
        ("paragraph", ("2",)),
    ]
    assert units[1].text.startswith("## **Chapter I - One**") and "_Explanation_" in units[1].text
    assert units[1].section_path == ("Chapter I - One", "A. Scope")
    assert units[1].context.endswith("Chapter I - One > A. Scope > para 1")


def test_a_table_and_a_footnote_inside_a_paragraph_are_its_children():
    units = structure_units(
        [
            "1. The limits are\n\n|Kind|Limit|\n|---|---|\n|A|1|\n\n"
            "after the table, and it runs\n\n> 1 A made-up note\n",
            "on here.\n\n2. Next.\n",
        ]
    )
    kinds = [(unit.kind, unit.para_numbers) for unit in units]
    assert kinds == [
        ("paragraph", ("1",)),
        ("table", ("1",)),
        ("paragraph", ("1",)),
        ("footnote", ()),
        ("paragraph", ("2",)),
    ]
    assert units[0].children == (units[1].unit_id, units[2].unit_id, units[3].unit_id)
    assert "on here." in units[2].text  # the sentence finishes before the footnote


def test_a_long_paragraph_splits_by_its_sub_paragraphs_down_to_sentences():
    body = long_text(MAX_CHARS // 2)
    longest = long_text(MAX_CHARS)
    text = (
        f"7. The lead: a bank shall\n\n- (1) {body}\n\n- (2) short\n\n   - (i) {longest}\n\n"
        f"   - (ii) {body}\n\n- (3) last\n"
    )
    units = structure_units([text])
    labels = [unit.para_numbers[0] for unit in units]
    assert labels[:5] == ["7", "7(1)", "7(2)", "7(2)(i)", "7(2)(i)"] and labels[-2:] == [
        "7(2)(ii)",
        "7(3)",
    ]
    lead, one, two = units[0], units[1], units[2]
    assert lead.kind == "paragraph" and one.kind == "subparagraph"
    assert lead.children == tuple(
        unit.unit_id for unit in units if unit.para_numbers[0] in ("7(1)", "7(2)", "7(3)")
    )
    roman = [unit for unit in units if unit.para_numbers[0] == "7(2)(i)"]
    assert two.children[0] == roman[0].unit_id and roman[1].unit_id in roman[0].children
    assert all(unit.chars <= MAX_CHARS for unit in units)


def test_roman_and_letter_markers_are_told_apart_by_their_neighbours():
    items = "".join(f"({letter}) {long_text(700)}\n\n" for letter in "ghij")
    stream = stream_of([f"8. Lead\n\n{items}"])
    piece = first_pass(stream)[0]
    labels = [p.paras[0] for p in split_items(stream.text, piece, "8", None)]
    assert labels == ["8", "8(g)", "8(h)", "8(i)", "8(j)"]


def test_a_long_table_splits_between_rows_with_its_header_repeated():
    rows = "".join(f"|row {n}|{'made-up value ' * 6}|\n" for n in range(60))
    text = f"## **Annex I**\n\n|Name|Value|\n|---|---|\n{rows}"
    stream = stream_of([text])
    table = first_pass(stream)[0]
    parts = split_table(stream.text, table)
    assert len(parts) > 1 and parts[0].copied == "" and parts[0].start == 0
    assert all(part.copied == "|Name|Value|\n|---|---|\n" for part in parts[1:])
    assert all(part.owner == 0 for part in parts[1:])
    units = structure_units([text])
    assert all(unit.kind == "table" for unit in units) and check_lossless(stream, units).ok
    assert all(unit.chars <= MAX_CHARS for unit in units)


def test_contents_pages_and_headings_alone_are_units_too():
    units = structure_units(["Front\n", CONTENTS, "## **Chapter I - One**\n"])
    assert [unit.kind for unit in units] == ["text", "contents", "text"]
    assert units[1].section_path == ("Contents",)


def test_recursive_packs_blocks_near_the_target_and_cuts_long_lines_at_sentences():
    texts = [f"Block {n}. {long_text(500)}\n\n" for n in range(8)] + [
        long_text(MAX_CHARS * 2) + "\n"
    ]
    built = streams(pages_of("rbi-90001", ["".join(texts)]))
    result = chunk_corpus(built, "recursive")
    sizes = [unit.chars for unit in result.units]
    assert max(sizes) <= MAX_CHARS and min(sizes) >= 300
    assert all(unit.refs == () and unit.children == () for unit in result.units)
    assert check_lossless(built["rbi-90001"], result.units).ok


def test_fixed_cuts_every_n_characters_at_a_space():
    text = "word " * 1_000
    built = streams(pages_of("rbi-90001", [text]))
    result = chunk_corpus(built, "fixed")
    assert all(unit.chars <= 1_800 for unit in result.units)
    assert all(unit.text.endswith(" ") for unit in result.units)
    assert check_lossless(built["rbi-90001"], result.units).ok
    nospace = streams(pages_of("rbi-90001", ["x" * 4_000]))
    assert [unit.chars for unit in chunk_corpus(nospace, "fixed").units] == [1_800, 1_800, 400]


def test_every_strategy_is_registered_with_its_name():
    assert sorted(STRATEGIES) == ["fixed", "recursive", "structure"]
    assert all(strategy.name == name for name, strategy in STRATEGIES.items())
    assert [name for name, strategy in STRATEGIES.items() if strategy.links_references] == [
        "structure"
    ]


# --- refs.py ------------------------------------------------------------------------------------


def test_title_keys_ignore_case_commas_dashes_and_spaces():
    assert title_key("Commercial Banks – Made-up,  Rules") == title_key(
        "commercial banks - made-up rules"
    )
    assert title_keys({"rbi-90001": TITLE, "x": "No brackets"}) == {
        title_key("Commercial Banks – Made-up Rules"): "rbi-90001"
    }


def test_section_labels_read_roman_numerals_as_numbers():
    assert section_label("Annex – II: Forms") == "annex 2"
    assert section_label("Annexure 2") == "annex 2"
    assert section_label("Chapter XIV - Fourteen") == "chapter 14"
    assert section_label("Part C: Letters") == "part C"
    assert section_label("Part IX") == "part 9"
    assert section_label("A. Scope") is None


def test_references_link_paragraphs_ranges_sections_footnotes_and_other_directions():
    first = pages_of(
        "rbi-90001",
        [
            "## **Chapter I - One**\n\n1. See paragraph 3(2) above and paragraphs 2 to 3.\n\n"
            "2. As in paragraph 2 of Annex II, not paragraph 9 of the Basel framework.\n\n"
            f"3. Lead\n\n- (1) one\n\n- (2) {long_text(MAX_CHARS)} See sub-paragraph (1).\n\n"
            "4. Under Section 35A of the Made-up Act, 1949 and circular DOR.ABC.12/2025 dated "
            "January 1, 2025.<sup>1</sup> And a bold one.<sup>**2**</sup>\n\n"
            "> 1 A made-up note\n\n> 2 Another made-up note\n",
            "5. See paragraph 1 of the Reserve Bank of India (Commercial Banks - Invented Matters) "
            f"Directions, 2026, and {TITLE}, and the {AMENDMENT}.\n\n"
            "## **Annex II**\n\nForm text.\n",
        ],
    )
    second = pages_of("rbi-90002", ["1. A rule of the other direction.\n"], OTHER_TITLE)
    result = chunk_corpus(streams({**first, **second}), "structure")
    ours = [unit for unit in result.units if unit.doc_id == "rbi-90001" and unit.para_numbers]
    units = {unit.para_numbers[0]: unit for unit in ours}
    by_id = {unit.unit_id: unit for unit in result.units}
    one = units["1"]
    assert [by_id[ref].para_numbers[0] for ref in one.refs] == ["3(2)", "2", "3"]
    two = units["2"]
    annex = next(section for section in result.sections if section.section_path == ("Annex II",))
    assert two.refs == (annex.section_id,)
    assert two.refs_unresolved == ("paragraph 9 of the Basel framework",)
    sub = units["3(2)"]
    assert [by_id[ref].para_numbers[0] for ref in sub.refs] == ["3(1)"]
    four = units["4"]
    footnote = next(unit for unit in result.units if unit.kind == "footnote")
    assert four.refs == (footnote.unit_id,)
    assert four.refs_unresolved == (
        "Section 35A of the Made-up Act, 1949",
        "circular DOR.ABC.12/2025 dated January 1, 2025",
    )
    five = next(unit for unit in result.units if unit.para_numbers == ("5",))
    other_rule = next(unit for unit in result.units if unit.doc_id == "rbi-90002")
    assert five.refs == (other_rule.unit_id,)
    assert five.refs_documents == ("rbi-90002",)  # named by title; itself is dropped
    assert five.refs_unresolved == (
        "Reserve Bank of India (Commercial Banks - Invented Matters) Amendment Directions",
    )


def test_a_bold_footnote_marker_links_too():
    units = structure_units(["1. A made-up rule.<sup>**3**</sup>\n\n> 3 A made-up note\n"])
    assert [unit.kind for unit in units] == ["paragraph", "footnote"]
    assert units[0].refs == (units[1].unit_id,)


def test_unresolved_and_self_references():
    built = streams(
        pages_of(
            "rbi-90001",
            [
                "1. See paragraph 99, Annex IV, clause (b) and paragraph 1 of these Directions.\n\n"
                "## Made-up heading\n\nText outside a paragraph: see sub-paragraph (2).\n"
            ],
        )
    )
    units = chunk_corpus(built, "structure").units
    assert units[0].refs == ()
    assert units[0].refs_unresolved == ("paragraph 99", "Annex IV")
    assert units[0].refs_documents == ()
    linker = Linker(units, [], {"rbi-90001": TITLE})
    statuses = [(ref.kind, ref.status) for ref in linker.find(units[0])]
    assert ("sub-paragraph", "self") in statuses and ("paragraph", "self") in statuses
    assert ("sub-paragraph", "unresolved") in [
        (ref.kind, ref.status) for ref in linker.find(units[-1])
    ]


# --- the corpus and its files -------------------------------------------------------------------


def test_chunk_corpus_and_the_jsonl_files_round_trip(tmp_path):
    built = streams(
        {
            **pages_of("rbi-90002", ["1. Second document.\n"]),
            **pages_of("rbi-90001", ["1. First document.\n"]),
        }
    )
    result = chunk_corpus(built, "structure")
    assert [unit.doc_id for unit in result.units] == ["rbi-90001", "rbi-90002"]
    digest = write_jsonl(result.units, tmp_path / "units.jsonl")
    write_jsonl(result.sections, tmp_path / "sections.jsonl")
    assert read_units(tmp_path / "units.jsonl") == result.units
    assert read_sections(tmp_path / "sections.jsonl") == result.sections
    assert len(digest) == 64
    line = json.loads((tmp_path / "units.jsonl").read_text(encoding="utf-8").split("\n")[0])
    assert list(line)[:3] == ["unit_id", "strategy", "doc_id"]
    with pytest.raises(ValueError):
        chunking.Unit.model_validate({**line, "extra": 1})


# --- measure.py and report.py -------------------------------------------------------------------


def golden(item_id: str, kind: str, *evidence: tuple[str, int, str]) -> GoldenItem:
    """A made-up golden item with the given evidence."""
    return GoldenItem(
        id=item_id,
        question="A made-up question?",
        answer="A made-up answer",
        answerable=True,
        type=kind,
        evidence=tuple(Evidence(doc_id=d, page=p, quote=q) for d, p, q in evidence),
        drafted_by="owner",
    )


MEASURED = [
    "## **Chapter I - One**\n\n1. The first made-up rule applies to every bank.\n\n"
    "2. The second made-up rule\nruns over two lines.\n\n|Kind|Limit|\n|---|---|\n|A|1|\n|B|2|\n",
]


def test_locate_finds_a_quote_whatever_its_whitespace():
    pages = pages_of("rbi-90001", MEASURED)
    text = pages[("rbi-90001", 1)].text
    where = locate(Evidence(doc_id="rbi-90001", page=1, quote="made-up rule runs over"), pages)
    assert where is not None and text[where[0] : where[1]] == "made-up rule\nruns over"
    assert locate(Evidence(doc_id="rbi-90001", page=1, quote="not there"), pages) is None
    assert locate(Evidence(doc_id="rbi-90001", page=9, quote="rule"), pages) is None


def test_covers_joins_touching_spans_but_not_a_gap():
    spans = [
        Span(page=1, start=0, end=10),
        Span(page=1, start=10, end=20),
        Span(page=2, start=0, end=5),
    ]
    assert covers(spans, 1, 5, 20)
    assert not covers(spans, 1, 5, 21)
    assert not covers([Span(page=1, start=0, end=10), Span(page=1, start=11, end=20)], 1, 5, 15)
    assert not covers(spans, 2, 4, 6)


def test_quote_hits_and_dilution_per_strategy():
    pages = pages_of("rbi-90001", MEASURED)
    stream = build_stream(list(pages.values()))
    items = [golden("d001", "lookup", ("rbi-90001", 1, "second made-up rule runs over"))]
    structure = chunk_corpus({"rbi-90001": stream}, "structure")
    (hit,) = quote_hits(items, pages, structure.units, structure.sections)
    holder = next(unit for unit in structure.units if unit.unit_id == hit.unit_id)
    assert holder.para_numbers == ("2",) and hit.section_id == holder.parent
    assert hit.dilution == pytest.approx(hit.quote_chars / holder.chars)
    units, sections = build_document(stream, Fixed(size=20).cut(stream), "fixed")  # < quote
    (cut,) = quote_hits(items, pages, units, sections)
    assert cut.unit_id is None and cut.dilution is None
    assert cut.section_id == sections[0].section_id  # the section still holds it whole


def test_percentile_and_sizes():
    assert percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert percentile([5, 1, 3, 2, 4], 0) == 1 and percentile([5, 1, 3, 2, 4], 1) == 5
    assert percentile([], 0.5) == 0
    units = structure_units(MEASURED)
    found = sizes(units)
    assert found.minimum == min(unit.chars for unit in units) and found.over_max == 0
    assert found.tiny == sum(unit.chars < 100 for unit in units)


@pytest.mark.parametrize(
    ("text", "mid"),
    [
        ("A rule.\n\n", False),
        ("A rule;\n- (a) an item; and\n", False),
        ("|a|b|\n", False),
        ("**Table 18**\n", False),
        ("55. *****\n", False),
        ("ends at a stop.<sup>4</sup>\n", False),
        ("## **A. Heading**\n", False),
        ("a sentence that stops\n", True),
        ("> 1 Amended by a made-up direction dated July 1, 2026\n", True),
    ],
)
def test_ends_mid_sentence(text, mid):
    assert ends_mid_sentence(text) is mid


def test_a_sentence_is_cut_only_if_the_next_unit_carries_it_on():
    assert cuts_a_sentence("the rule stops", "here.")
    assert cuts_a_sentence("the rule sto", "ps here.")  # inside a line
    assert not cuts_a_sentence("the rule stops\n", "The next one.")
    assert not cuts_a_sentence("The rule.\n", "the next one")


def test_integrity_finds_rows_cut_and_headers_repeated():
    rows = "".join(f"|row {n}|{'made-up value ' * 6}|\n" for n in range(60))
    stream = stream_of([f"|Name|Value|\n|---|---|\n{rows}"])
    streams_by_id = {"rbi-90001": stream}
    structure = chunk_corpus(streams_by_id, "structure")
    found = integrity(streams_by_id, structure.units, structure.sections)
    assert found.rows_cut == found.lines_cut == found.math_cut == 0
    assert found.tables_split == found.headers_repeated == len(structure.units) - 1 > 0
    assert not found.field_problems
    fixed = chunk_corpus(streams_by_id, "fixed")
    assert integrity(streams_by_id, fixed.units, fixed.sections).rows_cut > 0
    broken = [structure.units[0].model_copy(update={"sha256": "0" * 64, "parent": "nowhere"})]
    problems = integrity(streams_by_id, broken + structure.units[1:], structure.sections)
    assert problems.field_problems == {"chars, est_tokens, sha256": 1, "edges": 1}


def test_integrity_finds_a_cut_inside_a_formula():
    stream = stream_of(["Before it.\n$$\nx = y + z\n$$\nAfter it.\n"])
    units, sections = build_document(stream, Fixed(size=16).cut(stream), "fixed")
    assert integrity({"rbi-90001": stream}, units, sections).math_cut > 0


def test_paths_between_evidence_units():
    first = pages_of(
        "rbi-90001",
        ["1. Alpha rule applies.\n\n2. Beta rule applies.\n\n3. Gamma rule, see paragraph 1.\n"],
    )
    second = pages_of("rbi-90002", ["1. Delta rule applies.\n"], OTHER_TITLE)
    pages = {**first, **second}
    chunks = chunk_corpus(streams(pages), "structure")
    items = [
        golden("d501", "multi", ("rbi-90001", 1, "Alpha rule"), ("rbi-90001", 1, "Beta rule")),
        golden("d502", "multi", ("rbi-90001", 1, "Alpha rule"), ("rbi-90001", 1, "Gamma rule")),
        golden("d503", "multi", ("rbi-90001", 1, "Alpha rule"), ("rbi-90001", 1, "rule applies")),
        golden("d601", "multi", ("rbi-90001", 1, "Alpha rule"), ("rbi-90002", 1, "Delta rule")),
        golden("d001", "lookup", ("rbi-90001", 1, "Alpha rule")),
    ]
    hits = quote_hits(items, pages, chunks.units, chunks.sections)
    paths = {
        path.item_id: path for path in evidence_paths(items, hits, chunks.units, chunks.sections)
    }
    assert sorted(paths) == ["d501", "d502", "d503", "d601"]  # multi questions only
    assert (paths["d501"].hops, paths["d501"].edges) == (1, ("next",))
    assert (paths["d502"].hops, paths["d502"].edges) == (1, ("ref",))
    assert paths["d503"].hops == 0 and hop_bucket(paths["d503"]) == "same unit"
    assert paths["d601"].hops is None and hop_bucket(paths["d601"]) == "no path"
    assert edge_summary(("next", "next", "section", "next")) == "next ×3, section"


def test_the_results_page_is_the_same_for_the_same_input_and_holds_no_text():
    pages = pages_of("rbi-90001", MEASURED)
    built = streams(pages)
    items = [golden("d001", "lookup", ("rbi-90001", 1, "second made-up rule runs over"))]
    measured = []
    for name, strategy in STRATEGIES.items():
        chunks = chunk_corpus(built, name)
        digest = sha256(jsonl_text(chunks.units))
        measured.append(
            measure(
                name,
                built,
                chunks.units,
                chunks.sections,
                digest,
                items,
                pages,
                strategy.links_references,
            )
        )
    page = chunking_report(measured, built)
    assert page == chunking_report(measured, built)
    assert page.startswith("# M4 chunking\n") and page.endswith("\n")
    assert "| golden quotes in one unit | 1/1 | 1/1 | 1/1 |" in page
    assert "| documents that come back whole | 1/1 | 1/1 | 1/1 |" in page
    assert "made-up rule" not in page and "Chapter I - One" not in page


# --- properties (Hypothesis) ---------------------------------------------------------------------

# Made-up words, with the abbreviations a sentence cut must not split after.
WORD = st.sampled_from(
    ["bank", "shall", "keep", "record", "limit", "Board", "rule", "the", "of", "Rs.", "No.", "i.e."]
)
ROMAN_NUMERALS = ("I", "II", "III", "IV", "V", "IX")


@st.composite
def sentence(draw: st.DrawFn, words: int = 30) -> str:
    """-> a made-up sentence, sometimes without its full stop."""
    text = " ".join(draw(st.lists(WORD, min_size=2, max_size=words)))
    return text[0].upper() + text[1:] + draw(st.sampled_from([".", ".", ";", ":", ""]))


@st.composite
def prose(draw: st.DrawFn, most: int = 40) -> str:
    """-> sentences, sometimes wrapped over several lines."""
    text = " ".join(draw(st.lists(sentence(), min_size=1, max_size=most)))
    if draw(st.booleans()):
        words = text.split(" ")
        width = draw(st.integers(4, 15))
        text = "\n".join(" ".join(words[i : i + width]) for i in range(0, len(words), width))
    return text


@st.composite
def block(draw: st.DrawFn, number: int) -> str:
    """-> one block of a made-up direction: a heading, a numbered paragraph with sub-items, a
    table, a $$ block, a sentence too long to cut, or plain text."""
    kind = draw(
        st.sampled_from(["heading", "paragraph", "paragraph", "table", "math", "long", "text"])
    )
    if kind == "heading":
        roman = draw(st.sampled_from(ROMAN_NUMERALS))
        return draw(
            st.sampled_from(
                [
                    f"## **Chapter {roman} - Made-up**",
                    f"## **{chr(65 + number % 26)}. Made-up title**",
                    f"## **A.{number} Deeper title**",
                    "## Unlabelled made-up heading",
                    f"**Annex {roman}**",
                ]
            )
        )
    if kind == "paragraph":
        lines = [f"{number}. {draw(prose())}"]
        for n in range(1, draw(st.integers(0, 4)) + 1):
            lines.append(f"- ({n}) {draw(prose(12))}")
            for roman in ("i", "ii", "iii")[: draw(st.integers(0, 3))]:
                lines.append(f"   - ({roman}) {draw(prose(12))}")
        return "\n\n".join(lines)
    if kind == "table":
        cell = st.text("abc xyz", min_size=1, max_size=60)
        rows = [f"|{draw(cell)}|{draw(cell)}|" for _ in range(draw(st.integers(1, 90)))]
        if draw(st.integers(0, 9)) == 0:
            rows.insert(draw(st.integers(0, len(rows))), f"|{'w' * 3_100}|giant row|")
        return "\n".join(["|Name|Value|", "|---|---|", *rows])
    if kind == "math":
        terms = draw(st.lists(st.sampled_from(["x", "y_i", "\\sum z", "+", "="]), max_size=12))
        return "$$\n" + "\n".join(terms) + "\n$$"
    if kind == "long":
        return "a sentence with no end " * draw(st.integers(140, 200))
    return draw(prose())


@st.composite
def directions(draw: st.DrawFn) -> list[str]:
    """-> a made-up direction's pages: blocks, broken into pages at any line, some pages ending
    in a footnote."""
    count = draw(st.integers(1, 12))
    text = "\n\n".join(draw(block(number)) for number in range(1, count + 1)) + "\n"
    lines = text.split("\n")
    breaks = (
        sorted(set(draw(st.lists(st.integers(1, len(lines) - 1), max_size=6))))
        if len(lines) > 1
        else []
    )
    pages = [
        "\n".join(lines[a:b]) + "\n"
        for a, b in zip([0, *breaks], [*breaks, len(lines)], strict=True)
    ]
    return [
        page + (f"\n> {n} A made-up footnote.\n" if draw(st.booleans()) else "")
        for n, page in enumerate(pages, start=1)
    ]


def chunked(pages: list[str], strategy: str):
    built = streams(pages_of("rbi-90001", pages))
    return built["rbi-90001"], chunk_corpus(built, strategy)


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@given(pages=directions())
@settings(max_examples=60)
def test_units_put_back_together_are_the_document(strategy, pages):
    stream, chunks = chunked(pages, strategy)
    assert "".join(unit.text[unit.copied_chars :] for unit in chunks.units) == stream.text
    check = check_lossless(stream, chunks.units)
    assert check.ok, check.problems


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@given(pages=st.lists(st.text(max_size=400), min_size=1, max_size=5))
@example(pages=["\x85"])  # found by Hypothesis: a page of blank lines only gave no piece
@example(pages=[" ", "\n"])
@settings(max_examples=80)
def test_any_text_at_all_comes_back_whole(strategy, pages):
    stream, chunks = chunked(pages, strategy)
    check = check_lossless(stream, chunks.units)
    assert check.ok, check.problems


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@given(pages=directions())
@example(pages=[f"|Name|Value|\n|---|---|\n|{'w' * 3_100}|giant row|\n|a|a|\n"])
@settings(max_examples=60)
def test_no_unit_is_over_the_maximum_unless_it_cannot_be_cut(strategy, pages):
    """Over the maximum only if one block that cannot be cut: a sentence with no end, a $$
    block, or one table row with its table's header (which every part of a table carries)."""
    stream, chunks = chunked(pages, strategy)
    if strategy == "fixed":
        assert all(unit.chars <= FIXED_CHARS for unit in chunks.units)
        return
    for unit, start in zip(chunks.units, unit_starts(chunks.units), strict=True):
        if unit.chars > MAX_CHARS:
            end = start + unit.chars - unit.copied_chars
            if unit.kind == "table" and not unit.copied_chars:  # a first part: its own header
                rule = stream.text.find("|---|", start, end)
                start = stream.text.index("\n", rule) + 1 if rule >= 0 else start
            assert len(fine_atoms(stream.text, start, end)) == 1, unit.unit_id


@pytest.mark.parametrize("strategy", ["structure", "recursive"])
@given(pages=directions())
@example(pages=["$$\n\n> 1 A made-up footnote.\n", "\n$$\n\n"])  # a note inside a formula
@example(pages=["|Name|Value|\n", "|---|---|\n" + "|a made-up cell|1|\n" * 300])  # header split
@settings(max_examples=60)
def test_tables_and_formulas_stay_whole(strategy, pages):
    stream, chunks = chunked(pages, strategy)
    found = integrity({"rbi-90001": stream}, chunks.units, chunks.sections)
    assert (found.rows_cut, found.math_cut) == (0, 0)
    first_parts = []
    for unit in chunks.units:
        if unit.kind == "table" and unit.copied_chars:
            header = unit.text[: unit.copied_chars].split("\n")[:-1]
            assert all(is_table_row(line) for line in header)
            rows = [line for line in first_parts[-1].text.split("\n") if is_table_row(line)]
            assert rows[: len(header)] == header  # the first rows of the table's first part
        elif unit.kind == "table":
            first_parts.append(unit)


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
@given(pages=directions())
@settings(max_examples=30)
def test_chunking_is_deterministic(strategy, pages):
    assert jsonl_text(chunked(pages, strategy)[1].units) == jsonl_text(
        chunked(pages, strategy)[1].units
    )


@given(pages=directions())
@settings(max_examples=40)
def test_every_strategy_writes_the_same_record_and_edges(pages):
    for strategy in STRATEGIES:
        stream, chunks = chunked(pages, strategy)
        units, sections = chunks.units, chunks.sections
        ids = [unit.unit_id for unit in units]
        assert ids == [f"rbi-90001:{n:04d}" for n in range(1, len(units) + 1)]
        assert [unit.prev for unit in units] == [None, *ids[:-1]]
        assert [unit.next for unit in units] == [*ids[1:], None]
        assert [uid for section in sections for uid in section.unit_ids] == ids
        parent = {uid: section.section_id for section in sections for uid in section.unit_ids}
        assert all(unit.parent == parent[unit.unit_id] for unit in units)
        assert all(unit.strategy == strategy for unit in units + sections)
        assert all(list(unit.model_dump()) == list(Unit.model_fields) for unit in units)
        assert not integrity({"rbi-90001": stream}, units, sections).field_problems
        for unit in units:
            assert all(ids.index(child) > ids.index(unit.unit_id) for child in unit.children)
            if not STRATEGIES[strategy].links_references:
                assert unit.refs == unit.refs_unresolved == unit.refs_documents == ()

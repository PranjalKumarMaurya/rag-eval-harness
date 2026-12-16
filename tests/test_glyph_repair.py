"""The glyph repair rung, on a small PDF whose formula font maps every letter to the wrong text.

The font is PyMuPDF's own Nimbus Roman, standing in for Cambria Math. Its glyph table, and the rule
that says which font sets formulas, are swapped in by a fixture.
"""

import hashlib
from datetime import date

import pymupdf
import pytest

from rag_eval import glyph_repair, glyphs, guard
from rag_eval.corpus import Document
from rag_eval.glyph_repair import corrected_map, repair_by_glyphs, stacked_structure
from rag_eval.glyphs import Character
from rag_eval.parsing import damage, parse_document
from rag_eval.vision import VisionCache, escalate, estimate

FONT = pymupdf.Font("tiro")
TABLE = {FONT.has_glyph(ord(letter)): letter for letter in "ABDEFGKLMPRW"}
PROSE = "The exposure amount after risk mitigation shall be calculated by a bank each quarter."


@pytest.fixture(autouse=True)
def test_font(monkeypatch):
    """Makes the modules treat Nimbus Roman as the formula font."""
    for module in (glyph_repair, glyphs):
        monkeypatch.setattr(module, "CAMBRIA_MATH", TABLE)
    for module in (glyph_repair, glyphs, guard):
        monkeypatch.setattr(module, "is_math_font", lambda name: "Nimbus" in name)
    monkeypatch.setattr(glyph_repair, "GLYPH_COUNT", FONT.glyph_count)


def wrong_map() -> bytes:
    """A map with RBI's two faults: a doubled wrong math letter, and U+FFFD (here for A)."""
    doubled = ("\U0001d45f" * 2).encode("utf-16-be").hex().upper()
    lines = "\n".join(
        f"<{glyph:04X}> <{'FFFD' if TABLE[glyph] == 'A' else doubled}>" for glyph in sorted(TABLE)
    )
    return (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        f"{len(TABLE)} beginbfchar\n{lines}\nendbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("latin-1")


def make_document(*kinds: str) -> tuple[Document, bytes]:
    """Page kinds ("sound", "inline", "fraction") -> a PDF with one page of each."""
    doc = pymupdf.open()
    fonts = set()
    for kind in kinds:
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(72, 100, 523, 200), PROSE, fontsize=11)
        if kind == "sound":
            continue
        fonts.add(page.insert_font(fontname="F9", fontbuffer=FONT.buffer))
        if kind == "inline":
            page.insert_text((72, 240), "The capital charge is written as ", fontsize=11)
            page.insert_text((240, 240), "KRWA", fontname="F9", fontsize=11)
        else:
            page.insert_text((100, 250), "EAD", fontname="F9", fontsize=11)
            page.draw_line((95, 254), (130, 254), width=0.5)
            page.insert_text((100, 266), "LGD", fontname="F9", fontsize=11)
    for xref in fonts:
        doc.update_stream(int(doc.xref_get_key(xref, "ToUnicode")[1].split()[0]), wrong_map())
    content = doc.tobytes()
    document = Document(
        document_id="rbi-90002",
        title="Sample",
        citation_url="https://example.org/2",
        pdf_url="https://example.org/2.pdf",
        sha256=hashlib.sha256(content).hexdigest(),
        bytes=len(content),
        retrieved_on=date(2026, 12, 15),
        updated_as_on=None,
        license="RBI public document; unmodified copy in data/raw; © Reserve Bank of India",
    )
    return document, content


def repair(*kinds: str):
    """Page kinds -> the parsed document before and after the rung, its findings, and the PDF."""
    document, content = make_document(*kinds)
    before = parse_document(document, content)
    [after], found = repair_by_glyphs([before], lambda _: content)
    return before, after, found, content


@pytest.mark.integration
@pytest.mark.slow
def test_a_broken_font_map_is_fixed_by_the_glyphs_and_the_page_leaves_the_ladder():
    before, after, [found], _ = repair("inline")
    assert before.records[0].damage and "KRWA" not in before.records[0].text
    [record] = after.records
    assert (record.repair, record.damage, record.pending) == ("glyphs", 0, False)
    assert "The capital charge is written as" in record.text and "KRWA" in record.text
    assert found.fixed and found.damage_before and not found.damage_after


@pytest.mark.integration
@pytest.mark.slow
def test_a_stacked_fraction_still_goes_to_vision_with_the_right_letters(tmp_path):
    _, after, [found], content = repair("fraction")
    [record] = after.records
    assert found.stacked == ("fraction",) and not found.fixed
    assert (record.repair, record.damage, record.pending) == ("flagged", 0, True)
    assert "EAD" in record.text and "LGD" in record.text

    cache = VisionCache(tmp_path / "none.jsonl")
    assert estimate([after], cache, lambda _: content).pages_to_send == 1
    result = escalate([after], cache, lambda _: content, None, "vision is off")
    assert result.flagged == [("rbi-90002", 1, "claude-haiku-5-5 m2-glyph-v1: vision is off")]
    assert result.documents[0].records == [record]  # flagged, and it keeps the right letters


@pytest.mark.integration
@pytest.mark.slow
def test_a_sound_page_is_untouched():
    before, after, found, _ = repair("sound", "inline")
    assert after.records[0] == before.records[0]
    assert [page.page for page in found] == [2]

    before, after, found, _ = repair("sound")
    assert (after, found) == (before, [])


@pytest.mark.integration
@pytest.mark.slow
def test_a_page_that_the_guard_refuses_stays_on_the_ladder(monkeypatch):
    monkeypatch.setattr(glyph_repair, "rejection", lambda *_: "letters differ")
    _, after, [found], _ = repair("inline")
    assert (found.reason, found.fixed) == ("letters differ", False)
    assert after.records[0].pending


@pytest.mark.integration
@pytest.mark.slow
def test_another_version_of_the_font_is_left_alone(monkeypatch):
    monkeypatch.setattr(glyph_repair, "GLYPH_COUNT", FONT.glyph_count + 1)
    before, after, found, _ = repair("inline")
    assert after == before and found == []


def map_not_a_stream(content: bytes) -> bytes:
    """A PDF from make_document -> the same with its formula font's ToUnicode on a plain object."""
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        font = next(font[0] for font in doc.get_page_fonts(0) if "Nimbus" in font[3])
        other = doc.get_new_xref()
        doc.update_object(other, "<< /Kind /NotAStream >>")
        doc.xref_set_key(font, "ToUnicode", f"{other} 0 R")
        return doc.tobytes()


def test_a_font_map_that_is_not_a_stream_is_left_alone():
    content = map_not_a_stream(make_document("inline")[1])
    assert glyph_repair.glyph_markdown(content, [1]) == {}  # nothing corrected, nothing raised


@pytest.mark.integration
@pytest.mark.slow
def test_a_page_whose_font_map_is_not_a_stream_goes_on_to_vision(tmp_path):
    # Parsed with the damaged map, so the page is pending; the rung then meets a map it can't read.
    # (A PDF parsed with no readable map at all loses the formula's letters without a damage mark.)
    document, content = make_document("inline")
    before = parse_document(document, content)
    assert before.records[0].pending
    unreadable = map_not_a_stream(content)
    [after], found = repair_by_glyphs([before], lambda _: unreadable)
    assert after == before and found == []
    cache = VisionCache(tmp_path / "none.jsonl")
    assert estimate([after], cache, lambda _: unreadable).pages_to_send == 1


def test_corrected_map_uses_the_table_and_undoubles_the_rest():
    letter, other = next(iter(TABLE)), 0x0FFF
    doubled = "\U0001d465\U0001d465".encode("utf-16-be").hex()
    fixed = corrected_map(f"<{letter:04x}> <{doubled}>\n<{other:04x}> <{doubled}>\n<0003> <0020>")
    assert fixed == f"<{letter:04x}> <{ord(TABLE[letter]):04X}>\n<0fff> <0078>\n<0003> <0020>"


def character(text: str, x: float, baseline: float, is_math: bool = True) -> Character:
    """A 10 pt character."""
    return Character(text, x, x + 5, baseline, 10, is_math, 0)


@pytest.mark.parametrize(
    ("characters", "bars", "kinds"),
    [
        ([character("K", 0, 100), character("=", 8, 100)], [], ()),
        ([character("K", 0, 100), character("i", 6, 102)], [], ("sub- or superscript",)),
        ([character("K", 0, 100, False), character("2", 6, 96)], [], ("sub- or superscript",)),
        # No formula character in it: a footnote mark in the body text is not a formula.
        ([character("K", 0, 100, False), character("2", 6, 96, False)], [], ()),
        ([character("√", 0, 100), character("K", 8, 100)], [], ("root",)),
        ([character("K", 0, 100), character("T", 0, 114)], [(0, 10, 104)], ("fraction",)),
        ([character("K", 0, 100), character("T", 0, 114)], [], ()),  # two lines of text
        ([character("K", 0, 100)], [(0, 10, 102)], ()),  # an underline
    ],
)
def test_stacked_structure_is_found_by_position(characters, bars, kinds):
    assert stacked_structure(characters, bars) == kinds


@pytest.mark.integration
@pytest.mark.slow
def test_damage_alone_would_miss_the_lost_fraction():
    # The reason for the stacked rule: the letters are right, so damage() has nothing to say.
    _, after, _, _ = repair("fraction")
    assert damage(after.records[0].text) == 0

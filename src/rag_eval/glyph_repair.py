"""The free repair rung before vision: damaged pages are parsed again with their font map corrected.

The PDFs draw the right formula letters but map them to the wrong text (see glyphs.py). Correcting
that map in memory gives pymupdf4llm the right letters, so the layout stays the parser's own. What
it cannot give back is the shape of a formula: a fraction still comes out as two loose lines. Pages
with such stacked formulas therefore go on to vision, but with correct letters.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import pymupdf
import pymupdf4llm

from rag_eval.corpus import Document
from rag_eval.glyphs import CAMBRIA_MATH, GLYPH_COUNT, Character, is_math_font, page_characters
from rag_eval.guard import Override, page_reference, rejection
from rag_eval.parsing import ParsedDocument, clean_page, damage, update_record

_MAPPING = re.compile(r"<([0-9A-Fa-f]{4})>\s*<([0-9A-Fa-f]+)>")

# Where to look for a stacked formula, in font sizes. A character belongs to its neighbour's line of
# text if their baselines are less than 0.08 apart; from 0.9 apart it is on the next line.
_NEAR = 2.5
_SHIFT = (0.08, 0.9)
_ABOVE_OR_BELOW = 1.5
_BAR_HEIGHT, _BAR_WIDTH = 1.5, (4, 250)  # points: thinner than text, shorter than a table's rule


@dataclass(frozen=True)
class GlyphPage:
    """What the glyph repair found on one page that the text repair left damaged."""

    document_id: str
    page: int
    damage_before: int
    damage_after: int
    stacked: tuple[str, ...]  # kinds of stacked formula; they need vision
    reason: str | None  # why the guard refused the page, if it was asked

    @property
    def fixed(self) -> bool:
        """-> whether the page leaves the ladder here."""
        return not self.damage_after and not self.stacked and self.reason is None


# --- the corrected font map ------------------------------------------------------------------


def corrected_map(cmap: str) -> str:
    """A math font's ToUnicode map -> the same map with one right character per glyph.

    A glyph in CAMBRIA_MATH gets the table's character. Any other keeps its own, in plain form and
    without the repetition that doubles it on the page.
    """

    def fix(mapping: re.Match[str]) -> str:
        text = CAMBRIA_MATH.get(int(mapping[1], 16))
        if text is None:
            text = bytes.fromhex(mapping[2]).decode("utf-16-be", errors="replace")
            text = unicodedata.normalize("NFKC", text)
            if len(text) > 1 and len(set(text)) == 1:
                text = text[0]
        return f"<{mapping[1]}> <{text.encode('utf-16-be').hex().upper()}>"

    return _MAPPING.sub(fix, cmap)


def _correct_fonts(doc: pymupdf.Document, pages: Sequence[int]) -> int:
    """An open PDF and 1-based page numbers -> how many math fonts were corrected, in memory only.

    Two kinds of font are left as they are, and their pages stay damaged: one with another number of
    glyphs, which is another version and would make the table wrong, and one whose map has glyph
    ranges, which corrected_map does not read. The corpus has neither.
    """
    fonts = {font[0]: font for page in pages for font in doc.get_page_fonts(page - 1)}
    corrected = 0
    for xref, font in fonts.items():
        kind, reference = doc.xref_get_key(xref, "ToUnicode")
        if not is_math_font(font[3]) or font[2] != "Type0" or kind != "xref":
            continue
        # Without named=True, extract_font returns (name, extension, type, font file).
        font_file = cast(tuple[str, str, str, bytes], doc.extract_font(xref))[3]
        if pymupdf.Font(fontbuffer=font_file).glyph_count != GLYPH_COUNT:
            continue
        stream = int(reference.split()[0])
        # xref_stream gives None for an object that is not a stream. A ToUnicode entry is always a
        # stream in the corpus; handling None would change behaviour, so it is left to fail here.
        cmap = doc.xref_stream(stream).decode("latin-1")  # pyright: ignore[reportOptionalMemberAccess]
        if "beginbfrange" in cmap:
            continue
        doc.update_stream(stream, corrected_map(cmap).encode("latin-1"))
        corrected += 1
    return corrected


def glyph_markdown(content: bytes, pages: Sequence[int]) -> dict[int, str]:
    """PDF bytes and 1-based page numbers -> those pages' Markdown with the right formula letters.

    Empty if the PDF has no font to correct. The PDF itself is never changed.
    """
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        if not _correct_fonts(doc, pages):
            return {}
        # The corrected map is read only when the file is opened again.
        fixed = doc.tobytes()
    with pymupdf.open(stream=fixed, filetype="pdf") as doc:
        chunks = cast(
            list[dict[str, Any]],  # page_chunks=True: a list of dicts, not one string
            pymupdf4llm.to_markdown(
                doc, pages=[page - 1 for page in pages], page_chunks=True, use_ocr=False
            ),
        )
    return {chunk["metadata"]["page_number"]: chunk["text"] for chunk in chunks}


# --- stacked formulas ------------------------------------------------------------------------


def page_bars(content: bytes, page: int) -> list[tuple[float, float, float]]:
    """PDF bytes and a 1-based page number -> its short thin lines, as (left, right, height)."""
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        boxes = [drawing["rect"] for drawing in doc[page - 1].get_drawings()]
    low, high = _BAR_WIDTH
    return [
        (box.x0, box.x1, (box.y0 + box.y1) / 2)
        for box in boxes
        if box.height < _BAR_HEIGHT and low < box.width < high
    ]


def stacked_structure(
    characters: list[Character], bars: list[tuple[float, float, float]]
) -> tuple[str, ...]:
    """A page's characters and short lines -> the kinds of stacked formula on it, from positions.

    - root: a formula character is a root sign;
    - sub- or superscript: a formula character stands 0.08 to 0.9 font sizes above or below the
      baseline of a character at most 2.5 font sizes to its side;
    - fraction: a short thin line has formula characters at most 1.5 font sizes above and below it.
    """
    math = [c for c in characters if c.is_math]
    kinds = []
    if any(c.text == "√" for c in math):
        kinds.append("root")
    low, high = _SHIFT
    if any(
        low * c.size < abs(c.baseline - other.baseline) < high * c.size
        and abs(c.x0 - other.x0) < _NEAR * c.size
        for c in math
        for other in characters
    ):
        kinds.append("sub- or superscript")
    for left, right, height in bars:
        # A character's top is about 0.7 font sizes above its baseline.
        over = [c for c in math if left - 2 <= c.x0 <= right]
        above = any(0 < height - c.baseline < _ABOVE_OR_BELOW * c.size for c in over)
        below = any(0 < c.baseline - height < _ABOVE_OR_BELOW * c.size for c in over)
        if above and below:
            kinds.append("fraction")
            break
    return tuple(kinds)


# --- the rung --------------------------------------------------------------------------------


def repair_by_glyphs(
    documents: list[ParsedDocument],
    load_pdf: Callable[[Document], bytes],
    overrides: Sequence[Override] = (),
) -> tuple[list[ParsedDocument], list[GlyphPage]]:
    """Documents after the text repair -> the same with right formula letters, and what was found.

    Only damaged pages are parsed again, so no sound page can change. A page leaves the ladder here
    if its new text has no damage, the page has no stacked formula, and the guard accepts the text.
    Any other page keeps its new text and is marked "flagged", which sends it on to vision.
    """
    repaired, found = [], []
    for parsed in documents:
        pending = [record.page for record in parsed.records if record.pending]
        content = load_pdf(parsed.document) if pending else b""
        texts = glyph_markdown(content, pending) if pending else {}
        records = []
        for record in parsed.records:
            if record.page in texts:
                text = clean_page(texts[record.page], parsed.cleaning)
                characters = page_characters(content, record.page)
                stacked = stacked_structure(characters, page_bars(content, record.page))
                reason = None
                if not damage(text) and not stacked:
                    reference = page_reference(content, record.page, parsed, overrides)
                    reason = rejection(text, "end_turn", reference)
                page = GlyphPage(
                    record.document_id, record.page, record.damage, damage(text), stacked, reason
                )
                found.append(page)
                if page.damage_after <= page.damage_before:
                    record = update_record(record, text, "glyphs" if page.fixed else "flagged")
            records.append(record)
        repaired.append(replace(parsed, records=records))
    return repaired, found

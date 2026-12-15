"""What a page really draws: Cambria Math characters read by glyph id, not from the text layer.

A PDF stores each character as a glyph id, the number of a shape in the font, plus a map from glyph
id to text. In this corpus that map is wrong for many formula letters: "reduced" reads "rrrrrrr" and
a_i reads "b_i", each letter doubled. The glyph ids are right, because they are what gets drawn.
"""

import unicodedata
from dataclasses import dataclass

import pymupdf

_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LOWER = _UPPER.lower()
_DIGITS = "0123456789"

GLYPH_COUNT = 7_614  # of the Cambria Math in the corpus, which the table below is for

# The first glyph id of each run in Cambria Math (the same font in every PDF of the corpus that has
# formulas). Every glyph used on the 37 damaged pages was compared with its drawn
# shape on 2026-12-15.
_RUNS = (
    (1775, _UPPER),  # bold
    (1801, _LOWER),
    (1827, _UPPER),  # italic
    (1853, _LOWER),
    (2009, "αβγδεζηθικλμνξοπρ"),
    (2157, _UPPER),  # bold italic
    (2777, _DIGITS),  # bold
    (2868, _DIGITS),  # small sizes, for subscripts and superscripts, from here on
    (2885, _UPPER),
    (2911, _LOWER),
    (3002, _UPPER),  # italic
    (3028, _LOWER),
    (3250, _UPPER),  # bold italic
    (3276, _LOWER),
)
# Large symbols, which the text layer has as U+FFFD or a Malayalam or Sinhala letter.
_SYMBOLS = {
    "ϵ": (3106,),
    "/": (3415, 3416),
    "(": (3435, 3436, 3437, 4672),
    ")": (3439, 3440, 3441, 4673),
    "[": (3427, 3428),
    "]": (3431, 3432),
    "{": (3419,),
    "}": (3423,),
    "√": (3493, 3496, 3497),
    "∑": (3533,),
}
CAMBRIA_MATH: dict[int, str] = {
    first + offset: character for first, run in _RUNS for offset, character in enumerate(run)
} | {glyph: symbol for symbol, glyphs in _SYMBOLS.items() for glyph in glyphs}


@dataclass(frozen=True)
class Character:
    """One character as drawn: its text, where it starts and ends, its baseline and its size."""

    text: str
    x0: float
    x1: float
    baseline: float
    size: float
    is_math: bool
    glyph: int


def is_math_font(name: str) -> bool:
    """Font name -> whether it sets formulas (Cambria Math in this corpus)."""
    return "Math" in name


def span_characters(span: dict) -> list[Character]:
    """One span of PyMuPDF's text trace -> the characters it draws, spaces left out.

    In a math font a character with glyph id -1 is dropped: it is the second half of a doubled
    letter, which the text layer adds and the page does not draw.
    """
    math = is_math_font(span["font"])
    characters = []
    for code, glyph, origin, box in span["chars"]:
        text = chr(code)
        if math:
            if glyph == -1:
                continue
            text = CAMBRIA_MATH.get(glyph) or unicodedata.normalize("NFKC", text)
        if text.strip():
            characters.append(Character(text, box[0], box[2], origin[1], span["size"], math, glyph))
    return characters


def page_characters(content: bytes, page: int) -> list[Character]:
    """PDF bytes and a 1-based page number -> every character drawn there, spaces left out."""
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        return [c for span in doc[page - 1].get_texttrace() for c in span_characters(span)]

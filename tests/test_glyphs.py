"""Reading Cambria Math by glyph id, with hand-made text-trace spans."""

import pytest

from rag_eval.glyphs import CAMBRIA_MATH, span_characters


def span(chars: list[tuple[str, int]], font: str = "CambriaMath") -> dict:
    """(stored character, glyph id) pairs -> a span as PyMuPDF's get_texttrace gives it."""
    return {
        "font": font,
        "size": 12.0,
        "chars": [
            (ord(stored), glyph, (6.0 * x, 100.0), (6.0 * x, 90.0, 6.0 * x + 6, 102.0))
            for x, (stored, glyph) in enumerate(chars)
        ],
    }


def drawn(chars: list[tuple[str, int]], font: str = "CambriaMath") -> str:
    return "".join(character.text for character in span_characters(span(chars, font)))


def test_a_formula_is_read_by_its_glyphs_when_the_stored_letters_are_wrong():
    # rbi-13729 p7 stores the subscript "reduced" as fourteen times 𝑟.
    reduced = [3045, 3032, 3031, 3048, 3030, 3032, 3031]
    stored = [pair for glyph in reduced for pair in (("𝑟", glyph), ("𝑟", -1))]
    assert drawn(stored) == "reduced"
    # rbi-13399 p72 stores a_i as 𝑏𝑏𝑖𝑖.
    assert drawn([("𝑏", 1853), ("𝑏", -1), ("𝑖", 3036), ("𝑖", -1)]) == "ai"


def test_bold_digits_greek_and_large_symbols_are_in_the_table():
    # rbi-13399 p83 stores ₹50.10 as ₹5555.1111.
    amount = [("₹", 7311), ("𝟓", 2782), ("𝟓", -1), ("𝟓", 2777), ("𝟓", -1), (".", 484)]
    amount += [("𝟏", 2778), ("𝟏", -1), ("𝟏", 2777), ("𝟏", -1)]
    assert drawn(amount) == "₹50.10"
    assert drawn([("𝜌", 2025), ("�", 3533), ("�", 3437), ("൯", 3441)]) == "ρ∑()"


def test_an_unlisted_glyph_and_other_fonts_keep_their_stored_text():
    assert drawn([("=", 3404), ("𝑥", 9999)]) == "=x"
    assert drawn([("r", 3032), ("s", -1)], font="ArialMT") == "rs"  # -1 is normal in a ligature


@pytest.mark.parametrize(("first", "run"), [(1827, "ABC"), (1853, "abc"), (2868, "012")])
def test_runs_follow_the_alphabet(first, run):
    assert [CAMBRIA_MATH[first + offset] for offset in range(3)] == list(run)

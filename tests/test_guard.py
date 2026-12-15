"""The guard, with hand-made pages: what each check catches and what it must let through."""

import dataclasses
import json
import string
from collections import Counter
from decimal import Decimal
from functools import cache

import pymupdf
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_eval.glyphs import Character
from rag_eval.guard import (
    GuardError,
    Override,
    Reference,
    _in_order,
    _shared,
    build_reference,
    letters,
    listed,
    numbers,
    page_blocks,
    page_rows,
    read_overrides,
    rejection,
    swaps,
    word_recall,
    words,
)

PROSE = "The exposure amount after risk mitigation shall be calculated by a bank each quarter."
LONG = " ".join([PROSE] * 20)  # 280 words, so one wrong token is far above 98% word recall


@dataclasses.dataclass(frozen=True)
class Span:
    """Part of a printed line: what the text layer stores, and what is drawn if that differs."""

    stored: str
    drawn: str | None = None
    font: str = "ArialMT"
    raised: float = 0.0


def math(drawn: str, stored: str | None = None, raised: float = 0.0) -> Span:
    """Drawn text, and what the text layer stores -> a span in the corpus's formula font."""
    return Span(stored or drawn, drawn, "CambriaMath", raised)


def page(*lines: list[str | Span]) -> tuple[list[dict], list[Character]]:
    """Lines of spans -> the blocks and the characters PyMuPDF would give, one line every 20 pt."""
    rows, characters = [], []
    for index, line in enumerate(lines, start=1):
        x, spans = 0.0, []
        for item in line:
            span = Span(item) if isinstance(item, str) else item
            baseline = 20.0 * index - span.raised
            spans.append({"font": span.font, "text": span.stored, "origin": (x, baseline)})
            for text in span.drawn or span.stored:
                if text != " ":
                    is_math = "Math" in span.font
                    characters.append(Character(text, x, x + 5, baseline, 10, is_math, 0))
                x += 5
        rows.append({"spans": spans})
    return [{"type": 1}, {"lines": rows}], characters  # an image block has no lines


def reference_for(*lines: list[str | Span], **kwargs) -> Reference:
    """Lines of spans -> the reference of a page with those lines."""
    return build_reference(*page(*lines), **kwargs)


def verdict(answer: str, *lines: list[str | Span], **kwargs) -> str | None:
    """An answer and the page's lines, both after a long paragraph -> the guard's verdict."""
    reference = reference_for([LONG], *lines, **kwargs)
    assert word_recall(f"{LONG}\n{answer}", reference.words) >= 0.98
    return rejection(f"{LONG}\n{answer}", "end_turn", reference)


# --- reading words, numbers and letters ------------------------------------------------------


def test_digits_and_letters_glued_together_match_the_same_text_with_a_space():
    assert words("≤ 10years") == words("≤ 10 years")
    assert words("CET1 capital") == words("CET 1 capital")
    assert words("1 0 years") != words("10 years")  # digits are never glued or split


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.5 and 10years", ["0.5", "10"]),
        ("0.03*2*200*.952", ["0.03", "2", "200", "0.952"]),  # an asterisk that multiplies
        ("(1-1<sup>2</sup>) (1-1²)", ["1", "1", "2", "1", "1", "2"]),
        ("**10** per cent, 16,17 of March 31,2027", ["10", "16", "17", "31", "2027"]),
        ("₹1,00,000 and ₹1,000.50 and 12,34,56,789", ["100000", "1000.5", "123456789"]),
        ("0.50, 5.0, 100, 0.0 and 20%", ["0.5", "5", "100", "0", "20"]),
        (r"$\frac{4}{5}$ $\frac45$ $^{4}/_{5}$ 4/5", ["4", "5"] * 4),
        (r"$1{,}000 \times 0.05\cdot 2 = 1^{2}_{3}$", ["1000", "0.05", "2", "1", "2", "3"]),
    ],
)
def test_numbers_have_one_spelling_whatever_the_format(text, expected):
    assert numbers(text) == expected


def test_letters_are_the_same_in_latex_and_in_print():
    assert letters(r"$\rho * \sum_c SCVA_c$") == letters("ρ ∗ ∑ SCVA c c") - letters("")
    assert letters(r"$\text{Risk} = \mathbf{K}_{hedged}$") == letters("Risk = K hedged")
    assert letters(r"$\max(0, \Delta)$") == letters("Max(0, ∆)")
    assert letters(r"$h \in c$") == letters("hϵc")
    assert letters("$K$") != letters("$k$")


# --- what the page holds ---------------------------------------------------------------------


def test_reference_leaves_out_the_header_and_the_page_number():
    lines = [["Directions, 2026"], ["where ", math("K", "KK"), " is 35"], ["47"]]
    reference = reference_for(*lines, headers=("_Directions, #_",))
    assert reference.words == words("where is 35")  # the stored formula letters are not trusted
    assert reference.numbers == {"35": 1}
    assert reference.letters == letters("where K is")


def test_a_superscript_is_a_number_of_its_own_in_the_same_row():
    reference = reference_for(["(1-1", Span("2", raised=2.5), ")"])
    assert reference.row_numbers == [["1", "1", "2"]]
    assert "12" not in reference.words


# --- the verdict -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("30 per cent, 4 and 4, or 0.5", None),
        ("30 per cent, 4 and 4, or 0.50", None),
        ("35 per cent, 4 and 4, or 0.5", "numbers missing: 30 ×1"),
        ("30 per cent, 4 and, or 0.5", "numbers missing: 4 ×1"),  # both 4s must be there
        ("30 per cent, 4 and 4, or 5.0", "numbers missing: 0.5 ×1"),
        ("30 per cent, 4 and 4, or 0.5 7", "numbers added: 7 ×1"),
        ("30 per cent, 4 and 4 4, or 0.5", "numbers added: 4 ×1"),
        ("30 per cent, 4 and 4, or $0.5^2$", "numbers added: 2 ×1"),
    ],
)
def test_the_numbers_are_those_on_the_page_each_as_often(answer, reason):
    assert verdict(answer, ["30 per cent, 4 and 4, or 0.5"]) == reason


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("The weight is 5 per cent.\n$RW = 5 * 0.929$", None),
        # The 5 in the formula must not stand in for the one the sentence lost.
        ("The weight is 6 per cent.\n$RW = 5 * 0.929$", "numbers missing: 5 ×1"),
        ("The weight is 5 per cent.\n$RW = 5 * 0.992$", "numbers missing: 0.929 ×1"),
    ],
)
def test_a_formula_number_is_counted_on_both_sides(answer, reason):
    lines = [["The weight is 5 per cent."], [math("RW= 5 ∗0.929", "RRRR= 5 ∗0.929")]]
    assert verdict(answer, *lines) == reason


def test_formatting_is_not_an_error():
    lines = [["Assets of ₹1,00,000 at 0.50 or ", math("4/5", "45�"), " of it"]]
    assert verdict(r"Assets of ₹100000 at 0.5 or $\frac{4}{5}$ of it", *lines) is None
    # As on rbi-13159 p151: a formula in the body font, answered as LaTeX.
    assert verdict("$$M_T = 1 + 0.8(M_L - 1)$$", ["MT = 1 + 0.8(ML - 1)"]) is None


def test_swapped_numbers_in_a_table_row_are_reported_with_both_orders():
    rows = [["Counterparty 1   99.49   55.74   43.75"], ["Counterparty 2   24.47   11.42   13.05"]]
    good = "|Counterparty 1|99.49|55.74|43.75|\n|Counterparty 2|24.47|11.42|13.05|"
    assert verdict(good, *rows) is None
    bad = good.replace("24.47|11.42", "11.42|24.47")
    assert verdict(bad, *rows) == (
        "numbers out of order: row 3: page 2 24.47 11.42 13.05, answer 2 11.42 24.47 13.05"
    )


def test_order_is_compared_within_printed_rows_only():
    # Two columns, which an answer gives one after the other.
    reference = reference_for(["1 and 2      5 and 6"], ["3 and 4      7 and 8"])
    assert swaps("1 and 2\n3 and 4\n\n5 and 6\n7 and 8", reference) == []
    # One paragraph of the answer holds both printed rows. Within a row a swap shows ...
    reference = reference_for(["from 10 to 20 and"], ["from 30 to 40"])
    assert swaps("from 10 to 20 and from 30 to 40", reference) == []
    assert swaps("from 20 to 10 and from 30 to 40", reference) == [
        "row 1: page 10 20, answer 20 10"
    ]
    # ... and across rows it does not. This is the known limit of the check.
    assert swaps("from 10 to 30 and from 20 to 40", reference) == []


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (r"$K_{reduced} = \rho * \sum_C SCVA_C$", None),
        (r"$K_{reduced} = p * \sum_C SCVA_C$", "letters differ: missing ρ ×1; added p ×1"),
        (r"$k_{reduced} = \rho * \sum_C SCVA_C$", "letters differ: missing K ×1; added k ×1"),
        (r"$K_{reduced} = \rho * \sum_C SCVA_c$", "letters differ: missing C ×1; added c ×1"),
        (
            r"$K_{reduced} = \rho * \sum_C SCVA_C MT$",
            "letters differ: missing none; added T ×1, M ×1",
        ),
    ],
)
def test_formula_letters_must_be_those_drawn_not_those_stored(answer, reason):
    # Stored as on rbi-13729 p7: every letter doubled, and most of them wrong.
    drawn, stored = "Kreduced=ρ∗∑C SCVAC", "KKrrrrrrrrrrrrrr=ρρ∗෍CC SSSSSSSSCC"
    assert verdict(answer, [math(drawn, stored)]) == reason


def test_a_missing_table_row_still_fails():
    rows = [("<= 1 year", "0.5"), ("> 1 year, <= 3 years", "2"), ("> 3 years, <= 5 years", "4")]
    rows += [("> 5 years, <= 10 years", "6"), ("> 10 years", "12"), ("All others", "15")]
    lines = [[f"{label}   {weight}"] for label, weight in rows]
    table = [f"|{a.replace(' year', 'year')}|{b}|" for a, b in rows]  # glued, as the parser does
    assert verdict("\n".join(table), *lines) is None
    for gone in range(len(table)):
        kept = table[:gone] + table[gone + 1 :]
        assert "numbers missing" in verdict("\n".join(kept), *lines)


def test_word_recall_counts_repeats():
    assert word_recall("bank bank shall", words("bank bank bank shall")) == 0.75
    assert word_recall("**Bank** <u>shall</u>", words("bank shall")) == 1.0


# --- overrides -------------------------------------------------------------------------------

OVERRIDE = Override("rbi-1", 1, "adaausting", "adjusting", "misprint", "A. Person", "2026-12-15")
MISPRINT = [math("weight after adaausting for maturity")]


def test_an_override_accepts_the_corrected_text_and_only_that():
    assert verdict("$weight after adjusting for maturity$", MISPRINT) is not None
    assert verdict("$weight after adjusting for maturity$", MISPRINT, overrides=[OVERRIDE]) is None
    other = verdict("$weight after adjusting for matureity$", MISPRINT, overrides=[OVERRIDE])
    assert other == "letters differ: missing none; added e ×1"


@pytest.mark.parametrize("lines", [[["no misprint here"]], [MISPRINT, MISPRINT]])
def test_an_override_that_does_not_fit_its_page_stops_the_run(lines):
    with pytest.raises(GuardError, match="rbi-1 p1.*exactly once"):
        reference_for(*lines, overrides=[OVERRIDE])


def test_overrides_are_read_from_json(tmp_path):
    path = tmp_path / "guard_overrides.json"
    path.write_text(json.dumps([dataclasses.asdict(OVERRIDE)]), encoding="utf-8")
    assert read_overrides(path) == [OVERRIDE]


# --- properties (Hypothesis) ---------------------------------------------------------------------


def indian(n: int) -> str:
    """An integer -> its Indian grouping: 1,00,000 and 12,34,56,789."""
    digits = str(n)
    head, pairs = digits[:-3], []
    while head:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([*pairs, digits[-3:]])


@given(
    whole=st.integers(0, 10**12),
    fraction=st.text("0123456789", max_size=6),
    grouping=st.sampled_from(["none", "indian", "western"]),
    per_cent=st.booleans(),
)
def test_a_number_has_one_value_whatever_its_grouping_zeros_or_per_cent_sign(
    whole, fraction, grouping, per_cent
):
    written = {"none": str(whole), "indian": indian(whole), "western": f"{whole:,}"}[grouping]
    if fraction:
        written += f".{fraction}"
    # Decimal is the judge, not our code: 1,00,000.50 and 100000.5 have one value.
    value = Decimal(f"{whole}.{fraction}" if fraction else str(whole))
    sign = "%" if per_cent else ""
    assert numbers(f"Loans of ₹{written}{sign} or more") == [format(value.normalize(), "f")]


@given(fraction=st.text("0123456789", min_size=1, max_size=6))
def test_a_decimal_without_its_leading_zero_has_the_same_value(fraction):
    assert numbers(f"a weight of .{fraction}") == numbers(f"a weight of 0.{fraction}")


WORD = st.text(string.ascii_letters, min_size=1, max_size=8)
NUMBER = st.one_of(
    st.integers(0, 10**6).map(str),
    st.decimals(0, 10**4, places=2, allow_nan=False, allow_infinity=False).map(str),
)


@st.composite
def printed_rows(draw: st.DrawFn) -> list[list[str]]:
    """-> rows of words and numbers, each row with a word: a row of one number is a page number."""
    rows = draw(st.lists(st.lists(st.one_of(WORD, NUMBER), max_size=8), min_size=1, max_size=6))
    return [[draw(WORD), *row] for row in rows]


def as_text(rows: list[list[str]]) -> str:
    return "\n".join(" ".join(row) for row in rows)


@given(rows=printed_rows())
def test_an_answer_identical_to_the_page_always_passes(rows):
    reference = reference_for(*[[" ".join(row)] for row in rows])
    assert rejection(as_text(rows), "end_turn", reference) is None


@given(rows=printed_rows(), data=st.data())
def test_changing_any_one_number_always_fails(rows, data):
    places = [
        (r, t) for r, row in enumerate(rows) for t, token in enumerate(row) if token[0].isdigit()
    ]
    if not places:
        rows[0].append("7")
        places = [(0, len(rows[0]) - 1)]
    reference = reference_for(*[[" ".join(row)] for row in rows])
    r, t = data.draw(st.sampled_from(places))
    rows[r][t] = str(Decimal(rows[r][t]) + data.draw(st.integers(1, 1000)))
    assert rejection(as_text(rows), "end_turn", reference) is not None


@given(rows=printed_rows(), data=st.data())
def test_adding_any_one_number_always_fails(rows, data):
    reference = reference_for(*[[" ".join(row)] for row in rows])
    r = data.draw(st.integers(0, len(rows) - 1))
    rows[r].insert(data.draw(st.integers(0, len(rows[r]))), data.draw(NUMBER))
    assert rejection(as_text(rows), "end_turn", reference) is not None


# --- gaps found by mutation testing (docs/results/m2b-mutation.md) --------------------------------


def test_a_gap_between_digits_is_a_word_break_and_adds_no_letters():
    assert words("3*2 and 1<sup>2</sup>") == Counter({"2": 2, "3": 1, "and": 1, "1": 1})
    assert letters("$1*2$ and 1<sup>2</sup>") == letters("and")


def test_latex_leftovers_and_misencoded_symbols_are_not_letters():
    assert letters(r"$\frac45 K$") == letters("K")  # \frac45 is 4/5, no letters
    assert letters(r"$a\,b \\ c$") == letters("a b c")  # spacing and line-break commands
    assert letters("ρ അ ෍ K") == letters("ρ K")  # Malayalam and Sinhala code points: symbols


def test_max_and_min_are_letters_and_differ():
    assert letters(r"$\min(a, b)$") == letters("min(a, b)")
    assert letters(r"$\max(a)$") != letters(r"$\min(a)$")


def test_page_blocks_reads_the_page_it_is_given():
    with pymupdf.open() as doc:
        for text in ("First page", "Second page"):
            doc.new_page().insert_text((72, 72), text)
        content = doc.tobytes()
    blocks = page_blocks(content, 2)
    text = " ".join(s["text"] for b in blocks for line in b.get("lines", []) for s in line["spans"])
    assert text == "Second page"


def test_a_header_in_several_spans_or_with_other_spaces_is_still_left_out():
    split = reference_for(["Directions, ", "2026"], ["where is 35"], headers=("_Directions, #_",))
    assert "directions" not in split.words
    glued = reference_for(["Directions,2026"], ["where is 35"], headers=("_Directions, #_",))
    assert glued.numbers == {"35": 1}  # the row read by glyph lost the header's space


def test_two_identical_lines_on_one_baseline_are_both_kept():
    def line(x: float) -> dict:
        return {"lines": [{"spans": [{"font": "ArialMT", "text": "Note A", "origin": (x, 50.0)}]}]}

    assert build_reference([line(0.0), line(300.0)], []).words == words("Note A Note A")


def test_only_a_gap_wider_than_a_fifth_of_the_font_size_is_a_space():
    def row(gap: float) -> list[str]:
        return page_rows(
            [
                Character("a", 0, 5, 20, 10, False, 0),
                Character("b", 5 + gap, 10 + gap, 20, 10, False, 0),
            ]
        )

    assert row(1.0) == ["ab"]  # 1 pt at size 10: kerning
    assert row(3.0) == ["a b"]


def test_a_baseline_that_moves_by_one_point_ends_a_number():
    reference = reference_for(["(1-1", Span("2", raised=1.0), ")"])
    assert reference.row_numbers == [["1", "1", "2"]]


def test_word_recall_of_a_page_without_words_is_one():
    assert word_recall("anything", Counter()) == 1.0


def test_recall_of_exactly_the_limit_passes():
    page_words = (PROSE.split() * 4)[:49]
    reference = reference_for([" ".join([*page_words, "riskweight"])])
    one_split = " ".join([*page_words, "risk weight"])  # same letters, one word fewer: 49/50
    assert rejection(one_split, "end_turn", reference) is None
    two_split = " ".join([*page_words[:-1], "ba nk", "risk weight"])  # 48/50
    assert rejection(two_split, "end_turn", reference) == "word recall 0.960 is below 0.98"


def test_listed_shows_at_most_ten_and_says_when_there_are_more():
    ten = Counter({letter: 10 - i for i, letter in enumerate("abcdefghij")})
    shown = "a ×10, b ×9, c ×8, d ×7, e ×6, f ×5, g ×4, h ×3, i ×2, j ×1"
    assert listed(ten) == shown
    eleven = Counter({letter: 11 - i for i, letter in enumerate("abcdefghijk")})
    assert listed(eleven) == "a ×11, b ×10, c ×9, d ×8, e ×7, f ×6, g ×5, h ×4, i ×3, j ×2, …"


def test_shared_counts_repeats():
    assert _shared(["4", "4", "5", "4"], ["4", "5", "4"]) == ["4", "4", "5"]


@cache
def longest_common(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    """The textbook recursion: the judge for _in_order's table."""
    if not left or not right:
        return 0
    if left[0] == right[0]:
        return 1 + longest_common(left[1:], right[1:])
    return max(longest_common(left[1:], right), longest_common(left, right[1:]))


@given(st.lists(st.sampled_from("123"), max_size=7), st.lists(st.sampled_from("123"), max_size=7))
def test_in_order_is_the_longest_common_subsequence(left, right):
    assert _in_order(left, right) == longest_common(tuple(left), tuple(right))


def test_a_swap_is_found_in_an_answer_line_with_only_two_numbers():
    assert swaps("from 20 to 10", reference_for(["from 10 to 20"])) == [
        "row 1: page 10 20, answer 20 10"
    ]

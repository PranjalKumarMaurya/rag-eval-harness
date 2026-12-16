"""The guard: decides from the PDF alone whether a model's answer to a page can be used."""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import pymupdf

from rag_eval.glyphs import Character, is_math_font, page_characters
from rag_eval.parsing import WRONG_SCRIPT, ParsedDocument, damage, normalise, strip_markup

# Change it whenever the check changes.
# v1: 98% of the words. It counted "10years" as one word and glued neighbouring PDF spans together,
#     so it rejected right answers.
# v2: digits and letters never share a word, and spans are joined with spaces.
# v3: also every number outside the formulas. v4: every number on the page.
# v5: the page is read by glyph id; no number may be added, numbers in a row keep their order, and
#     the letters are the same.
GUARD_VERSION = "m2-guard-v5"
MIN_RECALL = 0.98
# Baselines at most this many points apart belong to one printed row. Subscripts are closer to their
# line than this or get a row of their own; the next line of text is at least 12 points away.
ROW_TOLERANCE = 3.0
# A wider gap than this, in font sizes, is a space between words. A word space in Arial is 0.28; the
# thin space after the point of 50.10 on rbi-13399 p83 is 0.17.
WORD_GAP = 0.2

_WORD = re.compile(r"\d+|[^\W\d_]+")  # a run of digits or a run of letters, never both
_NUMBER = re.compile(r"\d+(?:\.\d+)?|(?<![\d.])\.\d+")
# "1,000" and "1,00,000", but not the list "16,17" or the date "31,2027".
_GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{2,3})*,\d{3}(?![\d,])")
# What must not vanish between two digits: "3*2" is not 32, "1<sup>2</sup>" and "1²" are not 12.
_DIGIT_GAP = re.compile(
    r"(?<=\d)(?:[*_~]|</?\w+>)+(?=[\d.])|(?<=\d)(?=[\u00b2\u00b3\u00b9\u2070-\u209f])"
)
_BARE_NUMBER = re.compile(r"\d{1,4}")

_LATEX = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$", re.DOTALL)
_SHORT_FRACTION = re.compile(r"\\[dt]?frac\s*(\d)\s*(\d)")  # \frac45 is 4/5, not 45
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_FUNCTION = re.compile(r"\b(?:max|min)(?![a-z])", re.IGNORECASE)  # \max is printed as "Max" too
# fmt: off
_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "zeta": "ζ", "eta": "η", "theta": "θ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}  # without epsilon, which is printed for ∈
# fmt: on


class GuardError(RuntimeError):
    """An override does not fit the page it names."""


# --- reading numbers, words and letters ------------------------------------------------------


def words(text: str) -> Counter[str]:
    """Text -> how often each word occurs.

    Digits and letters never share a word, so "10years" and "10 years" count the same.
    """
    plain = unicodedata.normalize("NFKC", strip_markup(_DIGIT_GAP.sub(" ", text)))
    return Counter(_WORD.findall(plain.casefold()))


def _latex_as_text(match: re.Match[str]) -> str:
    """A LaTeX formula -> its letters and numbers: "\\frac{1}{\\rho}" -> " {1}{ρ}"."""
    formula = _SHORT_FRACTION.sub(r" \1 \2 ", match[0]).replace("{,}", ",")
    formula = _COMMAND.sub(
        lambda c: _GREEK.get(c[1]) or (c[1] if c[1] in ("max", "min") else " "), formula
    )
    return formula.replace("\\", " ")


def _plain(text: str) -> str:
    """Markdown or PDF text -> the text that numbers and letters are read from."""
    text = _LATEX.sub(_latex_as_text, text)
    text = unicodedata.normalize("NFKC", strip_markup(_DIGIT_GAP.sub(" ", text)))
    return WRONG_SCRIPT.sub(" ", text)


def _spelled(number: str) -> str:
    """A number -> one spelling of it: ".50" and "0.5" are both "0.5", "5.0" is "5"."""
    if "." not in number:
        return number
    whole, fraction = number.split(".")
    fraction = fraction.rstrip("0")
    return f"{whole or '0'}.{fraction}" if fraction else whole or "0"


def numbers(text: str) -> list[str]:
    """Text -> its numbers, in order and in one spelling.

    Grouping commas and trailing zeros go: 1,00,000 is 100000, 0.50 is 0.5 and .5 is 0.5. So 1.10
    and 1.1 count as the same number, which is the price of accepting 0.50 for 0.5.
    """
    found = _NUMBER.findall(_GROUPED.sub(lambda n: n[0].replace(",", ""), _plain(text)))
    return [_spelled(number) for number in found]


def letters(text: str) -> Counter[str]:
    """Text -> how often each letter occurs, capitals apart, Greek kept.

    Symbols are not letters: ∈ and the ϵ that RBI prints for it are left out.
    """
    # RBI prints ϵ for ∈; it must go before _plain makes it a plain ε. ∆ is the increment sign.
    plain = _plain(text.replace("ϵ", " ")).replace("\u2206", "Δ")
    plain = _FUNCTION.sub(lambda name: name[0].lower(), plain)
    return Counter(character for character in plain if character.isalpha())


# --- what the page holds ---------------------------------------------------------------------


@dataclass(frozen=True)
class Override:
    """A place where the PDF itself is wrong, checked by a person (fields = JSON keys)."""

    document_id: str
    page: int
    pdf_text: str  # as the page has it; must occur exactly once on the page
    answer_text: str  # what an answer must have instead
    reason: str
    verified_by: str
    date: str


def read_overrides(path: Path) -> list[Override]:
    """Path of guard_overrides.json -> its entries."""
    return [Override(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


@dataclass(frozen=True)
class Reference:
    """What an answer to one page must keep, and the headers it must not bring back."""

    words: Counter[str]  # outside the formulas
    rows: tuple[str, ...]  # the page's printed lines, read by glyph id
    headers: tuple[str, ...] = ()

    @cached_property
    def row_numbers(self) -> list[list[str]]:
        """-> the numbers of each row, left to right."""
        return [numbers(row) for row in self.rows]

    @cached_property
    def numbers(self) -> Counter[str]:
        """-> how often each number occurs on the page."""
        return Counter(number for row in self.row_numbers for number in row)

    @cached_property
    def letters(self) -> Counter[str]:
        """-> how often each letter occurs on the page."""
        return sum((letters(row) for row in self.rows), Counter())


def page_blocks(content: bytes, page: int) -> list[dict]:
    """PDF bytes and a 1-based page number -> PyMuPDF's plain text blocks, with each span's font."""
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        # PyMuPDF's get_text returns str, dict or list by option; "dict" gives a dict.
        return cast(dict[str, Any], doc[page - 1].get_text("dict"))["blocks"]


def _prose(blocks: list[dict], repeated: set[str]) -> str:
    """A page's text blocks and its document's boilerplate -> the text outside the formulas.

    Left out are the repeated header and the page number: the line with the lowest baseline, if it
    is a bare number (a tall formula's box can reach below it). Spans are joined with spaces: "1-1"
    followed by a superscript "2" is not the number 12.
    """
    lines = []
    for line in (line for block in blocks for line in block.get("lines", [])):
        text = "".join(span["text"] for span in line["spans"]).strip()
        if text and normalise(text) not in repeated:
            baseline = max(span["origin"][1] for span in line["spans"])
            lines.append((baseline, text, line["spans"]))
    if lines:
        lowest = max(lines, key=lambda line: line[:2])
        if _BARE_NUMBER.fullmatch(lowest[1]):
            lines.remove(lowest)
    return "\n".join(
        " ".join(span["text"] for span in spans if not is_math_font(span["font"]))
        for _, _, spans in lines
    )


def _join(row: list[Character]) -> str:
    """The characters of one row -> its text, left to right.

    A space goes where there is a gap, or where the baseline moves, so that 1² is not 12.
    """
    text = ""
    before: Character | None = None
    for character in sorted(row, key=lambda c: c.x0):
        if before is not None:
            gap = character.x0 - before.x1 > WORD_GAP * character.size
            if gap or abs(character.baseline - before.baseline) > 0.5:
                text += " "
        text += character.text
        before = character
    return text


def page_rows(characters: list[Character], headers: Iterable[str] = ()) -> list[str]:
    """A page's characters and its document's headers -> its printed lines, top to bottom.

    Characters belong to one row while their baselines are at most ROW_TOLERANCE apart. The running
    header goes, and so does the last row if it is a bare number: the page number.
    """
    rows: list[list[Character]] = []
    for character in sorted(characters, key=lambda c: c.baseline):
        if rows and character.baseline - rows[-1][-1].baseline <= ROW_TOLERANCE:
            rows[-1].append(character)
        else:
            rows.append([character])

    def squeezed(text: str) -> str:
        return "".join(normalise(strip_markup(text)).split())

    repeated = {squeezed(header) for header in headers}
    texts = [text for text in map(_join, rows) if squeezed(text) not in repeated]
    if texts and _BARE_NUMBER.fullmatch(texts[-1]):
        texts.pop()
    return texts


def build_reference(
    blocks: list[dict],
    characters: list[Character],
    headers: tuple[str, ...] = (),
    overrides: Iterable[Override] = (),
) -> Reference:
    """A page's blocks and characters, its headers and overrides -> what an answer must keep.

    The words come from outside the formulas. The numbers and letters come from the whole page, as
    drawn: some formulas are set in the body font, and an answer may still give them as LaTeX.
    """
    prose = _prose(blocks, {normalise(strip_markup(header)) for header in headers})
    rows = page_rows(characters, headers)
    for override in overrides:
        found = [index for index, row in enumerate(rows) if override.pdf_text in row]
        if len(found) != 1 or rows[found[0]].count(override.pdf_text) != 1:
            raise GuardError(
                f"override for {override.document_id} p{override.page}: {override.pdf_text!r} "
                "must be on that page exactly once"
            )
        rows[found[0]] = rows[found[0]].replace(override.pdf_text, override.answer_text)
        prose = prose.replace(override.pdf_text, override.answer_text)
    return Reference(words(prose), tuple(rows), headers)


def page_reference(
    content: bytes, page: int, parsed: ParsedDocument, overrides: Iterable[Override] = ()
) -> Reference:
    """PDF bytes, a 1-based page number, its document, overrides -> what an answer must keep."""
    headers = tuple(pattern for pattern, _ in parsed.cleaning.patterns)
    here = [o for o in overrides if (o.document_id, o.page) == (parsed.document.document_id, page)]
    return build_reference(
        page_blocks(content, page), page_characters(content, page), headers, here
    )


# --- the verdict -----------------------------------------------------------------------------


def word_recall(text: str, reference: Counter[str]) -> float:
    """Text and reference words -> the share of the reference, repeats counted, found in text."""
    total = reference.total()
    return (words(text) & reference).total() / total if total else 1.0


def listed(counts: Counter[str]) -> str:
    """Counts -> "years ×6, 10 ×3", most first, at most ten."""
    shown = ", ".join(f"{token} ×{count}" for token, count in counts.most_common(10))
    return f"{shown}, …" if len(counts) > 10 else shown


def _in_order(left: list[str], right: list[str]) -> int:
    """Two lists -> the length of their longest common subsequence."""
    best = [0] * (len(right) + 1)
    for item in left:
        row = [0]
        for index, other in enumerate(right):
            row.append(best[index] + 1 if item == other else max(best[index + 1], row[-1]))
        best = row
    return best[-1]


def _shared(items: list[str], other: list[str]) -> list[str]:
    """Two lists -> the items of the first that the second has too, repeats counted."""
    left = Counter(other)
    kept = []
    for item in items:
        if left[item]:
            left[item] -= 1
            kept.append(item)
    return kept


def swaps(answer: str, reference: Reference) -> list[str]:
    """An answer and its page -> each printed row whose numbers come in another order there.

    Each row is compared with the answer line that shares the most numbers with it, so the reading
    order of columns or of whole paragraphs cannot cause a false alarm. The limit: two numbers
    printed on different rows are never compared.
    """
    lines = [found for found in map(numbers, answer.splitlines()) if len(found) > 1]
    moved = []
    for index, row in enumerate(reference.row_numbers, start=1):
        best_line: list[str] = []
        best = (1, 0)  # numbers shared, and how many of them are in order
        for line in lines:
            shared = (Counter(row) & Counter(line)).total()
            if shared >= max(best[0], 2):
                candidate = (shared, _in_order(row, line))
                if candidate > best:
                    best, best_line = candidate, line
        if best_line and best[1] < best[0]:
            printed, given = _shared(row, best_line), _shared(best_line, row)
            moved.append(f"row {index}: page {' '.join(printed)}, answer {' '.join(given)}")
    return moved


def rejection(output: str, stop_reason: str, reference: Reference) -> str | None:
    """A model's answer -> why it cannot be used, or None if it passes the guard.

    Words may differ a little (MIN_RECALL), because a parser joins and splits them. Numbers and
    letters must match the page exactly, capitals included: joining and splitting does not change
    them, and the right answers in the corpus have no other difference. Symbols and layout, such
    as what is above a fraction bar, are not checked.
    """
    if stop_reason != "end_turn":
        return f"the model stopped early ({stop_reason})"
    if not output.strip():
        return "the answer is empty"
    if "\ufffd" in output:
        return "the answer has U+FFFD"
    if damage(output):
        return "the answer still has damaged text"
    recall = word_recall(output, reference.words)
    if recall < MIN_RECALL:
        return f"word recall {recall:.3f} is below {MIN_RECALL}"
    found = Counter(numbers(output))
    if lost := reference.numbers - found:
        return f"numbers missing: {listed(lost)}"
    if added := found - reference.numbers:
        return f"numbers added: {listed(added)}"
    if moved := swaps(output, reference):
        return f"numbers out of order: {'; '.join(moved)}"
    given = letters(output)
    if given != reference.letters:
        lost, added = reference.letters - given, given - reference.letters
        return f"letters differ: missing {listed(lost) or 'none'}; added {listed(added) or 'none'}"
    return None

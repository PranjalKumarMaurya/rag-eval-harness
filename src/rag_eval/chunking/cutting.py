"""Cutting a stretch of text into atoms, and packing atoms into groups of a given size.

An atom is the smallest stretch a cut may not enter: a line (or a block of lines) with the blank
lines after it, a whole $$ block, or a sentence of a line too long to keep. A line that carries on
the sentence of the line before (which stops mid-sentence; this one starts in lower case) joins
its atom, even across blank lines or a page break. Atoms are given as (start, end) offsets of the
stream, and together they cover the stretch exactly.
"""

import re
from collections.abc import Sequence
from typing import Literal

from rag_eval.chunking.records import MAX_CHARS, MIN_CHARS, TARGET_CHARS
from rag_eval.chunking.text import (
    ends_sentence,
    heading,
    is_table_row,
    opens_math,
    paragraph_number,
    sentence_starts,
    split_lines,
    sub_marker,
)

Stretch = tuple[int, int]
_LEADING_MARKUP = re.compile(r"^(?:\s|[-*_]|<u>)+")


def carries_on(before: str, line: str) -> bool:
    """The last non-blank line and the next -> whether the next goes on with the same sentence."""
    if not before.strip() or ends_sentence(before) or is_table_row(before) or heading(before):
        return False
    if is_table_row(line) or sub_marker(line) or paragraph_number(line) or heading(line):
        return False
    return _LEADING_MARKUP.sub("", line)[:1].islower()


def atoms(text: str, start: int, end: int, by: Literal["line", "block"] = "line") -> list[Stretch]:
    """A stretch of `text` -> its atoms, by line or by block (lines up to a blank line).

    Blank lines belong to the atom before them; blank lines at the very start, to the first atom.
    A $$ block is never cut, whatever `by` says, nor a sentence that goes on to the next line.
    """
    found: list[list[int]] = []
    content = False  # whether the last atom has a line that is not blank
    in_math = False
    after_blank = False
    before = ""  # the last line that is not blank
    for line in split_lines(text[start:end], start):
        if in_math:
            found[-1][1] = line.end
            in_math = "$$" not in line.text
            continue
        opens = not line.blank and content and (by == "line" or after_blank)
        if found and not (opens and not carries_on(before, line.text)):
            found[-1][1] = line.end
            content = content or not line.blank
        else:
            found.append([line.start, line.end])
            content = not line.blank
        after_blank = line.blank
        before = line.text if not line.blank else before
        in_math = opens_math(line.text)
    return [(first, last) for first, last in found]


def sentences(text: str, stretch: Stretch) -> list[Stretch]:
    """An atom -> its sentences if it is text; a table row or $$ block stays whole."""
    first, last = stretch
    line = text[first:last]
    if is_table_row(line) or line.lstrip().startswith("$$"):
        return [stretch]
    cuts = [first + offset for offset in sentence_starts(line)]
    bounds = [first, *[cut for cut in cuts if first < cut < last], last]
    return list(zip(bounds, bounds[1:], strict=False))


def fine_atoms(text: str, start: int, end: int, maximum: int = MAX_CHARS) -> list[Stretch]:
    """A stretch -> its lines, each line longer than `maximum` cut into its sentences."""
    result: list[Stretch] = []
    for stretch in atoms(text, start, end, by="line"):
        result += sentences(text, stretch) if stretch[1] - stretch[0] > maximum else [stretch]
    return result


def pack(
    items: Sequence[Stretch],
    target: int = TARGET_CHARS,
    minimum: int = MIN_CHARS,
    maximum: int = MAX_CHARS,
) -> list[Stretch]:
    """Atoms, in order and touching -> groups of whole atoms.

    An atom joins the group before it while the group stays within `target`, or, if the group is
    still under `minimum`, within `maximum`. A last group under `minimum` joins the one before if
    together they stay within `maximum`. An atom longer than `maximum` is a group of its own.
    """
    groups: list[Stretch] = []
    for first, last in items:
        if groups:
            start, end = groups[-1]
            size = end - start + last - first
            if size <= target or (end - start < minimum and size <= maximum):
                groups[-1] = (start, last)
                continue
        groups.append((first, last))
    if len(groups) > 1:
        (start, end), (first, last) = groups[-2], groups[-1]
        if last - first < minimum and last - start <= maximum:
            groups[-2:] = [(start, last)]
    return groups

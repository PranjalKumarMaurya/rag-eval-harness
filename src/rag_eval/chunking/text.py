"""The parsed pages' Markdown, line by line: what each line is, and where sentences end.

Shared by the stream and every strategy. A line is classified from its own text only: a table row,
a heading (with its level), a numbered paragraph's first line, a sub-paragraph's marker, or text.
The patterns come from measuring the 37 directions (docs/results/m4-chunking.md, "Part 1").
"""

import re
from dataclasses import dataclass

# --- markup -----------------------------------------------------------------------------------

_HASHES = re.compile(r"^#+\s*")
_LIST_MARK = re.compile(r"^[-*•]\s+")
_MARKUP = re.compile(r"\*\*|</?u>|</?mark>|</?b>|</?i>")
_SUP = re.compile(r"<sup>.*?</sup>")
_WHITESPACE = re.compile(r"\s+")


def bare(line: str) -> str:
    """A Markdown line -> its words: no heading hashes, list mark, bold, underline or italics."""
    text = _LIST_MARK.sub("", _HASHES.sub("", line.strip()))
    return _MARKUP.sub("", text).strip(" _").strip()


def plain(text: str) -> str:
    """Markdown -> its words on one line: markup, <sup> markers and <br> gone, spaces collapsed."""
    text = _SUP.sub("", text.replace("<br>", " "))
    return _WHITESPACE.sub(" ", _MARKUP.sub("", text).replace("_", " ")).strip()


# --- lines ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    """One line of a text: where it starts, where the next line starts, and its characters."""

    start: int
    end: int  # the next line's start: this line's text and its newline
    text: str  # without the newline

    @property
    def blank(self) -> bool:
        """-> whether the line holds only spaces."""
        return not self.text.strip()


def split_lines(text: str, offset: int = 0) -> list[Line]:
    """A text -> its lines, each with its offsets (plus `offset`). The last may have no newline."""
    lines = []
    start = 0
    while start < len(text):
        stop = text.find("\n", start)
        end = len(text) if stop == -1 else stop + 1
        lines.append(Line(offset + start, offset + end, text[start : end if stop == -1 else stop]))
        start = end
    return lines


def is_table_row(line: str) -> bool:
    """Whether a line is a row of a Markdown table."""
    return line.lstrip().startswith("|")


def opens_math(line: str) -> bool:
    """Whether a line opens a $$ block that a later line closes (an odd number of $$ on it)."""
    stripped = line.strip()
    return stripped.startswith("$$") and stripped.count("$$") % 2 == 1


# --- numbered paragraphs and their sub-paragraphs ---------------------------------------------

# "20.", "121A.", "86.<sup>13</sup>"; "1.2" and "4.1.3" only before a capital or an opening mark.
_PARAGRAPH = re.compile(r"^(\d{1,3}[A-Z]{0,2})\.(?:<sup>[^<]{1,8}</sup>)?(?=\s|$)")
_DOTTED = re.compile(r"^(\d{1,3}(?:\.\d{1,3})+)\.?(?=\s+[A-Z(“\"‘])")
_ROMAN_LIST = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx"
ROMAN = frozenset(_ROMAN_LIST.split(" "))
_SUB_ITEM = re.compile(
    r"^( *)(?:[-*•]\s+)?(?:\*\*)?"
    r"(?:\((\d{1,3}[A-Z]?|[a-z]{1,2}|[ivx]{1,6})\)|([a-z]{1,2}|[ivx]{1,6})\)(?=\s))"
)


def paragraph_number(line: str) -> str | None:
    """A line -> its paragraph number if it starts a numbered paragraph, else None.

    Only a line that is not indented counts: "20.", "- 63C.", "## **4. National treatment**",
    "1.2 Regulator …". An indented "1." is an item of a list inside a paragraph.
    """
    if line[:1] == " " or is_table_row(line):
        return None
    text = bare(line)
    match = _PARAGRAPH.match(text) or _DOTTED.match(text)
    return match[1] if match else None


@dataclass(frozen=True)
class Marker:
    """A sub-paragraph's marker: its indentation, its label and the label's kind."""

    indent: int
    label: str
    kind: str  # "number", "letter" or "roman"; a single i, v or x is settled by its neighbours


def sub_marker(line: str) -> Marker | None:
    """A line -> the sub-paragraph marker it starts with, "(1)", "- (a)", "   - (iv)", "b)" …"""
    match = _SUB_ITEM.match(line)
    if not match:
        return None
    label = match[2] or match[3]
    if label[0].isdigit():
        kind = "number"
    elif label in ROMAN:
        kind = "roman"
    else:
        kind = "letter"
    return Marker(len(match[1]), label, kind)


# --- headings ---------------------------------------------------------------------------------

_LEVEL_ONE = re.compile(r"^(chapter|annex(?:ure)?|appendix|schedule|part)\b", re.I)
_RANKS = {"annex": 1, "appendix": 1, "schedule": 1, "part": 2, "chapter": 3}
_LETTERED = re.compile(r"^[A-Z]\.((?:\d{1,2}\.?)*)(?=\s|$|<sup>|\[)")
_ROMAN_HEADING = re.compile(r"^[IVX]{1,5}\.\s")
HEADING_NAME_CHARS = 100  # a longer name is cut, in the path and the context
HEADING_CHARS = 150  # a longer line is text, not a heading


@dataclass(frozen=True)
class HeadingLine:
    """A heading: its level by label (None if it has no label) and its name."""

    level: int | None
    name: str


def heading(line: str) -> HeadingLine | None:
    """A line -> the heading it is, or None.

    A "#" line is a heading unless it is a paragraph's or a sub-paragraph's first line, starts in
    lower case, or is a long sentence. A bold line without "#" is a heading only with a chapter or
    annex label ("**Annex I**"). The level comes from the label, never from the number of "#":
    1 for Annex, Appendix and Schedule; 2 for Part; 3 for Chapter; 4 for "A." or "IV."; 5 for
    "A.1"; 6 for "A.1.4", and so on. So a Part can hold Chapters (rbi-13151) and an Annex can
    hold Parts (rbi-13147). An unlabelled heading gets its level from the outline (outline.py).
    """
    stripped = line.strip()
    text = bare(stripped)
    if not text or line[:1] == " ":
        return None
    if not stripped.startswith("#") and not (
        stripped.startswith("**")
        and stripped.endswith("**")
        and len(text) <= HEADING_CHARS
        and _LEVEL_ONE.match(text)
    ):
        return None
    if paragraph_number(stripped) or sub_marker(text) or text[0].islower():
        return None
    if len(text) > HEADING_CHARS or (len(text) > 100 and text.endswith(".")):
        return None
    name = plain(text)
    if len(name) > HEADING_NAME_CHARS:
        name = name[: HEADING_NAME_CHARS - 1].rstrip() + "…"
    if match := _LEVEL_ONE.match(text):
        word = match[1].lower()
        return HeadingLine(_RANKS["annex" if word.startswith("annex") else word], name)
    if match := _LETTERED.match(text):
        return HeadingLine(4 + len([part for part in match[1].split(".") if part]), name)
    if _ROMAN_HEADING.match(text):
        return HeadingLine(4, name)
    return HeadingLine(None, name)


# --- sentences --------------------------------------------------------------------------------

# Words whose full stop does not end a sentence (lower case, without the final dot).
_ABBREVIATION_LIST = (
    "rs re no nos viz i.e e.g etc sr mr mrs ms dr ltd pvt co govt dept vs w.e.f p.a cf para "
    "paras sl art st u/s fig approx min max"
)
ABBREVIATIONS = frozenset(_ABBREVIATION_LIST.split(" "))
_SENTENCE_END = re.compile(r"[.?!][\"”’')\]]*(\s+)(?=[\"“‘(\[]?[A-Z0-9₹])")
_TERMINAL = frozenset(".:;?!")
_CLOSERS = "\"”’')]"
_TRAILING_MARKUP = re.compile(r"(?:\*\*|</u>|</mark>|<br>|_|\s)+$")


def sentence_starts(text: str) -> list[int]:
    """A text -> where each sentence after the first starts.

    A sentence ends at ".", "?" or "!" (and any closing quote or bracket) before a space and a
    capital, a digit or "₹" — unless the word before the stop is an abbreviation (Rs., No., viz.,
    i.e., e.g. …) or a single capital letter (an initial, or a label like "A.").
    """
    starts = []
    for match in _SENTENCE_END.finditer(text):
        before = text[: match.start()].rsplit(None, 1)[-1] if text[: match.start()].strip() else ""
        word = before.lstrip('("“‘[').lower()
        if word in ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
            continue
        starts.append(match.end())
    return starts


def ends_sentence(line: str) -> bool:
    """Whether a line's last words end a sentence or a clause (., :, ;, ? or !, maybe in quotes)."""
    return _TRAILING_MARKUP.sub("", line).rstrip(_CLOSERS)[-1:] in _TERMINAL

"""The default strategy: one unit per numbered paragraph, read from the directions' own structure.

First pass, the pieces the text is made of:

- a numbered paragraph ("20.", "121A.") with its sub-paragraphs, Explanations and provisos;
- a table (rows that run on across a page break are one table);
- a page's footnotes, and a contents page, each a piece of its own;
- text outside numbered paragraphs (front matter, introductions, annexes), grouped by size.

Headings open the piece after them; they are never a piece alone. A table or a footnote inside a
paragraph is a child of the paragraph, and the paragraph's text after it is a new piece with the
same number.

Second pass, the sizes. A paragraph up to MAX_CHARS stays whole, however short. A longer one is
cut into its lead and its sub-paragraphs (nesting comes from indentation), each sub-paragraph still
too long into its own sub-paragraphs, and what is still too long at sentence ends, near
TARGET_CHARS. A table too long is cut between rows, its header rows repeated at the top of each
part.
"""

import re
from dataclasses import dataclass, replace

from rag_eval.chunking.cutting import atoms, fine_atoms, pack
from rag_eval.chunking.records import MAX_CHARS, MIN_CHARS, TARGET_CHARS, Kind, Piece, StrategyName
from rag_eval.chunking.stream import Segment, Stream
from rag_eval.chunking.text import (
    Marker,
    heading,
    is_table_row,
    opens_math,
    paragraph_number,
    split_lines,
    sub_marker,
)

_RULE_ROW = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")


@dataclass(frozen=True)
class Structure:
    """Numbered paragraphs, tables, footnotes and contents pages; sizes kept within MAX_CHARS."""

    name: StrategyName = "structure"
    links_references: bool = True

    def cut(self, stream: Stream) -> list[Piece]:
        """A stream -> its pieces."""
        pieces: list[Piece] = []
        first: dict[int, int] = {}  # index in the first pass -> index of its first piece
        for index, piece in enumerate(first_pass(stream)):
            if piece.owner is not None:
                piece = replace(piece, owner=first[piece.owner])
            first[index] = len(pieces)
            pieces += _offset(fit(stream.text, piece), len(pieces))
        return pieces


def first_pass(stream: Stream) -> list[Piece]:
    """A stream -> its pieces before any is cut for size, tiling the stream."""
    builder = _Builder()
    in_math = False
    for line in split_lines(stream.text):
        segment = stream.segment_at(line.start)
        if segment is not None and segment.kind != "body":
            builder.segment(segment, line.start)
            continue
        if line.blank:
            continue
        if in_math:
            in_math = "$$" not in line.text
            continue
        builder.line(line.text, line.start)
        in_math = opens_math(line.text)
    return builder.finish(len(stream.text))


class _Builder:
    """The first pass's state: the open piece, the headings before it, the paragraph it is in."""

    def __init__(self) -> None:
        self.pieces: list[Piece] = []
        self.open: Piece | None = None
        self.open_segment: Segment | None = None
        self.heads: int | None = None  # where the headings waiting for the next piece start
        self.para = ""  # the numbered paragraph the text is in
        self.para_index: int | None = None  # the index of its first piece

    def close(self, at: int) -> None:
        if self.open is not None:
            self.open.end = at
            self.pieces.append(self.open)
            self.open, self.open_segment = None, None

    def start(
        self,
        kind: Kind,
        at: int,
        anchor: int,
        paras: tuple[str, ...] = (),
        owner: int | None = None,
    ) -> None:
        self.open = Piece(at, -1, kind, paras, anchor, owner)

    def flush_heads(self, at: int) -> None:
        """Headings with nothing after them before a footnote or contents page: a text piece."""
        if self.heads is not None:
            self.start("text", self.heads, self.heads)
            self.close(at)
            self.heads = None

    def segment(self, segment: Segment, at: int) -> None:
        if self.open_segment is segment:
            return
        self.flush_heads(at)
        self.close(at)
        if segment.kind == "footnote":
            self.start("footnote", at, at, (), self.para_index)
        else:
            self.start("contents", at, at)
            self.para, self.para_index = "", None
        self.open_segment = segment

    def line(self, text: str, at: int) -> None:
        if heading(text):
            if self.heads is None:
                self.close(at)
                self.heads = at
            self.para, self.para_index = "", None
            return
        begin = self.heads if self.heads is not None else at
        number = paragraph_number(text)
        open_kind = self.open.kind if self.open else None
        if is_table_row(text):
            if not (open_kind == "table" and self.heads is None):
                self.close(begin)
                self.start("table", begin, at, (self.para,) if self.para else (), self.para_index)
        elif number:
            self.close(begin)
            self.para, self.para_index = number, len(self.pieces)
            self.start("paragraph", begin, at, (number,))
        elif not (open_kind in ("paragraph", "text") and self.heads is None):
            self.close(begin)
            if self.para and self.heads is None:
                self.start("paragraph", begin, at, (self.para,), self.para_index)
            else:
                self.para, self.para_index = "", None
                self.start("text", begin, at)
        self.heads = None

    def finish(self, end: int) -> list[Piece]:
        if self.heads is not None:
            self.close(self.heads)
            self.start("text", self.heads, self.heads)
            self.heads = None
        self.close(end)
        if not self.pieces and end:  # nothing but blank lines: one text piece
            return [Piece(0, end, "text")]
        if self.pieces:
            self.pieces[0].start = 0
        return self.pieces


def _offset(pieces: list[Piece], base: int) -> list[Piece]:
    """Pieces whose owners count from 0 within them -> owners counted from `base`.

    The first piece keeps the owner it came with, which is already an index of the whole list.
    """
    return [
        piece if index == 0 or piece.owner is None else replace(piece, owner=piece.owner + base)
        for index, piece in enumerate(pieces)
    ]


def fit(text: str, piece: Piece) -> list[Piece]:
    """A first-pass piece -> one or more pieces within MAX_CHARS where they can be.

    Owners of the pieces after the first count from 0 within the result.
    """
    size = piece.end - piece.start
    if piece.kind == "text":
        groups = pack(fine_atoms(text, piece.start, piece.end))
        return [
            replace(piece, start=first, end=last, anchor=piece.anchor if i == 0 else first)
            for i, (first, last) in enumerate(groups)
        ]
    if size <= MAX_CHARS:
        return [piece]
    if piece.kind == "table":
        return split_table(text, piece)
    if piece.kind == "paragraph":
        label = piece.paras[0] if piece.paras else ""
        return split_items(text, piece, label, None)
    return _leaf(text, piece)


def _leaf(text: str, piece: Piece) -> list[Piece]:
    """A piece with no structure left to follow -> its lines and sentences, packed.

    The first part keeps the piece's owner; the others belong to the first.
    """
    groups = pack(fine_atoms(text, piece.start, piece.end), TARGET_CHARS, MIN_CHARS, MAX_CHARS)
    return [
        replace(
            piece,
            start=first,
            end=last,
            anchor=piece.anchor if i == 0 else first,
            owner=piece.owner if i == 0 else 0,
        )
        for i, (first, last) in enumerate(groups)
    ]


def _settle(markers: list[tuple[int, Marker]]) -> list[tuple[int, Marker]]:
    """Markers in order -> the same, with (i), (v), (x) read as letters after (h), (u), (w)."""
    last_letter: dict[int, str] = {}
    settled = []
    for line_index, marker in markers:
        if (
            marker.kind == "roman"
            and len(marker.label) == 1
            and last_letter.get(marker.indent) == chr(ord(marker.label) - 1)
        ):
            marker = Marker(marker.indent, marker.label, "letter")
        if marker.kind == "letter":
            last_letter[marker.indent] = marker.label
        settled.append((line_index, marker))
    return settled


def split_items(text: str, piece: Piece, label: str, own: Marker | None) -> list[Piece]:
    """A paragraph or sub-paragraph over MAX_CHARS -> its lead and its sub-paragraphs.

    The sub-paragraphs are the first marker after the piece's first line that is indented more than
    `own`, or as much but of another kind, and every later marker at that indentation and kind.
    Each one still over MAX_CHARS is split the same way; one with no sub-paragraphs is cut at its
    lines and sentences. The lead keeps the piece's kind and owner; the sub-paragraphs belong to it.
    """
    lines = split_lines(text[piece.start : piece.end], piece.start)
    found = [
        (i, marker) for i, line in enumerate(lines) if i > 0 and (marker := sub_marker(line.text))
    ]
    found = [
        (i, marker)
        for i, marker in _settle(found)
        if own is None
        or marker.indent > own.indent
        or (marker.indent == own.indent and marker.kind != own.kind)
    ]
    if not found:
        return _leaf(text, piece)
    level = (found[0][1].indent, found[0][1].kind)
    items = [(i, marker) for i, marker in found if (marker.indent, marker.kind) == level]
    starts = [lines[i].start for i, _ in items]
    lead = replace(piece, end=starts[0])
    result = _leaf(text, lead) if lead.end - lead.start > MAX_CHARS else [lead]
    for number, ((_, marker), begin) in enumerate(zip(items, starts, strict=True)):
        end = starts[number + 1] if number + 1 < len(starts) else piece.end
        child_label = f"{label}({marker.label})"
        child = Piece(begin, end, "subparagraph", (child_label,), begin, 0)
        parts = (
            split_items(text, child, child_label, marker) if end - begin > MAX_CHARS else [child]
        )
        base = len(result)
        result += [
            part if i == 0 or part.owner is None else replace(part, owner=part.owner + base)
            for i, part in enumerate(parts)
        ]
    return result


def split_table(text: str, piece: Piece) -> list[Piece]:
    """A table over MAX_CHARS -> parts of whole rows near TARGET_CHARS, each after the first
    starting with a copy of the header rows (the rows up to the |---| rule, or the first row)."""
    lines = split_lines(text[piece.start : piece.end], piece.start)
    rows = [i for i, line in enumerate(lines) if is_table_row(line.text)]
    if not rows:
        return _leaf(text, piece)
    rule = next((i for i in rows[:4] if _RULE_ROW.match(lines[i].text)), rows[0])
    # The header rows only: a page break between them leaves a blank line not worth copying.
    header = "".join(lines[i].text + "\n" for i in rows if i <= rule)
    body_start = lines[rule].end
    if body_start >= piece.end:
        return [piece]
    parts = [[piece.start, body_start]]
    for first, last in atoms(text, body_start, piece.end, by="line"):
        start, end = parts[-1]
        size = end - start + (len(header) if len(parts) > 1 else 0)
        if size + last - first <= TARGET_CHARS or end == body_start:
            parts[-1][1] = last
        else:
            parts.append([first, last])
    return [
        replace(
            piece,
            start=first,
            end=last,
            anchor=piece.anchor if i == 0 else first,
            owner=piece.owner if i == 0 else 0,
            copied="" if i == 0 else header,
        )
        for i, (first, last) in enumerate(parts)
    ]

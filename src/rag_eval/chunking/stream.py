"""One document's pages as one text, the input of every chunking strategy.

The pages are joined in order with SEPARATOR between them, so a paragraph can run on across a
page break. Two things are moved or marked on the way:

- A page's footnotes (its trailing "> 13 Replaced …" or "7 A currency …" lines) are a segment of
  their own. If the page's text runs on into the next page, in the middle of a sentence or of a
  table, they move to just after the end of that paragraph or table, so they never land inside it.
- A contents page is one segment, marked as such.

Every character of the stream is a page's character or a SEPARATOR. `spans` maps any stretch of
the stream back to (page, start, end) in the pages' own text, so nothing is lost or invented.
"""

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

from pydantic import BaseModel, ConfigDict

from rag_eval.chunking.text import (
    ends_sentence,
    heading,
    is_table_row,
    opens_math,
    paragraph_number,
    split_lines,
)
from rag_eval.golden import page_kind
from rag_eval.parsing import PageRecord

SEPARATOR = "\n"
SegmentKind = Literal["body", "footnote", "contents"]

# A footnote line: a blockquote, or a bare number (no "." after it, so not "121A.") and its text.
FOOTNOTE_LINE = re.compile(
    r"^(?:>.*|(?:- )?_?\d{1,3}(?![A-Z]{0,2}\.)(?![\d.)/,%:-])_?(?:\s+|(?=[A-Z]))\S.*)$"
)


@dataclass(frozen=True)
class Segment:
    """A stretch of one page's text, placed in the stream at `at`."""

    page: int
    start: int  # in the page's text
    end: int
    at: int  # in the stream
    kind: SegmentKind

    @property
    def stop(self) -> int:
        """-> where the segment ends in the stream."""
        return self.at + self.end - self.start


class Span(BaseModel):
    """A stretch of one page's text: page number, start, end (fields = JSON keys)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page: int
    start: int
    end: int


@dataclass(frozen=True)
class Stream:
    """One document's text, the segments it is made of, and each page's length."""

    doc_id: str
    title: str
    citation_url: str
    text: str
    segments: tuple[Segment, ...]
    page_chars: tuple[tuple[int, int], ...]  # (page, characters) for every page, in order

    def spans(self, start: int, end: int) -> list[Span]:
        """A stretch of the stream -> the stretches of pages it holds, in stream order.

        The separators between segments belong to no page. Two stretches of one page that meet
        are one span.
        """
        spans: list[Span] = []
        for segment in self.segments:
            low, high = max(start, segment.at), min(end, segment.stop)
            if low >= high:
                continue
            page, low, high = (
                segment.page,
                segment.start + low - segment.at,
                segment.start + high - segment.at,
            )
            if spans and spans[-1].page == page and spans[-1].end == low:
                spans[-1] = Span(page=page, start=spans[-1].start, end=high)
            else:
                spans.append(Span(page=page, start=low, end=high))
        return spans

    @cached_property
    def _starts(self) -> list[int]:
        return [segment.at for segment in self.segments]

    def segment_at(self, offset: int) -> Segment | None:
        """A stream offset -> the segment it is in; None on a separator."""
        index = bisect_right(self._starts, offset) - 1
        if index >= 0 and offset < self.segments[index].stop:
            return self.segments[index]
        return None

    def kind_at(self, offset: int) -> SegmentKind | None:
        """A stream offset -> the kind of segment it is in; None on a separator."""
        segment = self.segment_at(offset)
        return segment.kind if segment else None


def footnote_start(text: str) -> int:
    """A page's text -> where its trailing footnote block starts; len(text) if it has none.

    The block is the run of footnote lines (and blank lines) at the end of the page. A page made
    only of such lines has no footnote block: it is body text.
    """
    lines = split_lines(text)
    index = len(lines)
    while index > 0 and (
        lines[index - 1].blank or FOOTNOTE_LINE.match(lines[index - 1].text.strip())
    ):
        index -= 1
    while index < len(lines) and lines[index].blank:
        index += 1
    if index == len(lines) or not any(not line.blank for line in lines[:index]):
        return len(text)
    return lines[index].start


def _last_line(text: str) -> str:
    lines = [line.text.strip() for line in split_lines(text) if not line.blank]
    return lines[-1] if lines else ""


def _first_line(text: str) -> str:
    lines = [line.text for line in split_lines(text) if not line.blank]
    return lines[0] if lines else ""


def runs_on(body: str, next_body: str) -> bool:
    """A page's text before its footnotes, and the next page's -> whether one runs into the other.

    A table runs on if the page ends with a row and the next begins with one. Text runs on if the
    last line is not a heading and does not end a sentence, and the next page does not begin with
    a heading, a table or a numbered paragraph.
    """
    last, first = _last_line(body), _first_line(next_body)
    if not last or not first:
        return False
    if is_table_row(last):
        return is_table_row(first)
    if heading(last) or last.startswith("$$") or ends_sentence(last):
        return False
    return not (heading(first) or is_table_row(first) or paragraph_number(first))


def ends_in_math(text: str, in_math: bool = False) -> bool:
    """A page's text, and whether it starts inside a $$ block -> whether it ends inside one."""
    for line in split_lines(text):
        in_math = "$$" not in line.text if in_math else opens_math(line.text)
    return in_math


def first_block_end(body: str, in_math: bool = False) -> int | None:
    """A page's text, and whether it starts inside a $$ block -> the start of the line after its
    first block; None if it is one block.

    The first block is the first table (its rows), or the text up to the first blank line that
    is not inside a $$ block (one the page opens, or one the page before left open).
    """
    lines = split_lines(body)
    index = (
        0 if in_math else next((i for i, line in enumerate(lines) if not line.blank), len(lines))
    )
    if index == len(lines):
        return None
    if not in_math and is_table_row(lines[index].text):
        while index < len(lines) and is_table_row(lines[index].text):
            index += 1
    else:
        while index < len(lines) and (in_math or not lines[index].blank):
            text = lines[index].text
            in_math = "$$" not in text if in_math else opens_math(text)
            index += 1
        if in_math:
            return None
    while index < len(lines) and lines[index].blank:
        index += 1
    return lines[index].start if index < len(lines) else None


def build_stream(records: Sequence[PageRecord]) -> Stream:
    """One document's page records, in page order -> its stream."""
    if not records:
        raise ValueError("a document needs at least one page")
    pieces: list[tuple[int, int, int, SegmentKind]] = []  # (page, start, end, kind), stream order
    pending: list[tuple[int, int, int, SegmentKind]] = []  # footnotes waiting for a block's end
    bodies = [
        record.text[: footnote_start(record.text)] if page_kind(record) != "contents" else ""
        for record in records
    ]
    in_math = False  # whether the text so far ends inside a $$ block
    for index, record in enumerate(records):
        page, text = record.page, record.text
        if page_kind(record) == "contents":
            pieces += pending + [(page, 0, len(text), "contents")]
            pending = []
            continue
        body = bodies[index]
        following = bodies[index + 1] if index + 1 < len(records) else ""
        math_before, in_math = in_math, ends_in_math(body, in_math)
        continues = in_math or runs_on(body, following)
        if pending:
            close = first_block_end(body, math_before)
            if close is not None:
                pieces += [(page, 0, close, "body"), *pending, (page, close, len(body), "body")]
                pending = []
            elif continues:
                pieces.append((page, 0, len(body), "body"))
            else:
                pieces += [(page, 0, len(body), "body"), *pending]
                pending = []
        else:
            pieces.append((page, 0, len(body), "body"))
        if len(body) < len(text):
            note = (page, len(body), len(text), "footnote")
            if continues:
                pending.append(note)
            else:
                pieces.append(note)
    pieces += pending
    texts = {record.page: record.text for record in records}
    segments, parts, at = [], [], 0
    for page, start, end, kind in pieces:
        if start == end:
            continue
        if parts:
            parts.append(SEPARATOR)
            at += len(SEPARATOR)
        segments.append(Segment(page, start, end, at, kind))
        parts.append(texts[page][start:end])
        at += end - start
    first = records[0]
    return Stream(
        doc_id=first.document_id,
        title=first.title,
        citation_url=first.citation_url,
        text="".join(parts),
        segments=tuple(segments),
        page_chars=tuple((record.page, len(record.text)) for record in records),
    )

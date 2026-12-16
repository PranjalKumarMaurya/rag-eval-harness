"""What every chunking strategy produces: units to search, sections to read, and their links.

A strategy only decides where units start and end (a list of Piece). Everything else is the same
for all strategies and is done here: ids, page spans, text, size, hash, context, prev / next,
parent sections and children. So the records of two strategies can be compared field by field.
"""

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from rag_eval.chunking.outline import Heading, outline
from rag_eval.chunking.stream import Span, Stream
from rag_eval.chunking.text import is_table_row, paragraph_number, split_lines

Kind = Literal["paragraph", "subparagraph", "table", "footnote", "contents", "text"]
StrategyName = Literal["structure", "recursive", "fixed"]

# Sizes in characters, from the Part 1 measurements (docs/results/m4-chunking.md).
MAX_CHARS = 3_000  # 97% of numbered paragraphs fit whole
TARGET_CHARS = 1_800  # where grouped text and cut pieces aim
MIN_CHARS = (
    300  # grouped text is at least this long where there is that much; paragraphs need not be
)
SECTION_CHARS = 8_000  # a section longer than this is split, at unit boundaries; 97% fit whole
CONTENTS = "Contents"  # the section name of a document's contents pages


@dataclass
class Piece:
    """A strategy's cut: a stretch of the stream that becomes one unit.

    `anchor` is where the unit's own content starts (after the headings that open it); its
    section is the one open there. `owner` is the index of the piece this one belongs to, such as
    a sub-paragraph's paragraph: it becomes a `children` link. `copied` is text repeated from an
    earlier unit at the start of this one: a table's header rows.
    """

    start: int
    end: int
    kind: Kind
    paras: tuple[str, ...] = ()
    anchor: int | None = None
    owner: int | None = None
    copied: str = ""


class Strategy(Protocol):
    """A way to cut a stream into pieces. Every piece is a unit; together they tile the stream."""

    @property
    def name(self) -> StrategyName:
        """-> the strategy's name, as `--strategy` takes it."""
        ...

    @property
    def links_references(self) -> bool:
        """-> whether its units' references are found and linked (refs, refs_unresolved …)."""
        ...

    def cut(self, stream: Stream) -> list[Piece]:
        """A document's stream -> its pieces, in order, from 0 to the end of the stream."""
        ...


class Unit(BaseModel):
    """One unit, the thing a search finds (fields = JSON keys, in this order).

    `text` is the stream's text from the unit's start to its end, after `copied_chars` characters
    repeated from an earlier unit (a table's header). `spans` say which pages that text comes from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    unit_id: str  # "<doc_id>:0001"
    strategy: StrategyName
    doc_id: str
    title: str
    citation_url: str
    kind: Kind
    page_start: int
    page_end: int
    spans: tuple[Span, ...]
    section_path: tuple[str, ...]
    para_numbers: tuple[str, ...]
    context: str  # "title > chapter > section > para N"
    text: str
    copied_chars: int
    chars: int
    est_tokens: int  # chars / 4, rounded up
    sha256: str
    prev: str | None
    next: str | None
    parent: str  # its section's id
    children: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()  # unit and section ids it refers to, in this or another document
    refs_unresolved: tuple[str, ...] = ()  # references found but not linked, as written
    refs_documents: tuple[str, ...] = ()  # other directions named by title only: not an edge


class Section(BaseModel):
    """One section, the thing a model reads: the units under one heading (fields = JSON keys)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    section_id: str  # "<doc_id>:s001"
    strategy: StrategyName
    doc_id: str
    title: str
    citation_url: str
    section_path: tuple[str, ...]
    context: str  # "title > chapter > section"
    part: int  # a section over SECTION_CHARS is split: part 1 of `parts`, 2 of `parts` …
    parts: int
    unit_ids: tuple[str, ...]
    page_start: int
    page_end: int
    text: str
    chars: int
    est_tokens: int
    sha256: str
    prev: str | None
    next: str | None


def sha256(text: str) -> str:
    """Text -> the SHA-256 of its UTF-8 bytes, in hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def est_tokens(chars: int) -> int:
    """Characters -> a rough token count: one token per four characters, rounded up."""
    return -(-chars // 4)


def context(title: str, path: Sequence[str], paras: Sequence[str] = ()) -> str:
    """A title, a heading path and paragraph numbers -> "title > chapter > section > para N"."""
    parts = [title, *path]
    if len(paras) == 1:
        parts.append(f"para {paras[0]}")
    elif paras:
        parts.append(f"paras {paras[0]} to {paras[-1]}")
    return " > ".join(parts)


def default_kind(stream: Stream, start: int, end: int) -> Kind:
    """A stretch of the stream -> its kind when no strategy said: contents or footnote if it lies
    in such segments only, table if all its lines are table rows, else text."""
    kinds = {
        segment.kind for segment in stream.segments if segment.at < end and segment.stop > start
    }
    if kinds == {"contents"}:
        return "contents"
    if kinds == {"footnote"}:
        return "footnote"
    lines = [line.text for line in split_lines(stream.text[start:end]) if not line.blank]
    if lines and all(is_table_row(line) for line in lines):
        return "table"
    return "text"


def paragraphs_in(text: str) -> tuple[str, ...]:
    """A stretch of text -> the numbers of the paragraphs whose first line is in it."""
    numbers = (paragraph_number(line.text) for line in split_lines(text))
    return tuple(number for number in numbers if number)


def check_tiling(stream: Stream, pieces: Sequence[Piece]) -> None:
    """Raise ValueError unless the pieces cover the stream from start to end, in order, once."""
    position = 0
    for index, piece in enumerate(pieces):
        if piece.start != position or piece.end <= piece.start:
            raise ValueError(
                f"{stream.doc_id}: piece {index} is {piece.start}-{piece.end}, "
                f"expected to start at {position}"
            )
        position = piece.end
    if position != len(stream.text):
        raise ValueError(f"{stream.doc_id}: the pieces end at {position} of {len(stream.text)}")


def _section_key(piece: Piece, path: tuple[Heading, ...]) -> tuple[str, int]:
    if piece.kind == "contents":
        return ("contents", 0)
    return ("heading", path[-1].at) if path else ("start", 0)


def build_document(
    stream: Stream, pieces: Sequence[Piece], strategy: StrategyName
) -> tuple[list[Unit], list[Section]]:
    """A stream and a strategy's pieces -> the document's units and sections, linked."""
    check_tiling(stream, pieces)
    headings = outline(stream)
    paths = [
        headings.path_at(piece.start if piece.anchor is None else piece.anchor) for piece in pieces
    ]
    names = [
        (CONTENTS,) if piece.kind == "contents" else tuple(item.name for item in path)
        for piece, path in zip(pieces, paths, strict=True)
    ]
    # Sections: consecutive pieces under the same heading, split before SECTION_CHARS is passed.
    groups: list[list[int]] = []
    keys: list[tuple[str, int]] = []
    sizes: list[int] = []
    for index, (piece, path) in enumerate(zip(pieces, paths, strict=True)):
        key = _section_key(piece, path)
        size = len(piece.copied) + piece.end - piece.start
        if groups and keys[-1] == key and sizes[-1] + size <= SECTION_CHARS:
            groups[-1].append(index)
            sizes[-1] += size
        else:
            groups.append([index])
            keys.append(key)
            sizes.append(size)
    parts: dict[tuple[str, int], int] = defaultdict(int)
    for key in keys:
        parts[key] += 1
    section_ids = [f"{stream.doc_id}:s{number:03d}" for number in range(1, len(groups) + 1)]
    section_of = {
        index: section_ids[number] for number, group in enumerate(groups) for index in group
    }

    unit_ids = [f"{stream.doc_id}:{number:04d}" for number in range(1, len(pieces) + 1)]
    children: dict[int, list[str]] = defaultdict(list)
    for index, piece in enumerate(pieces):
        if piece.owner is not None:
            children[piece.owner].append(unit_ids[index])
    units = []
    for index, piece in enumerate(pieces):
        text = piece.copied + stream.text[piece.start : piece.end]
        spans = stream.spans(piece.start, piece.end)
        if not spans:
            raise ValueError(f"{unit_ids[index]} holds no page text")
        units.append(
            Unit(
                unit_id=unit_ids[index],
                strategy=strategy,
                doc_id=stream.doc_id,
                title=stream.title,
                citation_url=stream.citation_url,
                kind=piece.kind,
                page_start=min(span.page for span in spans),
                page_end=max(span.page for span in spans),
                spans=tuple(spans),
                section_path=names[index],
                para_numbers=piece.paras,
                context=context(stream.title, names[index], piece.paras),
                text=text,
                copied_chars=len(piece.copied),
                chars=len(text),
                est_tokens=est_tokens(len(text)),
                sha256=sha256(text),
                prev=unit_ids[index - 1] if index else None,
                next=unit_ids[index + 1] if index + 1 < len(pieces) else None,
                parent=section_of[index],
                children=tuple(children[index]),
            )
        )
    seen: dict[tuple[str, int], int] = defaultdict(int)
    sections = []
    for number, (group, key) in enumerate(zip(groups, keys, strict=True)):
        seen[key] += 1
        members = [units[index] for index in group]
        text = "".join(unit.text for unit in members)
        path = names[group[0]]
        sections.append(
            Section(
                section_id=section_ids[number],
                strategy=strategy,
                doc_id=stream.doc_id,
                title=stream.title,
                citation_url=stream.citation_url,
                section_path=path,
                context=context(stream.title, path),
                part=seen[key],
                parts=parts[key],
                unit_ids=tuple(unit.unit_id for unit in members),
                page_start=min(unit.page_start for unit in members),
                page_end=max(unit.page_end for unit in members),
                text=text,
                chars=len(text),
                est_tokens=est_tokens(len(text)),
                sha256=sha256(text),
                prev=section_ids[number - 1] if number else None,
                next=section_ids[number + 1] if number + 1 < len(groups) else None,
            )
        )
    return units, sections


@dataclass
class Lossless:
    """What the lossless check found for one document."""

    doc_id: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """-> whether nothing was lost, added or misplaced."""
        return not self.problems


def check_lossless(stream: Stream, units: Sequence[Unit]) -> Lossless:
    """A document's stream and units -> whether the units are its text exactly.

    Three checks: the units' text (without copied headers), joined in order, is the stream; each
    unit's spans are the pages its stretch of the stream comes from; and every character of every
    page is in exactly one span.
    """
    result = Lossless(stream.doc_id)
    joined = "".join(unit.text[unit.copied_chars :] for unit in units)
    if joined != stream.text:
        result.problems.append("the units, joined, are not the stream")
    position = 0
    covered: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for unit in units:
        length = len(unit.text) - unit.copied_chars
        if list(unit.spans) != stream.spans(position, position + length):
            result.problems.append(f"{unit.unit_id}: its spans are not where its text comes from")
        position += length
        for span in unit.spans:
            covered[span.page].append((span.start, span.end))
    for page, chars in stream.page_chars:
        end = 0
        for start, stop in sorted(covered[page]):
            if start != end:
                result.problems.append(
                    f"page {page}: characters {min(start, end)}-{max(start, end)} "
                    "are in no unit or in two"
                )
            end = max(end, stop)
        if end != chars:
            result.problems.append(f"page {page}: characters {end}-{chars} are in no unit")
    return result

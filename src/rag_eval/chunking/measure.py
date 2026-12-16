"""How well a strategy's chunks keep the documents whole and the golden quotes together.

Everything here reads units, sections, streams, the parsed pages and the golden set, and
returns numbers and ids, never RBI text, so the results page can be committed.

- quote containment: does one unit (and one section) hold each golden quote whole, on its page?
- dilution: the quote's length over the length of the unit that holds it;
- losslessness per document, integrity (rows, $$ blocks, citation fields), sizes, kinds;
- references (structure only) by kind and outcome;
- for each multi question, the shortest edge path between the units of its evidence.
"""

import math
import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from rag_eval.chunking.records import (
    MAX_CHARS,
    MIN_CHARS,
    Lossless,
    Section,
    Unit,
    check_lossless,
    est_tokens,
    sha256,
)
from rag_eval.chunking.refs import Linker
from rag_eval.chunking.stream import Span, Stream
from rag_eval.chunking.text import ends_sentence, heading, is_table_row, opens_math, split_lines
from rag_eval.golden import Evidence, GoldenItem
from rag_eval.parsing import PageRecord

TINY_CHARS = 100  # a unit shorter than this is reported, but kept: no minimum for paragraphs
LOWEST_DILUTIONS = 10
_LIST_JOIN = re.compile(r"[;,]\s*(?:and|or|and/or)\s*$")  # "…; and" ends a list item
_MARKERS = re.compile(r"(?:\s*<sup>[^<]{1,12}</sup>)+\s*$")
_TITLE = re.compile(r"^(?:[-#>]\s*)*(\*\*|_|\*|<u>).*(\*\*|_|\*|</u>)$")
_LEADING_MARKUP = re.compile(r"^(?:\s|[-#>*_]|<u>|<sup>[^<]*</sup>)+")


# --- quotes -------------------------------------------------------------------------------------


def locate(
    evidence: Evidence, pages: Mapping[tuple[str, int], PageRecord]
) -> tuple[int, int] | None:
    """A golden quote -> its (start, end) in its page's text, any whitespace run matching any
    other; None if the page does not hold it."""
    record = pages.get((evidence.doc_id, evidence.page))
    words = evidence.quote.split()
    if record is None or not words:
        return None
    found = re.search(r"\s+".join(re.escape(word) for word in words), record.text)
    return (found.start(), found.end()) if found else None


def covers(spans: Iterable[Span], page: int, start: int, end: int) -> bool:
    """Spans and a range of one page -> whether the spans, joined where they touch, hold it all."""
    reach = start
    for span in sorted((span for span in spans if span.page == page), key=lambda s: s.start):
        if span.start > reach:
            break  # a gap before the range is covered
        reach = max(reach, span.end)
        if reach >= end:
            return True
    return False


@dataclass(frozen=True)
class QuoteHit:
    """Where one golden quote landed under one strategy."""

    item_id: str
    doc_id: str
    page: int
    quote_chars: int  # 0 if the quote is not on its page
    unit_id: str | None  # the unit that holds the whole quote; None if it is cut between units
    unit_chars: int
    section_id: str | None  # the section that holds the whole quote

    @property
    def dilution(self) -> float | None:
        """-> the quote's share of its unit: 1.0 if the unit is the quote, small if it is buried."""
        return self.quote_chars / self.unit_chars if self.unit_id and self.unit_chars else None


def quote_hits(
    items: Iterable[GoldenItem],
    pages: Mapping[tuple[str, int], PageRecord],
    units: Sequence[Unit],
    sections: Sequence[Section],
) -> list[QuoteHit]:
    """The golden items, the pages and one strategy's units and sections -> one hit per quote."""
    by_page: dict[tuple[str, int], list[Unit]] = defaultdict(list)
    for unit in units:
        for page in {span.page for span in unit.spans}:
            by_page[(unit.doc_id, page)].append(unit)
    unit_section = {unit.unit_id: unit.parent for unit in units}
    section_spans: dict[str, list[Span]] = defaultdict(list)
    for unit in units:
        section_spans[unit.parent] += unit.spans
    hits = []
    for item in items:
        for evidence in item.evidence:
            where = locate(evidence, pages)
            unit_id, unit_chars, section_id = None, 0, None
            if where:
                key = (evidence.doc_id, evidence.page)
                holder = next(
                    (u for u in by_page[key] if covers(u.spans, evidence.page, *where)), None
                )
                if holder:
                    unit_id, unit_chars = holder.unit_id, holder.chars
                    section_id = unit_section[holder.unit_id]
                else:
                    section_id = next(
                        (
                            s.section_id
                            for s in sections
                            if s.doc_id == evidence.doc_id
                            and covers(section_spans[s.section_id], evidence.page, *where)
                        ),
                        None,
                    )
            hits.append(
                QuoteHit(
                    item.id,
                    evidence.doc_id,
                    evidence.page,
                    where[1] - where[0] if where else 0,
                    unit_id,
                    unit_chars,
                    section_id,
                )
            )
    return hits


# --- sizes, endings, kinds -----------------------------------------------------------------------


def percentile(values: Sequence[float], share: float) -> float:
    """Values and a share in [0, 1] -> the nearest-rank percentile (the smallest value with at
    least that share of the values at or below it)."""
    ordered = sorted(values)
    if not ordered:
        return 0
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


@dataclass(frozen=True)
class Sizes:
    """A strategy's unit lengths, in characters."""

    minimum: int
    p5: int
    median: int
    p95: int
    maximum: int
    over_max: int  # longer than MAX_CHARS
    under_min: int  # shorter than MIN_CHARS
    tiny: int  # shorter than TINY_CHARS


def sizes(units: Sequence[Unit]) -> Sizes:
    """Units -> the distribution of their lengths."""
    chars = [unit.chars for unit in units]
    return Sizes(
        min(chars, default=0),
        int(percentile(chars, 0.05)),
        int(percentile(chars, 0.5)),
        int(percentile(chars, 0.95)),
        max(chars, default=0),
        sum(n > MAX_CHARS for n in chars),
        sum(n < MIN_CHARS for n in chars),
        sum(n < TINY_CHARS for n in chars),
    )


def _last_line(text: str) -> str:
    """Text -> its last non-blank line, stripped, without trailing footnote markers."""
    lines = [line for line in text.split("\n") if line.strip()]
    return _MARKERS.sub("", lines[-1]).strip() if lines else ""


def ends_mid_sentence(text: str) -> bool:
    """A unit's text -> whether its last line stops without ending a sentence.

    The last line counts as finished if it is blank, a table row, a $$ line, a heading, a title
    (all bold or italic: "**Table 18**"), has no letters ("55. *****"), or ends in . : ; ? !
    (after closing quotes, markup and footnote markers) or in "; and" / "; or" (a list item).
    """
    last = _last_line(text)
    if not last or is_table_row(last) or last.endswith("$$") or heading(last) is not None:
        return False
    if _TITLE.match(last) or not re.search(r"[^\W\d_]", last):
        return False
    return not (ends_sentence(last) or _LIST_JOIN.search(last))


def cuts_a_sentence(text: str, following: str) -> bool:
    """A unit's text and the next unit's (without its copied header) -> whether the cut between
    them falls inside a sentence: the first stops mid-sentence and the second carries it on,
    on the same line or starting in lower case."""
    if not ends_mid_sentence(text):
        return False
    if not text.endswith("\n"):
        return True
    first = next((line for line in following.split("\n") if line.strip()), "")
    word = _LEADING_MARKUP.sub("", first)
    return word[:1].islower()


# --- integrity --------------------------------------------------------------------------------


def unit_starts(units: Sequence[Unit]) -> list[int]:
    """One document's units, in order -> where each starts in the document's stream.

    The units tile the stream, so each starts where the one before ends (its copied table
    header is not in the stream).
    """
    starts, at = [], 0
    for unit in units:
        starts.append(at)
        at += unit.chars - unit.copied_chars
    return starts


@dataclass
class Integrity:
    """What a strategy's cuts break, and whether its citation fields hold."""

    cuts: int = 0  # boundaries between units, all documents
    lines_cut: int = 0  # boundaries that fall inside a line
    rows_cut: int = 0  # … inside a table row
    math_cut: int = 0  # boundaries inside a $$ block
    tables_split: int = 0  # boundaries between two rows of one table (not of a contents page)
    headers_repeated: int = 0  # … where the later part starts with the table's header again
    field_problems: Counter[str] = field(default_factory=Counter)


def _math_ranges(text: str) -> list[tuple[int, int]]:
    """A stream's text -> the (start, end) of every $$ block, from its opening line's start."""
    ranges, opened = [], None
    for line in split_lines(text):
        if opened is None:
            if opens_math(line.text):
                opened = line.start
        elif "$$" in line.text:
            ranges.append((opened, line.end))
            opened = None
    return ranges


def _field_problems(unit: Unit, stream: Stream, ids: set[str]) -> list[str]:
    """A unit, its stream and every unit and section id -> the citation fields that are wrong."""
    problems = []
    if not (unit.doc_id == stream.doc_id and unit.title == stream.title and unit.title):
        problems.append("doc_id or title")
    if not (unit.citation_url == stream.citation_url and unit.citation_url.startswith("https://")):
        problems.append("citation_url")
    pages = [span.page for span in unit.spans]
    if not pages or (unit.page_start, unit.page_end) != (min(pages), max(pages)):
        problems.append("page_start, page_end")
    page_chars = dict(stream.page_chars)
    if any(not 0 <= s.start < s.end <= page_chars.get(s.page, -1) for s in unit.spans):
        problems.append("spans")
    if not unit.context.startswith(unit.title):
        problems.append("context")
    if (unit.chars, unit.est_tokens, unit.sha256) != (
        len(unit.text),
        est_tokens(len(unit.text)),
        sha256(unit.text),
    ):
        problems.append("chars, est_tokens, sha256")
    edges = [unit.prev, unit.next, unit.parent, *unit.children, *unit.refs]
    if any(edge is not None and edge not in ids for edge in edges):
        problems.append("edges")
    return problems


def integrity(
    streams: Mapping[str, Stream], units: Sequence[Unit], sections: Sequence[Section]
) -> Integrity:
    """The streams and one strategy's units and sections -> what the cuts break."""
    result = Integrity()
    ids = {unit.unit_id for unit in units} | {section.section_id for section in sections}
    by_doc: dict[str, list[Unit]] = defaultdict(list)
    for unit in units:
        by_doc[unit.doc_id].append(unit)
    for doc_id, doc_units in by_doc.items():
        stream = streams[doc_id]
        text = stream.text
        math_ranges = _math_ranges(text)
        for unit in doc_units:
            result.field_problems.update(_field_problems(unit, stream, ids))
        for unit, start in zip(doc_units[1:], unit_starts(doc_units)[1:], strict=True):
            result.cuts += 1
            line_start = text.rfind("\n", 0, start) + 1
            line_end = text.find("\n", start)
            line = text[line_start : len(text) if line_end < 0 else line_end]
            if start != line_start:
                result.lines_cut += 1
                result.rows_cut += is_table_row(line)
            elif (
                is_table_row(line)
                and is_table_row(_line_before(text, start))
                and unit.kind != "contents"  # a contents page is a unit, page by page
            ):
                result.tables_split += 1
                result.headers_repeated += unit.copied_chars > 0
            result.math_cut += any(a < start < b for a, b in math_ranges)
    return result


def _line_before(text: str, start: int) -> str:
    """A stream's text and a line start -> the last non-blank line before it."""
    for line in reversed(text[:start].split("\n")[-4:]):
        if line.strip():
            return line
    return ""


# --- references --------------------------------------------------------------------------------


def reference_outcomes(
    units: Sequence[Unit], sections: Sequence[Section], titles: Mapping[str, str]
) -> Counter[tuple[str, str]]:
    """One strategy's units and sections and the documents' titles -> how many references of
    each kind were linked, left unresolved, named a whole direction, or named the unit's own
    document."""
    linker = Linker(units, sections, titles)
    return Counter((ref.kind, ref.status) for unit in units for ref in linker.find(unit))


# --- paths between the evidence of a multi question ---------------------------------------------


@dataclass(frozen=True)
class EvidencePath:
    """The farthest pair of one multi question's evidence units, and the path between them."""

    item_id: str
    documents: int
    hops: int | None  # 0: one unit holds both; None: no path, or a quote cut between units
    edges: tuple[str, ...] = ()  # the edge kinds along the path
    note: str = ""


def _graph(units: Sequence[Unit], sections: Sequence[Section]) -> dict[str, list[tuple[str, str]]]:
    """Units and sections -> every node's neighbours, with the edge's kind, both ways.

    A unit's parent is a hop to its section, so two units of one section are 2 hops apart.
    refs_documents is not an edge.
    """
    graph: dict[str, list[tuple[str, str]]] = defaultdict(list)

    def join(a: str | None, b: str | None, kind: str) -> None:
        if a and b:
            graph[a].append((b, kind))
            graph[b].append((a, kind))

    for unit in units:
        join(unit.unit_id, unit.next, "next")
        join(unit.unit_id, unit.parent, "section")
        for child in unit.children:
            join(unit.unit_id, child, "child")
        for ref in unit.refs:
            join(unit.unit_id, ref, "ref")
    for section in sections:
        join(section.section_id, section.next, "next section")
    return graph


def _shortest(
    graph: Mapping[str, list[tuple[str, str]]], start: str, goal: str
) -> tuple[str, ...] | None:
    """A graph and two nodes -> the edge kinds of a shortest path, or None if there is none."""
    if start == goal:
        return ()
    came: dict[str, tuple[str, str]] = {start: ("", "")}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbour, kind in graph.get(node, ()):
            if neighbour in came:
                continue
            came[neighbour] = (node, kind)
            if neighbour == goal:
                edges = []
                while neighbour != start:
                    neighbour, kind = came[neighbour]
                    edges.append(kind)
                return tuple(reversed(edges))
            queue.append(neighbour)
    return None


def evidence_paths(
    items: Iterable[GoldenItem],
    hits: Sequence[QuoteHit],
    units: Sequence[Unit],
    sections: Sequence[Section],
) -> list[EvidencePath]:
    """The golden items, one strategy's quote hits, units and sections -> for each multi
    question, the longest of the shortest paths between any two of its evidence units."""
    graph = _graph(units, sections)
    by_item: dict[str, list[QuoteHit]] = defaultdict(list)
    for hit in hits:
        by_item[hit.item_id].append(hit)
    paths = []
    for item in items:
        if item.type != "multi":
            continue
        found = by_item[item.id]
        documents = len(item.documents)
        if any(hit.unit_id is None for hit in found):
            paths.append(
                EvidencePath(item.id, documents, None, note="a quote is cut between units")
            )
            continue
        ends = sorted({hit.unit_id for hit in found if hit.unit_id})
        worst: tuple[str, ...] | None = ()
        for i, first in enumerate(ends):
            for second in ends[i + 1 :]:
                path = _shortest(graph, first, second)
                if path is None:
                    worst = None
                    break
                if worst is not None and len(path) > len(worst):
                    worst = path
            if worst is None:
                break
        if worst is None:
            paths.append(EvidencePath(item.id, documents, None, note="no path"))
        else:
            paths.append(EvidencePath(item.id, documents, len(worst), worst))
    return paths


def hop_bucket(path: EvidencePath) -> str:
    """An evidence path -> "same unit", "1 hop", "2+ hops" or "no path"."""
    if path.hops is None:
        return "no path"
    return {0: "same unit", 1: "1 hop"}.get(path.hops, "2+ hops")


def edge_summary(edges: Sequence[str]) -> str:
    """Edge kinds along a path -> "next ×3, section ×2", in the order they first appear."""
    counts = Counter(edges)
    return ", ".join(f"{kind} ×{n}" if n > 1 else kind for kind, n in counts.items())


# --- everything for one strategy -----------------------------------------------------------------


@dataclass
class Measures:
    """One strategy's chunks, measured."""

    strategy: str
    units: int
    sections: int
    digest: str  # SHA-256 of units.jsonl
    lossless: dict[str, Lossless]
    sizes: Sizes
    mid_sentence: int  # units whose last line stops without a sentence end
    sentence_cuts: int  # cuts that fall inside a sentence
    kinds: Counter[str]
    hits: list[QuoteHit]
    integrity: Integrity
    references: Counter[tuple[str, str]]
    edges: Counter[str]  # stored refs, refs_unresolved and refs_documents, counted
    paths: list[EvidencePath]

    @property
    def lossless_documents(self) -> int:
        """-> how many documents come back whole."""
        return sum(check.ok for check in self.lossless.values())

    @property
    def quotes_in_a_unit(self) -> int:
        """-> how many golden quotes one unit holds whole."""
        return sum(hit.unit_id is not None for hit in self.hits)

    @property
    def quotes_in_a_section(self) -> int:
        """-> how many golden quotes one section holds whole."""
        return sum(hit.section_id is not None for hit in self.hits)


def measure(
    strategy: str,
    streams: Mapping[str, Stream],
    units: Sequence[Unit],
    sections: Sequence[Section],
    digest: str,
    items: Sequence[GoldenItem],
    pages: Mapping[tuple[str, int], PageRecord],
    links_references: bool,
) -> Measures:
    """One strategy's chunks, the streams, the golden set and the pages -> its measures."""
    by_doc: dict[str, list[Unit]] = defaultdict(list)
    for unit in units:
        by_doc[unit.doc_id].append(unit)
    hits = quote_hits(items, pages, units, sections)
    titles = {doc_id: stream.title for doc_id, stream in streams.items()}
    return Measures(
        strategy=strategy,
        units=len(units),
        sections=len(sections),
        digest=digest,
        lossless={doc: check_lossless(streams[doc], by_doc.get(doc, [])) for doc in streams},
        sizes=sizes(units),
        mid_sentence=sum(ends_mid_sentence(unit.text) for unit in units),
        sentence_cuts=sum(
            cuts_a_sentence(unit.text, following.text[following.copied_chars :])
            for doc_units in by_doc.values()
            for unit, following in zip(doc_units, doc_units[1:], strict=False)
        ),
        kinds=Counter(unit.kind for unit in units),
        hits=hits,
        integrity=integrity(streams, units, sections),
        references=reference_outcomes(units, sections, titles) if links_references else Counter(),
        edges=Counter(
            {
                "refs": sum(len(unit.refs) for unit in units),
                "refs_unresolved": sum(len(unit.refs_unresolved) for unit in units),
                "refs_documents": sum(len(unit.refs_documents) for unit in units),
            }
        ),
        paths=evidence_paths(items, hits, units, sections),
    )

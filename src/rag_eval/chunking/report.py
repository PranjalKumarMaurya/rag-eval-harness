"""The chunking results page: every strategy's measures side by side, as Markdown.

No RBI text goes in: ids, pages and numbers only. No date either, so the same pages and golden
set give the same page.
"""

from collections import Counter
from collections.abc import Mapping, Sequence

from rag_eval.chunking.fixed import FIXED_CHARS
from rag_eval.chunking.measure import (
    LOWEST_DILUTIONS,
    TINY_CHARS,
    Measures,
    edge_summary,
    hop_bucket,
    percentile,
)
from rag_eval.chunking.records import MAX_CHARS, MIN_CHARS, SECTION_CHARS, TARGET_CHARS
from rag_eval.chunking.stream import Stream

_REFERENCE_KINDS = {
    "paragraph": "paragraph N, paragraphs N to M",
    "sub-paragraph": "sub-paragraph (iii), clause (b)",
    "section": "Annex II, Chapter IV, Part A",
    "footnote": "a footnote marker in the text",
    "title": "a direction named by its title",
    "act": "a section of an Act",
    "circular": "a circular by number",
}
_STATUSES = ("linked", "unresolved", "document", "self")
_BUCKETS = ("same unit", "1 hop", "2+ hops", "no path")


def _cell(value: object) -> str:
    """A table cell: whole numbers with thousands separators, anything else as it is."""
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


def _resolved(outcomes: Counter[tuple[str, str]]) -> tuple[int, int]:
    """Reference outcomes -> (linked, linked + unresolved) for references inside the corpus:
    paragraphs, sub-paragraphs, annexes, chapters, parts and footnotes."""
    inside = ("paragraph", "sub-paragraph", "section", "footnote")
    linked = sum(outcomes[(kind, "linked")] for kind in inside)
    return linked, linked + sum(outcomes[(kind, "unresolved")] for kind in inside)


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [_row(header), _row(["---"] * len(header)), *(_row(row) for row in rows)]


def _share(part: int, whole: int) -> str:
    return f"{part:,} ({part / whole:.1%})" if whole else "0"


def _stream_facts(streams: Mapping[str, Stream]) -> list[str]:
    """The streams -> what joining the pages did: footnotes kept apart or moved, contents pages."""
    footnotes = moved = contents = 0
    for stream in streams.values():
        for before, segment in zip((None, *stream.segments), stream.segments, strict=False):
            if segment.kind == "footnote":
                footnotes += 1
                moved += before is not None and before.page != segment.page
            contents += segment.kind == "contents"
    pages = sum(len(stream.page_chars) for stream in streams.values())
    chars = sum(chars for stream in streams.values() for _, chars in stream.page_chars)
    return [
        f"- {len(streams)} documents, {pages:,} pages, {chars:,} characters of parsed text.",
        f"- {footnotes:,} footnote blocks at page ends are kept apart from the body text; "
        f"{moved:,} of them are moved past the first block of the next page, because the "
        "sentence or table above them runs on there.",
        f"- {contents:,} contents pages are kept whole, apart from the text.",
    ]


def chunking_report(measures: Sequence[Measures], streams: Mapping[str, Stream]) -> str:
    """Each strategy's measures and the streams -> the results page."""
    names = [m.strategy for m in measures]
    quotes = len(measures[0].hits) if measures else 0
    structure = next((m for m in measures if m.references), None)
    lines = [
        "# M4 chunking",
        "",
        "The parsed pages of each Master Direction are joined into one text stream, so a "
        "paragraph can run across a page break, and then cut into **units** (what search will "
        "match) and **sections** (what a reader gets around a unit: its heading group, at most "
        f"{SECTION_CHARS:,} characters). Every unit keeps its pages and the exact character spans "
        "on them, for the citation. Three strategies cut the same streams and write the same "
        "record, so M6 can compare them:",
        "",
        "- **structure**: one unit per numbered paragraph or sub-paragraph; tables and footnotes "
        f"are units of their own; a unit over {MAX_CHARS:,} characters is split by its "
        "sub-paragraphs, then by sentences, and a table by rows with its header repeated. Units "
        "link to their previous, next, parent section, children and the paragraphs, annexes "
        "and footnotes they refer to.",
        f"- **recursive**: blocks, then lines, then sentences, packed to about {TARGET_CHARS:,} "
        f"characters (at least {MIN_CHARS}, at most {MAX_CHARS:,}); for text without numbering.",
        f"- **fixed**: every {FIXED_CHARS:,} characters, moved back to the last space; the "
        "baseline.",
        "",
        "Made by `uv run python scripts/chunk_corpus.py --report`. The units are in "
        "`data/chunks/<strategy>/` (git-ignored: they hold RBI text).",
        "",
        *_stream_facts(streams),
        "",
        "## Summary",
        "",
        *_table(
            ["", *names],
            [
                ["units", *(f"{m.units:,}" for m in measures)],
                ["sections", *(f"{m.sections:,}" for m in measures)],
                [
                    "documents that come back whole",
                    *(f"{m.lossless_documents}/{len(m.lossless)}" for m in measures),
                ],
                [
                    "golden quotes in one unit",
                    *(f"{m.quotes_in_a_unit}/{quotes}" for m in measures),
                ],
                [
                    "golden quotes in one section",
                    *(f"{m.quotes_in_a_section}/{quotes}" for m in measures),
                ],
                ["median unit (characters)", *(f"{m.sizes.median:,}" for m in measures)],
                ["cuts inside a sentence", *(f"{m.sentence_cuts:,}" for m in measures)],
                [
                    "references resolved (paragraph, annex, footnote …)",
                    *(
                        "{:,}/{:,}".format(*_resolved(m.references)) if m.references else "not read"
                        for m in measures
                    ),
                ],
                [f"units under {TINY_CHARS} characters", *(f"{m.sizes.tiny:,}" for m in measures)],
                ["units.jsonl SHA-256 (first 16)", *(f"`{m.digest[:16]}`" for m in measures)],
            ],
        ),
        "",
        *_containment(measures, quotes),
        *_lossless(measures, streams),
        *_integrity(measures),
        *_sizes(measures),
        *_kinds(measures),
        *_dilution(measures),
        *(_references(structure) if structure else []),
        *_paths(measures),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def _containment(measures: Sequence[Measures], quotes: int) -> list[str]:
    misses = [
        [m.strategy, hit.item_id, hit.doc_id, hit.page, hit.quote_chars, hit.section_id or "none"]
        for m in measures
        for hit in m.hits
        if hit.unit_id is None
    ]
    lines = [
        "## Golden quote containment",
        "",
        f"Each of the golden set's {quotes} quotes is found on its page; it is contained if one "
        "unit's spans hold every character of it (and, at the section level, one section's). "
        "The target is all of them.",
        "",
    ]
    if not misses:
        return [*lines, "Every strategy holds every quote in one unit.", ""]
    return [
        *lines,
        "Quotes cut between two units:",
        "",
        *_table(["strategy", "item", "document", "page", "quote chars", "held by section"], misses),
        "",
    ]


def _lossless(measures: Sequence[Measures], streams: Mapping[str, Stream]) -> list[str]:
    rows = [
        [
            doc_id,
            len(stream.page_chars),
            f"{sum(chars for _, chars in stream.page_chars):,}",
            *(
                "whole" if m.lossless[doc_id].ok else "; ".join(m.lossless[doc_id].problems[:2])
                for m in measures
            ),
        ]
        for doc_id, stream in sorted(streams.items())
    ]
    return [
        "## Losslessness per document",
        "",
        "A document comes back whole if its units, joined (without the table headers they "
        "repeat), give its stream exactly; if each unit's spans are where its text is on the "
        "pages; and if every character of every page is in exactly one unit.",
        "",
        *_table(["document", "pages", "characters", *(m.strategy for m in measures)], rows),
        "",
    ]


def _integrity(measures: Sequence[Measures]) -> list[str]:
    fields = sorted({name for m in measures for name in m.integrity.field_problems})
    rows = [
        ["cuts between units", *(f"{m.integrity.cuts:,}" for m in measures)],
        ["… inside a line", *(f"{m.integrity.lines_cut:,}" for m in measures)],
        ["… inside a table row", *(f"{m.integrity.rows_cut:,}" for m in measures)],
        ["… inside a $$ block", *(f"{m.integrity.math_cut:,}" for m in measures)],
        ["… between two rows of a table", *(f"{m.integrity.tables_split:,}" for m in measures)],
        ["… … with the header repeated", *(f"{m.integrity.headers_repeated:,}" for m in measures)],
        [
            "units with a citation field wrong",
            *(f"{sum(m.integrity.field_problems.values()):,}" for m in measures),
        ],
        *([f"… {name}", *(m.integrity.field_problems[name] for m in measures)] for name in fields),
    ]
    return [
        "## Integrity",
        "",
        "Where the cuts fall, and whether every unit's citation fields hold: document id, title "
        "and URL as on its pages, page range equal to its spans, spans inside their pages, "
        "context starting with the title, characters, tokens and SHA-256 matching the text, and "
        "every edge pointing at a unit or section that exists. A contents page is a unit of "
        "its own, so the break between two contents pages is not counted as a table split.",
        "",
        *_table(["", *(m.strategy for m in measures)], rows),
        "",
    ]


def _sizes(measures: Sequence[Measures]) -> list[str]:
    rows = [
        [
            m.strategy,
            m.sizes.minimum,
            m.sizes.p5,
            m.sizes.median,
            m.sizes.p95,
            f"{m.sizes.maximum:,}",
            m.sizes.over_max,
            _share(m.sizes.under_min, m.units),
            _share(m.sizes.tiny, m.units),
            _share(m.mid_sentence, m.units),
            m.sentence_cuts,
        ]
        for m in measures
    ]
    return [
        "## Sizes and endings",
        "",
        f"Characters per unit. A unit over {MAX_CHARS:,} would be one block that cannot be cut "
        f"(a $$ block or one table row). Structure keeps no minimum for paragraphs: a short "
        "numbered paragraph is a unit of its own. *Ends mid-sentence*: the last line has no "
        ". : ; ? ! and is not a table row, heading, title or deletion mark (often a table's "
        "caption, or a footnote without a stop). *Cuts inside a sentence*: such a unit whose "
        "next unit goes on with the same sentence.",
        "",
        *_table(
            [
                "strategy",
                "min",
                "p5",
                "median",
                "p95",
                "max",
                f"over {MAX_CHARS:,}",
                f"under {MIN_CHARS}",
                f"under {TINY_CHARS}",
                "ends mid-sentence",
                "cuts inside a sentence",
            ],
            rows,
        ),
        "",
    ]


def _kinds(measures: Sequence[Measures]) -> list[str]:
    kinds = ("paragraph", "subparagraph", "table", "footnote", "contents", "text")
    rows = [[kind, *(f"{m.kinds[kind]:,}" for m in measures)] for kind in kinds]
    return [
        "## Kinds",
        "",
        "Every unit has a kind. Recursive and fixed units are *table*, *footnote* or *contents* "
        "only when all their text is; otherwise *text*. Which kinds to index waits for M6.",
        "",
        *_table(["kind", *(m.strategy for m in measures)], rows),
        "",
    ]


def _dilution(measures: Sequence[Measures]) -> list[str]:
    rows, lowest = [], []
    for m in measures:
        held = sorted(
            (hit for hit in m.hits if hit.dilution is not None),
            key=lambda h: (h.dilution, h.item_id),
        )
        shares = [hit.dilution or 0 for hit in held]
        rows.append(
            [
                m.strategy,
                len(shares),
                *(f"{percentile(shares, p):.3f}" for p in (0, 0.05, 0.5, 0.95, 1)),
            ]
        )
        lowest += [
            [
                m.strategy,
                hit.item_id,
                hit.doc_id,
                hit.page,
                hit.quote_chars,
                f"{hit.unit_chars:,}",
                f"{hit.dilution:.3f}",
                hit.unit_id,
            ]
            for hit in held[:LOWEST_DILUTIONS]
        ]
    return [
        "## Dilution",
        "",
        "A quote's length divided by the length of the unit that holds it: 1.0 if the unit is "
        "the quote, near 0 if the quote is a small part of a long unit (whose embedding may then "
        "match the question less well). M6 compares this with retrieval misses.",
        "",
        *_table(["strategy", "quotes held", "min", "p5", "median", "p95", "max"], rows),
        "",
        f"The {LOWEST_DILUTIONS} lowest per strategy:",
        "",
        *_table(
            ["strategy", "item", "document", "page", "quote chars", "unit chars", "share", "unit"],
            lowest,
        ),
        "",
    ]


def _references(m: Measures) -> list[str]:
    outcomes = m.references
    kinds = [kind for kind in _REFERENCE_KINDS if any(outcomes[(kind, s)] for s in _STATUSES)]
    rows = [
        [kind, _REFERENCE_KINDS[kind], *(outcomes[(kind, status)] for status in _STATUSES)]
        for kind in kinds
    ]
    linked, total = _resolved(outcomes)
    return [
        "## References (structure)",
        "",
        "Only the structure strategy reads references. *linked*: to the units or section meant, "
        "in the same document or, after a direction's title, in that one (`refs`). "
        "*unresolved*: kept as written (`refs_unresolved`): Acts, circulars, amendment "
        "directions and other texts outside the corpus, or a paragraph that is not there. "
        "*document*: one of the 37 directions named by title alone (`refs_documents`, not an "
        "edge). *self*: the unit's own paragraph or document, dropped.",
        "",
        *_table(["kind", "for example", *_STATUSES], rows),
        "",
        f"References to a paragraph, sub-paragraph, annex, chapter or footnote: {linked:,} of "
        f"{total:,} resolved ({linked / max(1, total):.1%}). Stored "
        f"per unit, without repeats: {m.edges['refs']:,} `refs`, "
        f"{m.edges['refs_unresolved']:,} `refs_unresolved`, "
        f"{m.edges['refs_documents']:,} `refs_documents`.",
        "",
    ]


def _paths(measures: Sequence[Measures]) -> list[str]:
    if not measures or not measures[0].paths:
        return []
    buckets = [
        [bucket, *(Counter(hop_bucket(p) for p in m.paths)[bucket] for m in measures)]
        for bucket in _BUCKETS
    ]
    by_item: dict[str, list[str]] = {}
    documents: dict[str, int] = {}
    for m in measures:
        for path in m.paths:
            documents[path.item_id] = path.documents
            if path.hops is None:
                cell = path.note
            elif path.hops == 0:
                cell = "same unit"
            else:
                cell = f"{path.hops} ({edge_summary(path.edges)})"
            by_item.setdefault(path.item_id, []).append(cell)
    rows = [[item, documents[item], *cells] for item, cells in sorted(by_item.items())]
    return [
        "## Paths between the evidence of multi questions",
        "",
        "For each multi question, the units that hold its quotes, and the shortest path between "
        "the farthest two along the stored edges: previous and next unit, parent section (two "
        "units of one section are 2 hops apart), previous and next section, children and "
        "`refs`. Edges count both ways. `refs_documents` is not an edge. Previous and next link "
        "every unit of a document, so within one document there is always a path and its "
        "length is what tells; *no path*: no edge leads from one document to the other.",
        "",
        *_table(["", *(m.strategy for m in measures)], buckets),
        "",
        *_table(["item", "documents", *(m.strategy for m in measures)], rows),
        "",
    ]

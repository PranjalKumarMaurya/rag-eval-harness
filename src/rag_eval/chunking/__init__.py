"""Chunking: the parsed pages cut into units to search and sections to read, by one of three
strategies behind one interface.

- structure (default): one unit per numbered paragraph, tables and footnotes apart, references
  linked (structure.py);
- recursive: block, then line, then sentence, for text without numbering (recursive.py);
- fixed: every 1,800 characters, the baseline (fixed.py).

Every strategy reads the same stream (stream.py) and returns pieces; records.py turns them into
the same Unit and Section records, so M6 can compare the strategies on equal terms.
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from rag_eval.chunking.fixed import FIXED_CHARS, Fixed
from rag_eval.chunking.records import (
    MAX_CHARS,
    MIN_CHARS,
    SECTION_CHARS,
    TARGET_CHARS,
    Kind,
    Lossless,
    Piece,
    Section,
    Strategy,
    StrategyName,
    Unit,
    build_document,
    check_lossless,
    sha256,
)
from rag_eval.chunking.recursive import Recursive
from rag_eval.chunking.refs import Linker, Reference
from rag_eval.chunking.stream import Span, Stream, build_stream
from rag_eval.chunking.structure import Structure
from rag_eval.parsing import PageRecord

STRATEGIES: dict[str, Strategy] = {
    "structure": Structure(),
    "recursive": Recursive(),
    "fixed": Fixed(),
}
DEFAULT_STRATEGY = "structure"


@dataclass(frozen=True)
class Chunks:
    """One strategy's units and sections for the corpus, and the streams they were cut from."""

    strategy: str
    streams: dict[str, Stream]
    units: list[Unit]
    sections: list[Section]


def streams(pages: Mapping[tuple[str, int], PageRecord]) -> dict[str, Stream]:
    """Parsed pages by (document, page) -> each document's stream, by document id."""
    by_document: dict[str, list[PageRecord]] = defaultdict(list)
    for key in sorted(pages):
        by_document[key[0]].append(pages[key])
    return {doc_id: build_stream(records) for doc_id, records in by_document.items()}


def chunk_corpus(all_streams: Mapping[str, Stream], strategy: str = DEFAULT_STRATEGY) -> Chunks:
    """The documents' streams and a strategy's name -> the corpus's units and sections.

    Build the streams once with `streams(pages)`: every strategy reads the same ones.
    """
    chosen = STRATEGIES[strategy]
    units: list[Unit] = []
    sections: list[Section] = []
    for doc_id in sorted(all_streams):
        stream = all_streams[doc_id]
        doc_units, doc_sections = build_document(stream, chosen.cut(stream), chosen.name)
        units += doc_units
        sections += doc_sections
    if chosen.links_references:
        titles = {doc_id: stream.title for doc_id, stream in all_streams.items()}
        linker = Linker(units, sections, titles)
        units = [linker.link(unit) for unit in units]
    return Chunks(strategy, dict(all_streams), units, sections)


def jsonl_text(records: Iterable[Unit | Section]) -> str:
    """Records -> JSONL: one JSON object per line, keys in field order, text as UTF-8."""
    return "".join(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n" for record in records
    )


def write_jsonl(records: Iterable[Unit | Section], path: Path) -> str:
    """Records -> a JSONL file with "\n" line ends on every system; returns its SHA-256."""
    text = jsonl_text(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256(text)


def read_units(path: Path) -> list[Unit]:
    """Path of units.jsonl -> its units."""
    lines = path.read_text(encoding="utf-8").split("\n")
    return [Unit.model_validate_json(line) for line in lines if line.strip()]


def read_sections(path: Path) -> list[Section]:
    """Path of sections.jsonl -> its sections."""
    lines = path.read_text(encoding="utf-8").split("\n")
    return [Section.model_validate_json(line) for line in lines if line.strip()]


__all__ = [
    "DEFAULT_STRATEGY",
    "FIXED_CHARS",
    "MAX_CHARS",
    "MIN_CHARS",
    "SECTION_CHARS",
    "STRATEGIES",
    "TARGET_CHARS",
    "Chunks",
    "Kind",
    "Linker",
    "Lossless",
    "Piece",
    "Reference",
    "Section",
    "Span",
    "Strategy",
    "StrategyName",
    "Stream",
    "Unit",
    "build_document",
    "build_stream",
    "check_lossless",
    "chunk_corpus",
    "jsonl_text",
    "read_sections",
    "read_units",
    "streams",
    "write_jsonl",
]

"""For text without numbered paragraphs: cut by block, then by line, then by sentence.

The text is cut into blocks (lines up to a blank line). A block longer than MAX_CHARS is cut into
its lines, and a line longer than that into its sentences; a single sentence longer than that, a
table row or a $$ block stays whole. The pieces are then packed in order into units near
TARGET_CHARS, at least MIN_CHARS where there is that much, and at most MAX_CHARS. Nothing here
knows about headings or numbering, so it works on any document; here it is a comparison.
"""

from dataclasses import dataclass

from rag_eval.chunking.cutting import Stretch, atoms, fine_atoms, pack
from rag_eval.chunking.records import (
    MAX_CHARS,
    MIN_CHARS,
    TARGET_CHARS,
    Piece,
    StrategyName,
    default_kind,
    paragraphs_in,
)
from rag_eval.chunking.stream import Stream


@dataclass(frozen=True)
class Recursive:
    """Block, then line, then sentence; packed near the target size."""

    name: StrategyName = "recursive"
    links_references: bool = False

    def cut(self, stream: Stream) -> list[Piece]:
        """A stream -> pieces near TARGET_CHARS."""
        text = stream.text
        items: list[Stretch] = []
        for first, last in atoms(text, 0, len(text), by="block"):
            items += fine_atoms(text, first, last) if last - first > MAX_CHARS else [(first, last)]
        groups = pack(items, TARGET_CHARS, MIN_CHARS, MAX_CHARS)
        return [
            Piece(first, last, default_kind(stream, first, last), paragraphs_in(text[first:last]))
            for first, last in groups
        ]

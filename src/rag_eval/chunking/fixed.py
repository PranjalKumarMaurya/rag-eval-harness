"""The baseline: a unit every FIXED_CHARS characters, whatever the text says.

The cut moves back to just after the last space, so no word is split, and nothing else is
protected: a sentence, a table or a formula can be cut. That damage is what the measurements
compare the other strategies against.
"""

from dataclasses import dataclass

from rag_eval.chunking.records import Piece, StrategyName, default_kind, paragraphs_in
from rag_eval.chunking.stream import Stream

FIXED_CHARS = 1_800  # the same as TARGET_CHARS, so the sizes compare


@dataclass(frozen=True)
class Fixed:
    """Cut every `size` characters, at the last space before it."""

    size: int = FIXED_CHARS
    name: StrategyName = "fixed"
    links_references: bool = False

    def cut(self, stream: Stream) -> list[Piece]:
        """A stream -> pieces of at most `size` characters."""
        text = stream.text
        pieces = []
        start = 0
        while start < len(text):
            end = min(start + self.size, len(text))
            if end < len(text) and not text[end].isspace() and not text[end - 1].isspace():
                space = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
                if space > start:
                    end = space + 1
            stretch = text[start:end]
            pieces.append(
                Piece(start, end, default_kind(stream, start, end), paragraphs_in(stretch))
            )
            start = end
        return pieces

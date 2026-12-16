"""A document's headings, in order, and the heading path at any point of its stream.

The path is what "title > chapter > section" is made of, and what groups units into sections.
Headings in footnote and contents segments are ignored: a contents page names every chapter.
"""

from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property

from rag_eval.chunking.stream import Stream
from rag_eval.chunking.text import heading, opens_math, split_lines


@dataclass(frozen=True)
class Heading:
    """One heading: where its line starts in the stream, its level, its name."""

    at: int
    level: int
    name: str


@dataclass(frozen=True)
class Outline:
    """The headings of one stream, and the path (the open headings) after each of them."""

    headings: tuple[Heading, ...]
    paths: tuple[tuple[Heading, ...], ...]  # paths[i]: the open headings once headings[i] is read

    @cached_property
    def _starts(self) -> list[int]:
        return [item.at for item in self.headings]

    def path_at(self, offset: int) -> tuple[Heading, ...]:
        """A stream offset -> the headings open there, outermost first (a heading starting at the
        offset counts)."""
        index = bisect_right(self._starts, offset)
        return self.paths[index - 1] if index else ()


def outline(stream: Stream) -> Outline:
    """A stream -> its outline.

    A heading closes every open heading at its level or deeper. An unlabelled heading sits one
    level below the last labelled one (level 1 before any).
    """
    headings: list[Heading] = []
    paths: list[tuple[Heading, ...]] = []
    path: list[Heading] = []
    labelled = 0
    in_math = False
    for line in split_lines(stream.text):
        if in_math:
            in_math = "$$" not in line.text
            continue
        if opens_math(line.text):
            in_math = True
            continue
        if stream.kind_at(line.start) != "body":
            continue
        found = heading(line.text)
        if found is None:
            continue
        if found.level is None:
            level = labelled + 1
        else:
            level = labelled = found.level
        item = Heading(line.start, level, found.name)
        path = [open_ for open_ in path if open_.level < level] + [item]
        headings.append(item)
        paths.append(tuple(path))
    return Outline(tuple(headings), tuple(paths))

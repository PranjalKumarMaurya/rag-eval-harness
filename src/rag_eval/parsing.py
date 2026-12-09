"""Split verified PaperMC Markdown and MDX into sections."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rag_eval.corpus import CorpusError, Document, load_manifest, read_verified_file

_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?")
_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_CALLOUT = re.compile(r" {0,3}:::[a-z][a-z0-9-]*(?:\[.*\])?[ \t]*")
_CALLOUT_END = re.compile(r" {0,3}:::[ \t]*")
_SPELLCHECKER = re.compile(r"[ \t]*\{/\*[ \t]*spellchecker:(?:on|off)[ \t]*\*/\}[ \t]*")


@dataclass(frozen=True)
class Heading:
    """A heading with its original Markdown level."""

    level: int
    text: str


@dataclass(frozen=True)
class Section:
    """A section body with its heading path and document citation."""

    document_id: str
    title: str
    headings: tuple[Heading, ...]
    citation_url: str
    body_markdown: str


def parse_corpus(manifest_path: Path, raw_dir: Path) -> list[Section]:
    """Read the local corpus and return verified sections in manifest and source order."""
    sections: list[Section] = []
    for document in load_manifest(manifest_path):
        path = document.cache_path(raw_dir)
        try:
            source = read_verified_file(document, path).decode("utf-8")
        except FileNotFoundError as error:
            raise CorpusError(f"{document.document_id}: missing corpus file {path}") from error
        except OSError as error:
            raise CorpusError(
                f"{document.document_id}: cannot read corpus file {path}: {error}"
            ) from error
        except UnicodeDecodeError as error:
            raise CorpusError(
                f"{document.document_id}: invalid UTF-8 in corpus file {path}"
            ) from error

        sections.extend(_parse_document(document, source))
    return sections


def _parse_document(document: Document, source: str) -> Iterator[Section]:
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = 0
    if lines[0].rstrip(" \t") == "---":
        for index, line in enumerate(lines[1:], start=1):
            if line.rstrip(" \t") == "---":
                start = index + 1
                break
        else:
            raise CorpusError(f"{document.document_id}:1: unclosed front matter")

    headings: list[Heading] = []
    body: list[str] = []
    fence: tuple[str, int] | None = None
    callout_line: int | None = None

    for line_number, line in enumerate(lines[start:], start=start + 1):
        fence_match = _FENCE.fullmatch(line)
        if fence is not None:
            body.append(line)
            if fence_match:
                marker, tail = fence_match.groups()
                opening, _ = fence
                if (
                    marker[0] == opening[0]
                    and len(marker) >= len(opening)
                    and not tail.strip(" \t")
                ):
                    fence = None
            continue

        if fence_match:
            marker, tail = fence_match.groups()
            if marker[0] == "~" or "`" not in tail:
                fence = (marker, line_number)
                body.append(line)
                continue

        if _SPELLCHECKER.fullmatch(line):
            continue

        if callout_line is not None:
            if _CALLOUT_END.fullmatch(line):
                callout_line = None
            body.append(line)
            continue

        if _CALLOUT.fullmatch(line):
            callout_line = line_number
            body.append(line)
            continue

        heading_match = _HEADING.fullmatch(line)
        if heading_match is None:
            body.append(line)
            continue

        section = _make_section(document, headings, body)
        if section is not None:
            yield section
        body.clear()

        level = len(heading_match[1])
        while headings and headings[-1].level >= level:
            headings.pop()
        text = _CLOSING_HASHES.sub("", heading_match[2] or "").strip(" \t")
        headings.append(Heading(level, text))

    if fence is not None:
        raise CorpusError(f"{document.document_id}:{fence[1]}: unclosed code fence")
    if callout_line is not None:
        raise CorpusError(f"{document.document_id}:{callout_line}: unclosed callout")

    section = _make_section(document, headings, body)
    if section is not None:
        yield section


def _make_section(document: Document, headings: list[Heading], body: list[str]) -> Section | None:
    start = 0
    end = len(body)
    while start < end and not body[start].strip(" \t"):
        start += 1
    while end > start and not body[end - 1].strip(" \t"):
        end -= 1
    if start == end:
        return None
    return Section(
        document.document_id,
        document.title,
        tuple(headings),
        document.citation_url,
        "\n".join(body[start:end]),
    )

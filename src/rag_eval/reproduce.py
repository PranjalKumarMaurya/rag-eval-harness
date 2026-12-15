"""Does this computer get the same results? The comparison behind scripts/reproduce.py.

A step measures facts, such as "pages: 2641". The baseline file holds the same facts from the
computer the project was built on. Everything here is plain data in and out; the script does the
printing.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Value = int | float | str
Verdict = Literal["same", "different", "info", "missing"]

_DOCUMENT = re.compile(r"(rbi-\d+): (\d+) pages, ([\d,]+) chars, .* (\d+) damaged \[(\d+)s\]")
_FACT_LINES = (
    (re.compile(r"(\d+) documents, (\d+) pages, ([\d,]+) chars"), ("documents", "pages", "chars")),
    (re.compile(r"Glyph repair: (\d+) of (\d+) pages"), ("glyphs_fixed", "after_text_repair")),
    (re.compile(r"Recipes: (\d+) answers rebuilt"), ("recipes",)),
    (re.compile(r"Vision: (\d+) API calls, \d+ cache hits, (\d+) pages"), ("calls", "flagged")),
)


@dataclass(frozen=True)
class Fact:
    """One thing a step measures. Without must_match it is shown, but it may differ."""

    key: str
    label: str
    must_match: bool = True


@dataclass(frozen=True)
class Comparison:
    """A fact here beside the same fact on the computer the project was built on."""

    label: str
    built: Value | None
    here: Value | None
    verdict: Verdict


@dataclass(frozen=True)
class DocumentLine:
    """One document's line in parse_corpus.py's output."""

    document_id: str
    pages: int
    chars: int
    damaged: int
    seconds: int


def compare(
    facts: tuple[Fact, ...], here: Mapping[str, Value], built: Mapping[str, Value]
) -> list[Comparison]:
    """A step's facts, measured here and on the build computer -> a verdict for each.

    "missing" means that one side has no value, so nothing was proved. It never counts as the same.
    """
    result = []
    for fact in facts:
        ours, theirs = here.get(fact.key), built.get(fact.key)
        if not fact.must_match:
            verdict: Verdict = "info"
        elif ours is None or theirs is None:
            verdict = "missing"
        else:
            verdict = "same" if ours == theirs else "different"
        result.append(Comparison(fact.label, theirs, ours, verdict))
    return result


def read_document_line(line: str) -> DocumentLine | None:
    """A line of parse_corpus.py's output -> its document, or None if it is another line."""
    match = _DOCUMENT.match(line)
    if not match:
        return None
    name, *counts = match.groups()
    return DocumentLine(name, *(int(count.replace(",", "")) for count in counts))


def read_facts(line: str) -> dict[str, int]:
    """A line of parse_corpus.py's output -> the totals it reports, if any."""
    for pattern, keys in _FACT_LINES:
        if match := pattern.match(line):
            counts = (int(count.replace(",", "")) for count in match.groups())
            return dict(zip(keys, counts, strict=True))
    return {}


def fingerprints(pages_path: Path) -> dict[str, list[str]]:
    """Path of pages.jsonl -> per document, a short hash of each page's whole record, in order."""
    pages: dict[str, list[str]] = {}
    with pages_path.open(encoding="utf-8") as file:
        for line in file:
            record = line.rstrip("\n")
            digest = hashlib.sha256(record.encode("utf-8")).hexdigest()[:10]
            pages.setdefault(json.loads(record)["document_id"], []).append(digest)
    return pages


def different_pages(
    here: Mapping[str, list[str]], built: Mapping[str, list[str]]
) -> list[tuple[str, int]]:
    """Fingerprints from both computers -> each page that differs or is on one side only."""
    different = []
    for document_id in sorted(here.keys() | built.keys()):
        ours, theirs = here.get(document_id, []), built.get(document_id, [])
        for index in range(max(len(ours), len(theirs))):
            if ours[index : index + 1] != theirs[index : index + 1]:
                different.append((document_id, index + 1))
    return different


def read_baseline(path: Path) -> dict[str, Any]:
    """Path of the baseline -> its content; empty if nothing has been recorded yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_baseline(baseline: Mapping[str, Any], path: Path) -> None:
    """The measurements of this computer -> the baseline file, readable in a diff."""
    text = json.dumps(baseline, indent=1, ensure_ascii=False, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")

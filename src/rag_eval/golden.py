"""The golden set: questions with short answers, and the exact quotes in the directions behind them.

Evidence is (document, page, quote), never a chunk id, so a label still holds whatever M4's chunking
does. A quote counts only if it is on its page word for word, after whitespace and Unicode NFC
normalisation. The format is a pydantic model; the rules return problems as plain sentences, so a
draft that breaks one can still be stored and shown for review.
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_eval.parsing import PageRecord, has_table

QuestionType = Literal["lookup", "number", "table", "formula", "multi", "unanswerable"]
Split = Literal["dev", "test"]

QUOTAS: dict[str, int] = {
    "lookup": 12,
    "number": 10,
    "table": 8,
    "formula": 6,
    "multi": 9,
    "unanswerable": 5,
}
MULTI_ACROSS_DOCUMENTS = 3  # of the multi items, exactly this many cite two documents
SPLIT_SIZES: dict[str, int] = {"dev": 35, "test": 15}
MIN_DOCUMENTS = 20
MAX_PER_DOCUMENT = 4  # a question counts toward each document it cites
QUOTE_CHARS = (20, 300)  # shorter is found on too many pages; longer is a passage, not a quote
NEAR_DUPLICATE = 0.8  # two questions whose content words overlap more than this are flagged
FORMULA_REPAIRS = ("glyphs", "vision")  # a page repaired by these rungs is a formula page

PageKey = tuple[str, int]  # (document id, 1-based page)

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+")
# A question names its own scope. These point at a text the reader of the question can't see.
_NO_SCOPE = re.compile(
    r"\b(?:this|these)\s+(?:master\s+)?(?:directions?|sections?|pages?|documents?|circulars?"
    r"|paragraphs?|chapters?|annex(?:es|ures?)?|clauses?)\b|\bthe above\b",
    re.IGNORECASE,
)
# Common English words that carry no topic. A fixed list, so the measure is the same everywhere.
_STOPWORD_LIST = """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers him his how i if in into is it its itself just me more most my
    no nor not now of off on once only or other our ours out over own same she should so some such
    than that the their theirs them then there these they this those through to too under until up
    upon us very was we were what when where which while who whom whose why will with would you
    your may might must shall also per within without whether either neither etc"""
STOPWORDS = frozenset(_STOPWORD_LIST.split())


class Evidence(BaseModel):
    """One quote, and the page of the document it is on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    quote: str


class GoldenItem(BaseModel):
    """One question of the golden set (fields = JSON keys, in this order).

    split, verified_by and verified_on stay empty while the item is a draft; the committed file
    needs all three.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[do]\d{3}$")  # d: drafted by a model, o: written by the owner
    split: Split | None = None
    question: str
    answer: str
    answerable: bool
    type: QuestionType
    evidence: tuple[Evidence, ...] = ()
    drafted_by: str = Field(min_length=1)  # a model id, or "owner"
    verified_by: Literal["owner"] | None = None
    verified_on: date | None = None
    notes: str = ""

    @property
    def documents(self) -> set[str]:
        """-> the documents the item cites."""
        return {evidence.doc_id for evidence in self.evidence}

    @property
    def pages(self) -> set[PageKey]:
        """-> the pages the item cites."""
        return {(evidence.doc_id, evidence.page) for evidence in self.evidence}


# --- text ------------------------------------------------------------------------------------


def normalise(text: str) -> str:
    """Text -> NFC form, every whitespace run one space, no space at either end."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def content_words(text: str) -> set[str]:
    """Text -> its distinct words that carry a topic: lower case, no stopwords, final "s" folded.

    "Loans" and "loan" are one word; "less" keeps its "s". Digits count as words.
    """
    words = set()
    for word in _WORD.findall(text.casefold()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(word)
    return words


def jaccard(first: set[str], second: set[str]) -> float:
    """Two word sets -> shared words / all words (0.0 when both are empty)."""
    union = first | second
    return len(first & second) / len(union) if union else 0.0


# --- the rules -------------------------------------------------------------------------------


def item_problems(item: GoldenItem) -> list[str]:
    """One item -> what breaks the rules that need nothing else; [] if it is sound."""
    problems = []
    if not item.question.strip():
        problems.append("the question is empty")
    if not item.answer.strip():
        problems.append("the answer is empty")
    if match := _NO_SCOPE.search(item.question):
        problems.append(f'the question says "{match[0]}" instead of naming its scope')
    if item.answerable != (item.type != "unanswerable"):
        problems.append("answerable must be false exactly when the type is unanswerable")
    if item.type == "unanswerable" and item.evidence:
        problems.append("an unanswerable item has no evidence")
    if item.type != "unanswerable" and not item.evidence:
        problems.append("an answerable item needs at least one quote")
    low, high = QUOTE_CHARS
    for number, evidence in enumerate(item.evidence, start=1):
        length = len(evidence.quote.strip())
        if not low <= length <= high:
            problems.append(f"quote {number} has {length} characters ({low} to {high} allowed)")
    if item.type == "number" and not any(character.isdigit() for character in item.answer):
        problems.append("a number item's answer holds no digit")
    if item.type == "multi":
        if len(item.evidence) < 2:
            problems.append("a multi item needs at least 2 quotes")
        elif not any(
            first[0] != second[0] or abs(first[1] - second[1]) >= 2
            for first, second in combinations(item.pages, 2)
        ):
            problems.append(
                "a multi item joins two separate sections: two documents, or pages at least 2 apart"
            )
    return problems


def check_set(items: list[GoldenItem]) -> list[str]:
    """The whole golden set -> every problem that needs no page text; [] if it is sound."""
    problems = []
    for item_id, count in Counter(item.id for item in items).items():
        if count > 1:
            problems.append(f"id {item_id} is used {count} times")
    for item in items:
        problems += [f"{item.id}: {problem}" for problem in item_problems(item)]
        if item.split is None:
            problems.append(f"{item.id}: no split")
        if item.verified_by != "owner" or item.verified_on is None:
            problems.append(f"{item.id}: not verified by the owner")
    types = Counter(item.type for item in items)
    for kind, quota in QUOTAS.items():
        if types[kind] != quota:
            problems.append(f"{kind}: {types[kind]} items, the quota is {quota}")
    across = sum(item.type == "multi" and len(item.documents) >= 2 for item in items)
    if across != MULTI_ACROSS_DOCUMENTS:
        problems.append(
            f"{across} multi items cite two documents, {MULTI_ACROSS_DOCUMENTS} are needed"
        )
    per_document = Counter(document for item in items for document in item.documents)
    if len(per_document) < MIN_DOCUMENTS:
        problems.append(f"{len(per_document)} documents cited, at least {MIN_DOCUMENTS} needed")
    for document, count in sorted(per_document.items()):
        if count > MAX_PER_DOCUMENT:
            problems.append(f"{document}: {count} questions, at most {MAX_PER_DOCUMENT} allowed")
    splits = Counter(item.split for item in items)
    for split, size in SPLIT_SIZES.items():
        if splits[split] != size:
            problems.append(f"{split} split: {splits[split]} items, {size} needed")
    problems += [
        f"{first} and {second}: questions overlap {overlap:.2f}, a near duplicate"
        for first, second, overlap in near_duplicates(items)
    ]
    return problems


def near_duplicates(items: Iterable[GoldenItem]) -> list[tuple[str, str, float]]:
    """Items -> each pair of ids whose questions' content words overlap more than NEAR_DUPLICATE."""
    words = [(item.id, content_words(item.question)) for item in items]
    pairs = []
    for (first, first_words), (second, second_words) in combinations(words, 2):
        overlap = jaccard(first_words, second_words)
        if overlap > NEAR_DUPLICATE:
            pairs.append((first, second, overlap))
    return pairs


def is_formula_page(record: PageRecord) -> bool:
    """Whether a page's formulas needed the glyph or the vision repair."""
    return record.repair in FORMULA_REPAIRS


def check_quotes(items: Iterable[GoldenItem], pages: Mapping[PageKey, PageRecord]) -> list[str]:
    """Items and the parsed pages -> each quote not on its page; each type its pages don't suit."""
    problems = []
    for item in items:
        for number, evidence in enumerate(item.evidence, start=1):
            record = pages.get((evidence.doc_id, evidence.page))
            if record is None:
                problems.append(f"{item.id}: {evidence.doc_id} has no page {evidence.page}")
            elif normalise(evidence.quote) not in normalise(record.text):
                problems.append(
                    f"{item.id}: quote {number} is not on {evidence.doc_id} p{evidence.page}"
                )
        cited = [pages[key] for key in sorted(item.pages) if key in pages]
        if item.type == "formula" and not any(is_formula_page(record) for record in cited):
            problems.append(f"{item.id}: a formula item cites no formula page")
        if item.type == "table" and not any(has_table(record.text) for record in cited):
            problems.append(f"{item.id}: a table item cites no page with a table")
    return problems


# --- the test split's lock -------------------------------------------------------------------


def lock_digest(items: Iterable[GoldenItem]) -> str:
    """Items -> SHA-256 of the test items, in id order, whatever the order of the file's lines."""
    test = sorted((item for item in items if item.split == "test"), key=lambda item: item.id)
    lines = [
        json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        for item in test
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def read_lock(path: Path) -> str:
    """Path of test.lock -> the digest it holds."""
    return path.read_text(encoding="utf-8").strip()


def write_lock(items: Iterable[GoldenItem], path: Path) -> str:
    """Items -> test.lock holding their test split's digest; returns the digest."""
    digest = lock_digest(items)
    path.write_text(digest + "\n", encoding="utf-8")
    return digest


# --- files -----------------------------------------------------------------------------------


def read_golden(path: Path) -> list[GoldenItem]:
    """Path of golden.jsonl -> its items. A line that breaks the format raises ValidationError."""
    lines = path.read_text(encoding="utf-8").split("\n")
    return [GoldenItem.model_validate_json(line) for line in lines if line.strip()]


def write_golden(items: Iterable[GoldenItem], path: Path) -> None:
    """Items -> golden.jsonl, one item per line, sorted by id."""
    ordered = sorted(items, key=lambda item: item.id)
    lines = [
        json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n" for item in ordered
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def read_pages(path: Path) -> dict[PageKey, PageRecord]:
    """Path of pages.jsonl -> each page's record by (document id, page)."""
    pages = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = PageRecord(**json.loads(line))
            pages[(record.document_id, record.page)] = record
    return pages

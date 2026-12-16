"""The golden set's format and rules, on made-up items and pages: no RBI text, no network."""

import dataclasses
import json
from datetime import date

import pytest
from pydantic import ValidationError

from rag_eval.golden import (
    QUOTAS,
    Evidence,
    GoldenItem,
    check_quotes,
    check_set,
    content_words,
    item_problems,
    jaccard,
    lock_digest,
    near_duplicates,
    normalise,
    read_golden,
    read_lock,
    read_pages,
    write_golden,
    write_lock,
)
from rag_eval.parsing import PageRecord

QUOTE = "A bank shall report each large exposure to its board every quarter."
TABLE = "| Loan | Limit |\n|---|---|\n| Gold loans | 75 per cent of the value |"
DOCUMENTS = [f"rbi-{90001 + index}" for index in range(25)]
VERIFIED = {"verified_by": "owner", "verified_on": date(2026, 12, 17)}


def page(document: str, number: int, text: str, repair: str = "none") -> PageRecord:
    """A made-up page record."""
    return PageRecord(
        document, number, "Title", "https://example.org", text, len(text), False, repair, 0
    )


def make_item(
    item_id: str = "d001",
    kind: str = "lookup",
    evidence: tuple = (("rbi-90001", 3, QUOTE),),
    **fields,
) -> GoldenItem:
    """A sound draft of the given type, with any field replaced."""
    values = {
        "id": item_id,
        "question": "How often must a scheduled commercial bank report large exposures?",
        "answer": "Every quarter",
        "answerable": kind != "unanswerable",
        "type": kind,
        "evidence": []
        if kind == "unanswerable"
        else [Evidence(doc_id=d, page=p, quote=q) for d, p, q in evidence],
        "drafted_by": "claude-haiku-5-5",
    }
    return GoldenItem.model_validate(values | fields)


def valid_set() -> list[GoldenItem]:
    """50 items that pass every set rule: the quotas, 25 documents, 35 dev and 15 test."""
    kinds = [kind for kind, quota in QUOTAS.items() for _ in range(quota)]
    items, multi = [], 0
    for index, kind in enumerate(kinds):
        document = DOCUMENTS[index % len(DOCUMENTS)]
        evidence: tuple = ((document, 3, QUOTE),)
        if kind == "multi":
            other = (document, 9) if multi < 6 else (DOCUMENTS[(index + 1) % len(DOCUMENTS)], 4)
            evidence = ((document, 3, QUOTE), (*other, QUOTE))
            multi += 1
        items.append(
            make_item(
                f"o{index + 1:03d}" if kind == "unanswerable" else f"d{index + 1:03d}",
                kind,
                evidence,
                question=f"What is the limit for item{index} and case{index} in scheduled banks?",
                answer="15 days",
                split="test" if index % 10 in (0, 3, 6) else "dev",
                drafted_by="owner" if kind == "unanswerable" else "claude-haiku-5-5",
                **VERIFIED,
            )
        )
    return items


# --- the format ------------------------------------------------------------------------------


def test_a_field_outside_the_format_is_refused():
    values = make_item().model_dump() | {"chunk_id": "c-17"}
    with pytest.raises(ValidationError, match="chunk_id"):
        GoldenItem.model_validate(values)


@pytest.mark.parametrize("field, value", [("type", "summary"), ("split", "train"), ("id", "q1")])
def test_a_value_outside_the_format_is_refused(field, value):
    with pytest.raises(ValidationError):
        GoldenItem.model_validate(make_item().model_dump() | {field: value})


def test_a_sound_draft_has_no_problems():
    assert item_problems(make_item()) == []
    assert (
        item_problems(make_item("o001", "unanswerable", answer="The directions do not say.")) == []
    )


# --- the rules for one item ------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields, problem",
    [
        ({"question": "  "}, "the question is empty"),
        ({"answer": ""}, "the answer is empty"),
        ({"question": "What does this direction say about gold loans?"}, 'says "this direction"'),
        (
            {"question": "Which limit do these Master Directions set?"},
            'says "these Master Directions"',
        ),
        ({"question": "Is the limit in the above still in force?"}, 'says "the above"'),
        ({"answerable": False}, "answerable must be false exactly when"),
        ({"evidence": []}, "needs at least one quote"),
        ({"evidence": (("rbi-90001", 3, "75 per cent"),)}, "quote 1 has 11"),
        ({"evidence": (("rbi-90001", 3, "x" * 301),)}, "quote 1 has 301"),
    ],
)
def test_each_rule_finds_its_problem(fields, problem):
    problems = item_problems(make_item(**fields))
    assert len(problems) == 1 and problem in problems[0], problems


def test_an_unanswerable_item_has_no_evidence():
    item = make_item("o001", "unanswerable", answerable=False)
    with_quote = item.model_copy(
        update={"evidence": (Evidence(doc_id="rbi-90001", page=3, quote=QUOTE),)}
    )
    assert item_problems(with_quote) == ["an unanswerable item has no evidence"]


def test_a_number_answer_holds_a_digit():
    assert item_problems(make_item(kind="number", answer="Every quarter")) == [
        "a number item's answer holds no digit"
    ]
    assert item_problems(make_item(kind="number", answer="90 days")) == []


@pytest.mark.parametrize(
    "evidence, sound",
    [
        ((("rbi-90001", 3, QUOTE),), False),  # one quote
        ((("rbi-90001", 3, QUOTE), ("rbi-90001", 3, QUOTE)), False),  # one page
        (
            (("rbi-90001", 3, QUOTE), ("rbi-90001", 4, QUOTE)),
            False,
        ),  # a page break, not two sections
        ((("rbi-90001", 3, QUOTE), ("rbi-90001", 5, QUOTE)), True),
        ((("rbi-90001", 3, QUOTE), ("rbi-90002", 4, QUOTE)), True),  # two documents
        ((("rbi-90001", 3, QUOTE), ("rbi-90001", 4, QUOTE), ("rbi-90001", 9, QUOTE)), True),
    ],
)
def test_a_multi_item_joins_two_separate_sections(evidence, sound):
    assert (item_problems(make_item(kind="multi", evidence=evidence)) == []) == sound


# --- quotes on their pages -------------------------------------------------------------------


def test_a_quote_is_found_after_whitespace_and_nfc_normalisation():
    # The page has a line break, a run of spaces and a decomposed "é"; the quotes have none of them.
    text = (
        "Intro.\n\nA bank shall report each large\nexposure to its board every   quarter.\n\n"
        "Cafe\u0301 rule."
    )
    pages = {("rbi-90001", 3): page("rbi-90001", 3, text)}
    assert normalise("Cafe\u0301\n  rule ") == "Caf\u00e9 rule"
    found = make_item(
        evidence=(("rbi-90001", 3, QUOTE), ("rbi-90001", 3, "board every quarter. Caf\u00e9 rule."))
    )
    assert check_quotes([found], pages) == []
    missing = make_item(evidence=(("rbi-90001", 3, "board every month. Caf\u00e9 rule."),))
    assert check_quotes([missing], pages) == ["d001: quote 1 is not on rbi-90001 p3"]


def test_a_quote_on_a_missing_page_is_a_problem():
    assert check_quotes([make_item()], {}) == ["d001: rbi-90001 has no page 3"]


def test_formula_and_table_items_cite_a_page_of_their_kind():
    prose = {("rbi-90001", 3): page("rbi-90001", 3, QUOTE)}
    formula = {("rbi-90001", 3): page("rbi-90001", 3, QUOTE, repair="vision")}
    table = {("rbi-90001", 3): page("rbi-90001", 3, f"{QUOTE}\n\n{TABLE}")}
    assert check_quotes([make_item(kind="formula")], prose) == [
        "d001: a formula item cites no formula page"
    ]
    assert check_quotes([make_item(kind="formula")], formula) == []
    assert check_quotes([make_item(kind="table")], prose) == [
        "d001: a table item cites no page with a table"
    ]
    assert check_quotes([make_item(kind="table")], table) == []


# --- the whole set ---------------------------------------------------------------------------


def test_a_sound_set_has_no_problems():
    assert check_set(valid_set()) == []


def replace(items: list[GoldenItem], index: int, **fields) -> list[GoldenItem]:
    """The items with one of them changed (and checked against the format again)."""
    changed = GoldenItem.model_validate(items[index].model_dump() | fields)
    return [*items[:index], changed, *items[index + 1 :]]


def test_the_set_rules_find_their_problems():
    items = valid_set()
    assert check_set(replace(items, 1, id="d001")) == ["id d001 is used 2 times"]
    assert check_set(replace(items, 1, split=None)) == [
        "d002: no split",
        "dev split: 34 items, 35 needed",
    ]
    assert check_set(replace(items, 1, verified_on=None)) == ["d002: not verified by the owner"]
    assert check_set(replace(items, 1, type="number")) == [
        "lookup: 11 items, the quota is 12",
        "number: 11 items, the quota is 10",
    ]
    assert check_set(replace(items, 1, split="test")) == [
        "dev split: 34 items, 35 needed",
        "test split: 16 items, 15 needed",
    ]


def test_a_multi_item_across_documents_counts_for_both():
    items = valid_set()
    across = [item for item in items if item.type == "multi" and len(item.documents) == 2]
    assert len(across) == 3
    same = next(item for item in items if item.type == "multi" and len(item.documents) == 1)
    evidence = (*same.evidence[:1], Evidence(doc_id="rbi-90024", page=2, quote=QUOTE))
    problems = check_set(replace(items, items.index(same), evidence=evidence))
    assert problems == ["4 multi items cite two documents, 3 are needed"]


def test_documents_are_covered_and_none_is_asked_too_often():
    items = valid_set()  # rbi-90001 has 2 questions
    on_first = [Evidence(doc_id="rbi-90001", page=3, quote=QUOTE)]
    crowded = replace(replace(items, 1, evidence=on_first), 2, evidence=on_first)
    assert check_set(crowded) == []  # 4 questions
    crowded = replace(crowded, 3, evidence=on_first)
    assert check_set(crowded) == ["rbi-90001: 5 questions, at most 4 allowed"]

    def fewer(evidence: Evidence) -> dict:
        return evidence.model_dump() | {"doc_id": DOCUMENTS[DOCUMENTS.index(evidence.doc_id) % 19]}

    few = [
        GoldenItem.model_validate(
            item.model_dump() | {"evidence": [fewer(e) for e in item.evidence]}
        )
        for item in items
    ]
    assert "19 documents cited, at least 20 needed" in check_set(few)


def test_near_duplicate_questions_are_flagged_above_the_limit():
    items = replace(
        valid_set(), 1, question="What is the limit for item0 and case0 in scheduled banks?"
    )
    assert check_set(items) == ["d001 and d002: questions overlap 1.00, a near duplicate"]
    first, second = (
        make_item(question="gold loan limit tenure"),
        make_item("d002", question="gold loan limit tenure value"),
    )
    assert jaccard(content_words(first.question), content_words(second.question)) == 0.8
    assert near_duplicates([first, second]) == []  # exactly 0.8 is not above it


def test_content_words_drop_stopwords_and_fold_plurals():
    assert content_words("What are the Banks' limits on 2 loans, less the basis?") == {
        "bank",
        "limit",
        "2",
        "loan",
        "less",
        "basi",
    }


# --- the lock and the files ------------------------------------------------------------------


def test_the_lock_follows_the_test_split_only(tmp_path):
    items = valid_set()
    digest = lock_digest(items)
    assert lock_digest(list(reversed(items))) == digest
    dev = next(index for index, item in enumerate(items) if item.split == "dev")
    test = next(index for index, item in enumerate(items) if item.split == "test")
    assert lock_digest(replace(items, dev, answer="16 days")) == digest
    assert lock_digest(replace(items, test, answer="16 days")) != digest
    assert lock_digest(replace(items, dev, split="test")) != digest
    path = tmp_path / "test.lock"
    assert write_lock(items, path) == digest == read_lock(path)
    assert path.read_text(encoding="utf-8") == digest + "\n"


def test_the_golden_file_round_trips_sorted_by_id(tmp_path):
    items = replace(valid_set(), 0, answer="₹5 lakh")
    path = tmp_path / "golden" / "golden.jsonl"
    write_golden(list(reversed(items)), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == sorted(item.id for item in items)
    assert "₹5 lakh" in lines[0] and list(json.loads(lines[0])) == list(GoldenItem.model_fields)
    assert read_golden(path) == sorted(items, key=lambda item: item.id)


def test_pages_are_read_by_document_and_page(tmp_path):
    records = [page("rbi-90001", 1, "One."), page("rbi-90001", 2, TABLE)]
    path = tmp_path / "pages.jsonl"
    path.write_text(
        "".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in records), encoding="utf-8"
    )
    assert read_pages(path) == {("rbi-90001", 1): records[0], ("rbi-90001", 2): records[1]}

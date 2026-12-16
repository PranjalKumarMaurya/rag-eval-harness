"""The golden set's format and rules, on made-up items and pages: no RBI text, no network."""

import dataclasses
import json
from collections import Counter
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.text import Text

from rag_eval import golden
from rag_eval.golden import (
    CHECKLIST,
    DRAFT_CAP_USD,
    DRAFT_MAX_TOKENS,
    DRAFT_MODEL,
    DRAFT_SYSTEM,
    FORMULA_REMINDER,
    PROMPT_VERSION,
    QUOTAS,
    Candidate,
    Decision,
    DraftTask,
    Evidence,
    GoldenItem,
    SpotCheck,
    Terminal,
    add,
    append_decision,
    assign_splits,
    check_quotes,
    check_set,
    content_words,
    draft,
    draft_client,
    edit,
    estimate_drafts,
    finalize,
    golden_report,
    highlighted,
    item_problems,
    jaccard,
    kept_items,
    lock_digest,
    near_duplicates,
    next_owner_id,
    normalise,
    overlap_histogram,
    overlap_rows,
    plan_tasks,
    read_candidates,
    read_decisions,
    read_golden,
    read_lock,
    read_pages,
    read_spot_checks,
    read_tasks,
    relock,
    review,
    search_pages,
    spot_check_problems,
    wording_overlap,
    write_golden,
    write_lock,
    write_tasks,
)
from rag_eval.llm import CallRecord, ProviderError, ProviderResult, TextOutput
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
    assert check_set(replace(items, 1, verified_on=None)) == ["d002: not verified"]
    assert check_set(replace(items, 1, verified_by=None)) == ["d002: not verified"]
    assert check_set(replace(items, 1, verified_by="claude-opus-5-5")) == []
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


# --- drafting: which pages -------------------------------------------------------------------

FILLER = "The regulated entity shall keep records and report them as required. " * 8  # 552 chars


def corpus() -> dict:
    """6 documents of 8 pages: prose, a table page, a formula page (doc 1-3), and a short page.

    Words on exactly two pages are key terms: pages 2 and 6 of each document share three, and
    page 3 of each document shares three with page 5 of the next document.
    """
    pages = {}
    for d, letter in enumerate("abcdef"):
        document = f"rbi-9000{d}"
        previous = "abcdef"[d - 1]  # the document before, the last one for the first
        for number in range(1, 9):
            text = FILLER + f" pagefact{d}x{number}."
            if number in (2, 6):
                text += f" alpha{letter} beta{letter} gamma{letter}"
            if number == 3:
                text += f" cross{letter} bridge{letter} link{letter}"
            if number == 5:
                text += f" cross{previous} bridge{previous} link{previous}"
            repair = "none"
            if number == 7:
                text += "\n\n" + TABLE
            if number == 4 and d < 3:
                repair = "vision"
            if number == 8:
                text = "A short page."
            pages[(document, number)] = page(document, number, text, repair)
    return pages


@pytest.fixture
def low_pair_weight(monkeypatch):
    """The made-up corpus is small: three shared key terms weigh about 8, not 30."""
    monkeypatch.setattr(golden, "MIN_PAIR_WEIGHT", 5.0)


def test_tasks_are_drafted_from_pages_of_their_kind(low_pair_weight):
    pages = corpus()
    tasks = plan_tasks(pages, {"lookup": 6, "number": 6, "table": 4, "formula": 3})
    kinds = {
        kind: [t for t in tasks if t.kind == kind]
        for kind in ("lookup", "number", "table", "formula")
    }
    assert {kind: len(found) for kind, found in kinds.items()} == {
        "lookup": 6,
        "number": 6,
        "table": 4,
        "formula": 3,
    }
    for task in tasks:
        [key] = task.pages
        assert golden.page_kind(pages[key]) == {"lookup": "prose", "number": "prose"}.get(
            task.kind, task.kind
        )
        assert key[1] != 8  # short pages are never drafted from
    assert len({key for task in tasks for key in task.pages}) == len(tasks)  # no page twice
    assert [t.id for t in kinds["formula"]] == ["d401", "d402", "d403"]


def test_tasks_spread_over_the_documents(low_pair_weight):
    tasks = plan_tasks(corpus(), {"lookup": 12})
    per_document = Counter(task.pages[0][0] for task in tasks)
    assert sorted(per_document.values()) == [2] * 6


def test_a_one_document_pair_is_two_sections_that_share_key_terms(low_pair_weight):
    pages = corpus()
    tasks = plan_tasks(pages, {"multi": 6})
    assert len(tasks) == 6
    for task in tasks:
        (first_doc, first), (second_doc, second) = task.pages
        assert first_doc == second_doc and {first, second} == {2, 6}  # the alpha/beta/gamma pages


def test_a_two_document_pair_is_paired_by_shared_key_terms(low_pair_weight):
    pages = corpus()
    tasks = plan_tasks(pages, {"multi-across": 3})
    assert [task.id for task in tasks] == ["d601", "d602", "d603"]
    for task in tasks:
        (first_doc, first), (second_doc, second) = task.pages
        assert first_doc != second_doc
        assert {first, second} == {3, 5}  # the pages that share cross/bridge/link words


def test_no_pair_is_made_below_the_minimum_weight():
    assert plan_tasks(corpus(), {"multi": 3, "multi-across": 3}) == []  # 8 is below 30


def test_the_plan_is_the_same_every_time_and_grows_without_renumbering(low_pair_weight, tmp_path):
    pages = corpus()
    counts = {"lookup": 3, "number": 3, "table": 2, "multi": 2}
    plan = plan_tasks(pages, counts)
    assert plan_tasks(pages, counts) == plan
    path = tmp_path / "tasks.jsonl"
    write_tasks(plan, path)
    assert read_tasks(path) == plan
    grown = plan_tasks(pages, counts | {"lookup": 5}, existing=read_tasks(path))
    assert grown[: len(plan)] == plan
    assert [task.id for task in grown[len(plan) :]] == ["d104", "d105"]
    used = [key for task in grown for key in task.pages]
    assert len(used) == len(set(used))


# --- drafting: the calls ---------------------------------------------------------------------

DRAFT_PAGE = ("rbi-90001", 3)
REPLY = {
    "question": "How often must a scheduled commercial bank tell its board about big exposures?",
    "answer": "Every quarter",
    "evidence": [{"document_id": "rbi-90001", "page": 3, "quote": QUOTE}],
}


class DraftProvider:
    """Returns the given answers in turn (the last one repeats); raises any that is an error."""

    def __init__(self) -> None:
        self.answers: list[TextOutput | Exception] = [TextOutput(json.dumps(REPLY), "end_turn")]
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, model: str, request: dict) -> ProviderResult:
        answer = self.answers[min(len(self.calls), len(self.answers) - 1)]
        self.calls.append((model, request))
        if isinstance(answer, Exception):
            raise answer
        return ProviderResult(output=answer, input_tokens=2_000, output_tokens=800)


@pytest.fixture
def fake_provider() -> DraftProvider:
    """Replaces conftest's provider, so make_client builds a client around this one."""
    return DraftProvider()


def draft_pages() -> dict:
    return {
        DRAFT_PAGE: page(*DRAFT_PAGE, f"{FILLER}\n\n{QUOTE}"),
        ("rbi-90001", 9): page("rbi-90001", 9, FILLER),
    }


def test_a_good_reply_becomes_a_candidate(make_client, fake_provider, tmp_path):
    path = tmp_path / "candidates.jsonl"
    task = DraftTask(id="d101", kind="lookup", pages=(DRAFT_PAGE,))
    result = draft([task], draft_pages(), make_client("m3-draft-test"), path, say=lambda _: None)
    assert (result.calls, result.drafted, result.with_problems, result.stopped) == (1, 1, 0, "")
    [candidate] = read_candidates(path)
    assert candidate.item is not None and candidate.problems == ()
    assert (candidate.item.id, candidate.item.type, candidate.item.drafted_by) == (
        "d101",
        "lookup",
        DRAFT_MODEL,
    )
    assert candidate.item.evidence == (Evidence(doc_id="rbi-90001", page=3, quote=QUOTE),)
    assert (candidate.prompt_version, candidate.run_id, candidate.cost_usd) == (
        PROMPT_VERSION,
        "m3-draft-test",
        pytest.approx((2_000 * 0.10 + 800 * 0.50) / 1e6),
    )
    [(model, request)] = fake_provider.calls
    assert model == DRAFT_MODEL and request["system"] == DRAFT_SYSTEM
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert '<page document_id="rbi-90001" page="3"' in request["messages"][0]["content"]
    assert request["messages"][0]["content"].endswith("Write one lookup question.")


@pytest.mark.parametrize(
    "answer, problems",
    [
        (TextOutput("", "refusal"), ["the model stopped with refusal"]),
        (TextOutput("{", "max_tokens"), ["the model stopped with max_tokens"]),
        (
            TextOutput("not json", "end_turn"),
            ["the reply does not fit the format: JSONDecodeError"],
        ),
        (
            TextOutput(json.dumps({"question": "q"}), "end_turn"),
            ["the reply does not fit the format: KeyError"],
        ),
    ],
)
def test_a_reply_without_a_draft_is_stored_with_why(
    make_client, fake_provider, tmp_path, answer, problems
):
    fake_provider.answers = [answer]
    path = tmp_path / "candidates.jsonl"
    task = DraftTask(id="d101", kind="lookup", pages=(DRAFT_PAGE,))
    draft([task], draft_pages(), make_client(), path, say=lambda _: None)
    [candidate] = read_candidates(path)
    assert candidate.item is None and list(candidate.problems) == problems


def test_a_draft_that_breaks_a_rule_is_stored_with_its_problems(
    make_client, fake_provider, tmp_path
):
    reply = REPLY | {
        "question": "What does this section say about board reports?",
        "evidence": [
            {"document_id": "rbi-90001", "page": 9, "quote": "A sentence that the page lacks."}
        ],
    }
    fake_provider.answers = [TextOutput(json.dumps(reply), "end_turn")]
    path = tmp_path / "candidates.jsonl"
    task = DraftTask(id="d501", kind="multi", pages=(DRAFT_PAGE, ("rbi-90001", 9)))
    result = draft([task], draft_pages(), make_client(), path, say=lambda _: None)
    assert result.with_problems == 1
    [candidate] = read_candidates(path)
    assert candidate.item is not None and candidate.item.type == "multi"
    assert list(candidate.problems) == [
        'the question says "this section" instead of naming its scope',
        "a multi item needs at least 2 quotes",
        "quote 1 is not on rbi-90001 p9",
        "a multi item quotes each of the two pages it was given",
    ]


def test_a_quote_from_a_page_not_given_is_a_problem(make_client, fake_provider, tmp_path):
    reply = REPLY | {"evidence": [{"document_id": "rbi-90001", "page": 9, "quote": FILLER[:60]}]}
    fake_provider.answers = [TextOutput(json.dumps(reply), "end_turn")]
    path = tmp_path / "candidates.jsonl"
    draft(
        [DraftTask(id="d101", kind="lookup", pages=(DRAFT_PAGE,))],
        draft_pages(),
        make_client(),
        path,
    )
    [candidate] = read_candidates(path)
    assert list(candidate.problems) == ["quote 1 is from rbi-90001 p9, a page it was not given"]


def test_a_rerun_drafts_only_the_tasks_not_done(make_client, fake_provider, tmp_path):
    path = tmp_path / "candidates.jsonl"
    tasks = [DraftTask(id=f"d10{n}", kind="lookup", pages=(DRAFT_PAGE,)) for n in (1, 2)]
    draft(tasks[:1], draft_pages(), make_client(), path, say=lambda _: None)
    result = draft(tasks, draft_pages(), make_client(), path, say=lambda _: None)
    assert result.calls == 1 and len(fake_provider.calls) == 2
    assert [c.task.id for c in read_candidates(path)] == ["d101", "d102"]


def test_api_errors_write_nothing_and_stop_after_three_in_a_row(
    make_client, fake_provider, tmp_path
):
    fake_provider.answers = [ProviderError("OverloadedError")]
    path = tmp_path / "candidates.jsonl"
    tasks = [DraftTask(id=f"d10{n}", kind="lookup", pages=(DRAFT_PAGE,)) for n in range(1, 6)]
    result = draft(tasks, draft_pages(), make_client(), path, say=lambda _: None)
    assert (result.calls, result.errors, result.drafted) == (3, 3, 0)
    assert result.stopped.startswith("stopped after 3 API errors in a row")
    assert read_candidates(path) == []


def test_the_budget_guard_stops_the_run_before_a_call(make_client, fake_provider, tmp_path):
    tasks = [DraftTask(id="d101", kind="lookup", pages=(DRAFT_PAGE,))]
    result = draft(tasks, draft_pages(), make_client(per_run_cap_usd=0.001), tmp_path / "c.jsonl")
    assert result.stopped.startswith("the budget guard refused the call")
    assert fake_provider.calls == []


def test_the_estimate_prices_every_task_at_expected_and_maximum_output():
    pages = draft_pages()
    tasks = [DraftTask(id=f"d10{n}", kind="lookup", pages=(DRAFT_PAGE,)) for n in (1, 2)]
    cost = estimate_drafts(tasks, pages)
    tokens = golden.estimate_draft_tokens(tasks[0], pages)
    assert (cost.calls, cost.input_tokens) == (2, 2 * tokens)
    assert cost.worst_usd == pytest.approx(2 * (tokens * 0.10 + DRAFT_MAX_TOKENS * 0.50) / 1e6)
    assert cost.expected_usd < cost.worst_usd


def test_without_settings_there_is_no_client_and_the_variable_is_named(ledger, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "BUDGET_TOTAL_USD", "BUDGET_PER_RUN_USD"):
        monkeypatch.delenv(name, raising=False)
    client, why = draft_client(ledger, "m3-draft-test")
    assert client is None and "ANTHROPIC_API_KEY" in why


def test_the_client_is_capped_at_the_drafting_limit(ledger, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("BUDGET_TOTAL_USD", "5")
    monkeypatch.setenv("BUDGET_PER_RUN_USD", "2")
    client, why = draft_client(ledger, "m3-draft-test")
    assert client is not None and why == ""
    assert client.guard.per_run_cap_usd == DRAFT_CAP_USD == 0.50


# --- review ----------------------------------------------------------------------------------

TODAY = date(2026, 12, 17)


class Script:
    """A terminal that types the given answers in turn and keeps what was shown, as plain text."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.shown: list[str] = []

    def ask(self, prompt: str) -> str:
        return self.answers.pop(0)  # an unexpected prompt runs out of answers and fails the test

    def show(self, markup: str) -> None:
        self.shown.append(Text.from_markup(markup).plain)

    @property
    def terminal(self) -> Terminal:
        return Terminal(self.ask, self.show)

    @property
    def text(self) -> str:
        return "\n".join(self.shown)


def review_pages() -> dict:
    """Pages 3 and 9 of rbi-90001 and rbi-90002. Page 3 has QUOTE, a table, vision formulas."""
    pages = {}
    for document in ("rbi-90001", "rbi-90002"):
        pages[(document, 3)] = page(document, 3, f"{FILLER}\n\n{QUOTE}\n\n{TABLE}", "vision")
        pages[(document, 9)] = page(document, 9, f"{FILLER}\n\n{QUOTE}")
    return pages


def candidate(item: GoldenItem) -> Candidate:
    """A drafted candidate holding the item."""
    task = DraftTask(id=item.id, kind=item.type, pages=tuple(sorted(item.pages)))
    return Candidate(
        task=task,
        prompt_version=PROMPT_VERSION,
        model=DRAFT_MODEL,
        run_id="m3-draft-test",
        input_tokens=1,
        output_tokens=1,
        cost_usd=0.0,
        stop_reason="end_turn",
        item=item,
    )


def run_review(tmp_path, candidates, *answers) -> tuple[dict, Script]:
    script = Script(*answers)
    path = tmp_path / "review.jsonl"
    review(candidates, review_pages(), path, tmp_path / "raw", script.terminal, TODAY)
    assert script.answers == [], "answers left over"
    return read_decisions(path), script


def test_a_full_checklist_accepts_and_verifies_the_item(tmp_path):
    decisions, script = run_review(
        tmp_path, [candidate(make_item("d101"))], "a", "y", "y", "y", "y"
    )
    decision = decisions["d101"]
    assert (decision.action, decision.edited, decision.checklist) == ("accept", False, (True,) * 4)
    assert decision.item == make_item("d101", verified_by="owner", verified_on=TODAY)
    assert "PDF: data/raw/rbi-90001.pdf page 3 · file://" in script.text
    assert "✓ quote 1, rbi-90001 p3" in script.text and "Q: How often must" in script.text
    assert FORMULA_REMINDER in script.text  # page 3 is a vision page
    assert "No candidate left to review." in script.text


def test_a_no_blocks_accepting_and_becomes_the_reason_to_reject(tmp_path):
    decisions, script = run_review(tmp_path, [candidate(make_item("d101"))], "a", "y", "n", "r", "")
    decision = decisions["d101"]
    assert (decision.action, decision.checklist, decision.reason) == (
        "reject",
        (True, False),
        CHECKLIST[1],
    )
    assert f"Not accepted: {CHECKLIST[1]}" in script.text


def test_an_item_with_a_problem_is_edited_then_accepted(tmp_path):
    item = make_item("d101", question="What does this direction say about board reports?")
    new_question = "How often must a scheduled commercial bank report large exposures to its board?"
    answers = ["a", "e", new_question, "", "", "", "", "", "a", "y", "y", "y", "y"]
    decisions, script = run_review(tmp_path, [candidate(item)], *answers)
    assert 'Can\'t accept: the question says "this direction"' in script.text
    decision = decisions["d101"]
    assert decision.action == "accept" and decision.edited
    assert decision.item is not None and decision.item.question == new_question


def test_an_edit_can_replace_delete_and_add_quotes():
    item = make_item("d501", "multi", (("rbi-90001", 3, QUOTE), ("rbi-90001", 9, QUOTE)))
    new_quote = FILLER[:40].strip()  # typed text is stripped
    script = Script("", "", "", new_quote, "-", "rbi-90002 9", QUOTE, "", "checked twice")
    changed = edit(item, script.terminal)
    assert [(e.doc_id, e.page, e.quote) for e in changed.evidence] == [
        ("rbi-90001", 3, new_quote),
        ("rbi-90002", 9, QUOTE),
    ]
    assert changed.notes == "checked twice" and changed.question == item.question


def test_an_edit_that_breaks_the_format_changes_nothing():
    item = make_item("d101")
    script = Script("", "", "summary", "", "", "")
    assert edit(item, script.terminal) == item
    assert "Not changed: type does not fit the format." in script.text


def test_skip_and_quit_record_nothing_so_review_resumes(tmp_path):
    first = candidate(make_item("d101"))
    second = candidate(
        make_item("d102", question="Which board committee must review exposures quarterly?")
    )
    decisions, _ = run_review(tmp_path, [first, second], "s", "q")
    assert decisions == {}
    decisions, _ = run_review(tmp_path, [first, second], "r", "too easy", "a", "y", "y", "y", "y")
    assert {key: d.action for key, d in decisions.items()} == {"d101": "reject", "d102": "accept"}
    assert decisions["d101"].reason == "too easy"
    decisions, script = run_review(tmp_path, [first, second])
    assert "No candidate left to review." in script.text


def test_a_candidate_without_room_is_passed_over(tmp_path, monkeypatch):
    monkeypatch.setitem(golden.QUOTAS, "lookup", 1)
    first = candidate(make_item("d101"))
    second = candidate(
        make_item("d102", question="Which board committee must review exposures quarterly?")
    )
    decisions, script = run_review(tmp_path, [first, second], "a", "y", "y", "y", "y")
    assert list(decisions) == ["d101"]
    assert "d102: passed over, the lookup quota (1) is full." in script.text

    monkeypatch.setattr(golden, "MAX_PER_DOCUMENT", 1)
    number = candidate(make_item("d201", "number", answer="90 days"))
    _, script = run_review(tmp_path, [first, second, number])
    assert "d201: passed over, rbi-90001 already has 1 questions." in script.text


def test_a_near_duplicate_of_a_kept_question_is_shown(tmp_path):
    first = candidate(make_item("d101"))
    twin = candidate(make_item("d201", "number", answer="90 days"))
    _, script = run_review(tmp_path, [first, twin], "a", "y", "y", "y", "y", "q")
    assert "near duplicate of d101 (1.00)" in script.text


def test_a_search_is_shown_and_kept_in_the_notes(tmp_path):
    answers = ["search board quarter", 'search "board every month"', "a", "y", "y", "y", "y"]
    decisions, script = run_review(tmp_path, [candidate(make_item("d101"))], *answers)
    assert "Pages holding board quarter: 4" in script.text
    assert "rbi-90001 p3 · Title: …" in script.text
    notes = 'searched: board quarter (4 hits); "board every month" (0 hits)'
    assert decisions["d101"].item.notes == notes


def test_search_needs_every_word_and_keeps_a_quoted_phrase_whole():
    pages = review_pages()
    assert len(search_pages(pages, "BOARD quarter")) == 4
    page_3 = [("rbi-90001", 3), ("rbi-90002", 3)]  # the pages with the gold loans table
    assert [key for key, _ in search_pages(pages, '"every quarter" gold')] == page_3
    assert search_pages(pages, '"quarter every"') == []
    [(key, snippet), *_] = search_pages(pages, "gold")
    assert key == ("rbi-90001", 3) and "Gold loans" in snippet


def test_the_owner_writes_an_unanswerable_question_after_a_search(tmp_path):
    path = tmp_path / "review.jsonl"
    question = "What is the longest tenure for a gold loan given by a small finance bank?"
    script = Script(question, "", "The directions do not say.", "gold tenure", "", "", "y", "y")
    decision = add(review_pages(), path, script.terminal, TODAY)
    assert decision is not None and decision == read_decisions(path)["o001"]
    item = decision.item
    assert (item.id, item.type, item.answerable, item.evidence) == (
        "o001",
        "unanswerable",
        False,
        (),
    )
    assert (item.drafted_by, item.verified_by, item.verified_on) == ("owner", "owner", TODAY)
    assert item.notes == "searched: gold tenure (0 hits)"
    assert decision.checklist == (True, True)


def test_an_unanswerable_question_is_not_saved_without_a_search(tmp_path):
    path = tmp_path / "review.jsonl"
    script = Script(
        "What is the longest tenure for a gold loan given by a small finance bank?", "", "No.", ""
    )
    assert add(review_pages(), path, script.terminal, TODAY) is None
    assert "needs a search first" in script.text and not path.exists()


def test_owner_ids_count_up():
    decisions = {"d101": None, "o001": None, "o003": None}
    assert next_owner_id(decisions) == "o004"  # type: ignore[arg-type]
    assert next_owner_id({}) == "o001"


def test_highlighting_escapes_markup_and_reverses_each_quote():
    marked = highlighted(
        "Rule [a] applies to\nall banks. Gold loans too.", ["applies to all", "Gold loans"]
    )
    assert (
        marked
        == "Rule \\[a] [reverse]applies to\nall[/reverse] banks. [reverse]Gold loans[/reverse] too."
    )
    assert Text.from_markup(marked).plain == "Rule [a] applies to\nall banks. Gold loans too."


# --- the final set ---------------------------------------------------------------------------


def test_splits_are_seeded_and_stratified_by_type():
    items = [item.model_copy(update={"split": None}) for item in valid_set()]
    split = assign_splits(items)
    test = Counter(item.type for item in split if item.split == "test")
    assert test == {
        "lookup": 4,
        "number": 3,
        "table": 2,
        "formula": 2,
        "multi": 3,
        "unanswerable": 1,
    }
    assert Counter(item.split for item in split) == {"dev": 35, "test": 15}
    assert assign_splits(list(reversed(items))) == list(reversed(split))
    assert assign_splits(items, seed=1) != split


def final_pages() -> dict:
    """Pages 3, 4 and 9 of valid_set()'s 25 documents; page 3 is a formula page with a table."""
    pages = {}
    for document in DOCUMENTS:
        pages[(document, 3)] = page(document, 3, f"{QUOTE}\n\n{TABLE}", "vision")
        for number in (4, 9):
            pages[(document, number)] = page(document, number, QUOTE)
    return pages


def write_decisions(items: list[GoldenItem], path) -> None:
    for item in items:
        action = "add" if item.drafted_by == "owner" else "accept"
        undecided = item.model_copy(update={"split": None})
        append_decision(Decision(id=item.id, action=action, item=undecided, on=TODAY), path)


def test_finalize_writes_the_set_and_its_lock_only_when_all_is_sound(tmp_path):
    decisions = tmp_path / "review.jsonl"
    golden_path, lock_path = tmp_path / "golden.jsonl", tmp_path / "test.lock"
    items = valid_set()
    write_decisions(items[1:], decisions)
    problems = finalize(decisions, final_pages(), golden_path, lock_path)
    assert "lookup: 11 items, the quota is 12" in problems
    assert not golden_path.exists() and not lock_path.exists()

    write_decisions(items[:1], decisions)
    assert finalize(decisions, final_pages(), golden_path, lock_path) == []
    written = read_golden(golden_path)
    assert [item.id for item in written] == sorted(item.id for item in items)
    assert Counter(item.split for item in written) == {"dev": 35, "test": 15}
    assert read_lock(lock_path) == lock_digest(written)


def test_a_rejection_after_an_accept_takes_the_item_out(tmp_path):
    path = tmp_path / "review.jsonl"
    item = make_item("d101", **VERIFIED)
    append_decision(Decision(id="d101", action="accept", item=item, on=TODAY), path)
    append_decision(Decision(id="d101", action="reject", reason="changed my mind", on=TODAY), path)
    assert kept_items(read_decisions(path)) == []


def test_relock_follows_a_deliberate_change_and_refuses_a_broken_set(tmp_path):
    golden_path, lock_path = tmp_path / "golden.jsonl", tmp_path / "test.lock"
    items = valid_set()
    write_golden(items, golden_path)
    write_lock(items, lock_path)
    test = next(index for index, item in enumerate(items) if item.split == "test")
    changed = replace(items, test, answer="16 days")
    write_golden(changed, golden_path)
    digest, problems = relock(golden_path, lock_path)
    assert problems == [] and digest == read_lock(lock_path) == lock_digest(changed)

    write_golden(replace(changed, 1, id="d001"), golden_path)
    digest, problems = relock(golden_path, lock_path)
    assert (digest, problems) == ("", ["id d001 is used 2 times"])
    assert read_lock(lock_path) == lock_digest(changed)


# --- the report ------------------------------------------------------------------------------


def test_wording_overlap_is_the_share_of_question_words_in_the_quotes():
    quote = "Banks shall report large exposures to the board every quarter."
    item = make_item("d101", evidence=(("rbi-90001", 3, quote),))
    question = "How often do banks report large exposures to their board?"  # often: not quoted
    assert content_words(question) == {"often", "bank", "report", "large", "exposure", "board"}
    assert wording_overlap(item.model_copy(update={"question": question})) == pytest.approx(5 / 6)
    copied = item.model_copy(update={"question": "Banks shall report large exposures when?"})
    assert wording_overlap(copied) == 1.0
    unanswerable = make_item("o001", "unanswerable", ())
    assert wording_overlap(unanswerable) is None


def test_the_overlap_table_gives_quartiles_and_the_share_under_a_half():
    quote = "alpha beta gamma delta epsilon zeta eta theta iota kappa"  # no stopwords
    questions = ["alpha beta", "alpha zulu", "alpha yankee xray whisky", "victor uniform"]
    items = [
        make_item(f"d10{n}", evidence=(("rbi-90001", 3, quote),), question=question)
        for n, question in enumerate(questions)
    ]  # overlaps 1.0, 0.5, 0.25, 0.0
    assert overlap_rows(items)[0] == [
        "all",
        4,
        "0.00",
        "0.19",
        "0.38",
        "0.62",
        "1.00",
        "2 of 4 (50%)",
    ]
    assert overlap_rows(items[:1]) == [
        ["all", 1, *["1.00"] * 5, "0 of 1 (0%)"],
        ["lookup", 1, *["1.00"] * 5, "0 of 1 (0%)"],
    ]
    histogram = dict(overlap_histogram(items))
    assert (histogram["[0.0, 0.1)"], histogram["[0.2, 0.3)"], histogram["[0.5, 0.6)"]) == (1, 1, 1)
    assert histogram["[0.9, 1.0]"] == 1 and sum(histogram.values()) == 4


def call(status: str, cost: float) -> CallRecord:
    return CallRecord(
        run_id="m3-draft-test",
        provider="anthropic",
        model=DRAFT_MODEL,
        input_tokens=2_000,
        output_tokens=800,
        cost_usd=cost,
        latency_ms=1,
        status=status,  # type: ignore[arg-type]
        timestamp="2026-12-16T00:00:00Z",
    )


def spot_check(name: str, result: str = "correct") -> SpotCheck:
    return SpotCheck(
        id=name,
        checked_by="owner",
        checked_on=date(2026, 12, 16),
        method="PDF page, quote found, answer matches",
        result=result,  # type: ignore[arg-type]
    )


def test_spot_checks_are_read_from_their_file_and_none_without_one(tmp_path):
    path = tmp_path / "spot_check.jsonl"
    assert read_spot_checks(path) == []
    lines = [
        spot_check("d101").model_dump_json(),
        "",
        spot_check("d102", "wrong").model_dump_json(),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert [(check.id, check.result) for check in read_spot_checks(path)] == [
        ("d101", "correct"),
        ("d102", "wrong"),
    ]
    with pytest.raises(ValidationError):
        SpotCheck.model_validate({**spot_check("d101").model_dump(), "result": "fine"})


def test_a_spot_check_must_name_an_item_of_the_set_once():
    items = valid_set()
    known = items[0].id
    checks = [spot_check(known), spot_check(known), spot_check("d999")]
    assert spot_check_problems(items, checks) == [
        "spot check of d999, which is not in the set",
        f"{known} is spot-checked 2 times",
    ]


def test_the_report_names_the_spot_check_of_the_test_split():
    items = valid_set()
    test = sorted(item.id for item in items if item.split == "test")
    page = golden_report(items, [], {}, [], "abc123", [spot_check(name) for name in test])
    assert (
        f"- Spot-checked by the owner: the {len(test)} test questions on 2026-12-16 (PDF page, "
        "quote found, answer matches), all correct; one line each in "
        "`data/golden/spot_check.jsonl`" in page
    )
    assert f"no banking expert did. The owner then spot-checked the {len(test)} test" in page
    some = golden_report(items, [], {}, [], "abc123", [spot_check(test[0], "wrong")])
    assert "the owner: 1 question on 2026-12-16" in some and "0 of 1 correct" in some
    assert "Spot-checked" not in golden_report(items, [], {}, [], "abc123")


def test_the_report_counts_the_set_the_drafts_and_the_review():
    items = valid_set()
    drafts = [candidate(make_item(f"d10{n}")) for n in range(1, 6)]
    drafts.append(
        drafts[0].model_copy(
            update={
                "task": drafts[0].task.model_copy(update={"id": "d106"}),
                "problems": ("quote 1 is not on rbi-90001 p3",),
            }
        )
    )
    drafts.append(
        drafts[0].model_copy(
            update={"task": drafts[0].task.model_copy(update={"id": "d107"}), "item": None}
        )
    )
    decisions = {
        "d101": Decision(id="d101", action="accept", item=items[0], on=TODAY),
        "d102": Decision(id="d102", action="accept", item=items[1], edited=True, on=TODAY),
        "d103": Decision(id="d103", action="reject", reason=CHECKLIST[1], on=TODAY),
        "d104": Decision(id="d104", action="reject", reason="too easy", on=TODAY),
        "o001": Decision(id="o001", action="add", item=items[-1], on=TODAY),
    }
    calls = [call("ok", 0.001)] * 7 + [call("error", 0.0)]
    page = golden_report(items, drafts, decisions, calls, "abc123")
    assert page == golden_report(items, drafts, decisions, calls, "abc123")
    assert "| lookup | 8 | 4 | 12 |" in page and "| **total** | 35 | 15 | 50 |" in page
    assert "Multi questions: 6 join two sections of one document" in page
    assert "25 documents are cited" in page and "| rbi-90001 |" in page
    assert "| 8 | 1 | 16,000 | 6,400 | 0.0070 |" in page
    assert f"| {PROMPT_VERSION} | 7 | 2 |" in page  # d101 and d102 accepted
    assert (
        "Tasks drafted: 7; with a draft: 6; without one (refused, cut off or unreadable): 1" in page
    )
    assert "Drafts with a quote not on its page: 1 of 6 (17%)" in page
    assert "| 6 | 1 | 1 | 2 | 2 |" in page  # kept as drafted, after an edit, rejected, not reviewed
    assert f"| {CHECKLIST[1]} | 1 |" in page and "| too easy | 1 |" in page
    assert (
        "uncertain by about ±14 percentage points" in page
        and "test questions, by about ±25" in page
    )
    assert "written for the set, not drafted from a sampled page: 1 (1 unanswerable)." in page
    assert "Decisions made by: owner (5)." in page
    assert "- Written by: claude-haiku-5-5 (45), owner (5)" in page
    assert "- Checked against the PDFs by: owner (50)" in page
    assert "| all | 45 |" in page  # the 5 unanswerable items have no overlap
    assert "abc123" in page and "2026" not in page


# --- drafting: what v1's drafts taught -------------------------------------------------------

CONTENTS = "\n".join(
    f"|**{letter}. Part {letter}** ...................................... {n}|"
    for n, letter in enumerate("ABCD", start=2)
)


def test_a_contents_page_is_not_a_table_page_and_is_never_drafted_from(low_pair_weight):
    pages = corpus()
    for d in range(6):
        pages[(f"rbi-9000{d}", 1)] = page(
            f"rbi-9000{d}", 1, f"{FILLER}\n\n|a|b|\n|---|---|\n{CONTENTS}"
        )
    assert golden.page_kind(pages[("rbi-90000", 1)]) == "contents"
    assert golden.page_kind(pages[("rbi-90000", 7)]) == "table"
    tasks = plan_tasks(pages, {"lookup": 30, "table": 6})
    assert all(key[1] != 1 for task in tasks for key in task.pages)


def test_a_word_in_many_documents_is_no_key_term():
    pages = {}
    for d in range(golden.KEY_TERM_DOCUMENTS + 1):
        document = f"rbi-9000{d}"
        pages[(document, 1)] = page(document, 1, f"{FILLER} forfeiture")
        for number in range(2, 56):  # 220 pages: a word on 4 of them is within KEY_TERM_SHARE
            pages[(document, number)] = page(document, number, FILLER)
    pages[("rbi-90000", 2)] = page("rbi-90000", 2, f"{FILLER} mudra")
    pages[("rbi-90001", 2)] = page("rbi-90001", 2, f"{FILLER} mudra")
    terms = golden.KeyTerms(pages)
    assert "mudra" in terms.weight  # on 2 pages of 2 documents
    assert int(golden.KEY_TERM_SHARE * len(pages)) == 4  # so only its 4 documents rule it out
    assert "forfeiture" not in terms.weight  # on 4 pages, one in each of 4 documents


def test_each_prompt_version_keeps_its_text():
    assert PROMPT_VERSION == "m3-draft-v2"
    assert golden.PROMPTS["m3-draft-v2"] == DRAFT_SYSTEM
    v1 = golden.PROMPTS["m3-draft-v1"]
    assert "Never ask about the document itself" not in v1 and "in digits" not in v1
    assert "Never ask about the document itself" in DRAFT_SYSTEM
    assert "name the direction in the question" in DRAFT_SYSTEM
    assert "3 years, not three years" in DRAFT_SYSTEM


def test_rejection_reasons_are_grouped_by_kind():
    assert golden.rejection_reason(CHECKLIST[2] + " Only one condition is quoted.") == CHECKLIST[2]
    assert golden.rejection_reason("asks about the document itself (contents page)") == (
        "asks about the document itself"
    )
    assert golden.rejection_reason("not a multi question. One page holds it all.") == (
        "not a multi question"
    )
    assert golden.rejection_reason("") == "no reason given"


# --- the committed golden set ----------------------------------------------------------------


def test_the_committed_golden_set_keeps_every_rule_and_its_lock():
    # Its quotes are found on their pages by the reproduce step: CI's unit tests have no pages.
    folder = Path(__file__).resolve().parents[1] / "data" / "golden"
    items = read_golden(folder / "golden.jsonl")
    assert check_set(items) == []
    assert lock_digest(items) == read_lock(folder / "test.lock")


def test_the_committed_spot_check_covers_the_test_split_once():
    folder = Path(__file__).resolve().parents[1] / "data" / "golden"
    items, checks = (
        read_golden(folder / "golden.jsonl"),
        read_spot_checks(folder / "spot_check.jsonl"),
    )
    assert spot_check_problems(items, checks) == []
    assert {check.id for check in checks} == {item.id for item in items if item.split == "test"}

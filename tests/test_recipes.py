"""Repair recipes, with made-up pages: no model, no cache and no network."""

import dataclasses
import hashlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_vision import DAMAGED, GOOD, HAIKU, PROSE, V1, make_parsed

from rag_eval.recipes import (
    Recipe,
    follow,
    make_steps,
    read_recipes,
    rebuild_answers,
    updated_recipes,
    write_recipes,
)
from rag_eval.vision import (
    RECIPE_RUN,
    ManifestEntry,
    VisionCache,
    escalate,
    render_repair_section,
    updated_manifest,
)


def listed(answer: str, page: int = 1) -> ManifestEntry:
    """An answer -> its manifest entry for the sample document."""
    parsed, _ = make_parsed([DAMAGED])
    digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    return ManifestEntry(
        "rbi-90001", page, parsed.document.sha256, HAIKU, V1, "m2-guard-v5", digest
    )


@pytest.mark.parametrize(
    ("page", "answer"),
    [
        (DAMAGED, GOOD),
        (DAMAGED, f"```markdown\n{GOOD}\n```\n"),
        ("a  b\n\nc", "a b\nc"),
        ("₹𝑀𝑀 is ρ", r"₹$M$ is $\rho$"),
        ("same", "same"),
        ("", "new"),
        ("old", ""),
    ],
)
def test_the_steps_rebuild_the_answer_exactly(page, answer):
    assert follow(make_steps(page, answer), page) == answer


def test_a_recipe_holds_the_new_text_only(tmp_path):
    recipe = Recipe("rbi-90001", 1, make_steps(DAMAGED, GOOD))
    path = tmp_path / "vision_recipes.jsonl"
    write_recipes([recipe], path)
    assert read_recipes(path) == [recipe]
    stored = path.read_text(encoding="utf-8")
    assert "frac" in stored
    assert not any(word in stored for word in ("exposure", "mitigation", "quarter"))


def test_a_clone_without_a_cache_or_a_key_gets_the_same_page(tmp_path, ledger):
    parsed, content = make_parsed([PROSE, DAMAGED])
    recipes = [Recipe("rbi-90001", 2, make_steps(DAMAGED, GOOD))]
    manifest = [dataclasses.replace(listed(GOOD, page=2), pdf_sha256=parsed.document.sha256)]
    rebuilt, failed = rebuild_answers([parsed], recipes, manifest)
    cache = VisionCache(tmp_path / "vision_cache.jsonl")
    for answer in rebuilt:
        cache.lend(answer)
    result = escalate([parsed], cache, lambda _: content, None, "no key")
    record = result.documents[0].records[1]
    assert (record.repair, record.text, failed, result.api_calls) == ("vision", GOOD, [], 0)
    assert not cache.path.exists()  # the rebuilt answer is never stored as a paid one

    # The run writes the same manifest and recipes again, and says that nothing was paid.
    assert updated_manifest([parsed], result, manifest) == manifest
    assert updated_recipes([parsed], result, recipes) == recipes
    section = render_repair_section([parsed], [], result, ledger)
    assert "1 answers were rebuilt from `data/vision_recipes.jsonl` without a call." in section


@pytest.mark.parametrize("what", ["other text", "other answer", "other pdf"])
def test_anything_but_the_accepted_answer_is_refused(what):
    parsed, _ = make_parsed([DAMAGED])
    recipe, entry = Recipe("rbi-90001", 1, make_steps(DAMAGED, GOOD)), listed(GOOD)
    if what == "other text":  # the parser gives something else on this machine
        record = dataclasses.replace(parsed.records[0], text=f"x{DAMAGED}")
        parsed = dataclasses.replace(parsed, records=[record])
    elif what == "other answer":  # the recipe was edited
        recipe = Recipe("rbi-90001", 1, make_steps(DAMAGED, GOOD.replace("4", "3")))
    else:
        entry = dataclasses.replace(entry, pdf_sha256="0" * 64)
    assert rebuild_answers([parsed], [recipe], [entry]) == ([], ["rbi-90001 p1"])


def test_a_paid_answer_wins_over_a_rebuilt_one(tmp_path):
    parsed, _ = make_parsed([DAMAGED])
    recipe = Recipe("rbi-90001", 1, make_steps(DAMAGED, GOOD))
    [rebuilt], _ = rebuild_answers([parsed], [recipe], [listed(GOOD)])
    assert rebuilt.run_id == RECIPE_RUN
    cache = VisionCache(tmp_path / "vision_cache.jsonl")
    cache.add(dataclasses.replace(rebuilt, run_id="paid"))
    cache.lend(rebuilt)
    assert [entry.run_id for entry in cache.entries()] == ["paid"]
    assert len(cache.path.read_text(encoding="utf-8").splitlines()) == 1


def test_a_page_that_no_longer_needs_vision_loses_its_recipe(tmp_path):
    empty = VisionCache(tmp_path / "none.jsonl")
    old = [Recipe("rbi-90001", 1, ("x",))]
    for text, kept in ((PROSE, []), (DAMAGED, old)):
        parsed, content = make_parsed([text])
        result = escalate([parsed], empty, lambda _, pdf=content: pdf, None, "no key")
        assert updated_recipes([parsed], result, old) == kept


def test_the_file_is_one_readable_line_per_page(tmp_path):
    path = tmp_path / "vision_recipes.jsonl"
    write_recipes([Recipe("b", 1, ((0, 2), "ρ")), Recipe("a", 2, ("x",))], path)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"document_id": "a", "page": 2, "steps": ["x"]},
        {"document_id": "b", "page": 1, "steps": [[0, 2], "ρ"]},
    ]


# --- properties (Hypothesis) ---------------------------------------------------------------------


@given(page=st.text(max_size=200), answer=st.text(max_size=200))
def test_a_recipe_turns_its_page_into_its_answer_whatever_the_texts(page, answer):
    assert follow(make_steps(page, answer), page) == answer


# str.splitlines() also breaks lines at these three, and json.dumps(ensure_ascii=False) writes them
# unescaped, so read_recipes can't read a recipe that holds one (the known bug below).
LINE_BREAKS_JSON_KEEPS = "\x85\u2028\u2029"
READABLE = st.text(st.characters(exclude_characters=LINE_BREAKS_JSON_KEEPS), max_size=200)


@given(page=READABLE, answer=READABLE)
def test_a_recipe_still_works_after_the_file_round_trip(tmp_path_factory, page, answer):
    path = tmp_path_factory.mktemp("recipes") / "vision_recipes.jsonl"
    write_recipes([Recipe("rbi-90001", 1, make_steps(page, answer))], path)
    [recipe] = read_recipes(path)
    assert follow(recipe.steps, page) == answer


# Found by Hypothesis on random examples (shrunk to page='', answer='\x85'). Not fixed here: the
# branch makes no behaviour change. strict=True: once fixed, this test fails until the mark goes.
@pytest.mark.xfail(
    strict=True,
    raises=json.JSONDecodeError,
    reason="known bug: read_recipes splits lines with str.splitlines()",
)
@pytest.mark.parametrize("separator", list(LINE_BREAKS_JSON_KEEPS))
def test_a_recipe_holding_a_unicode_line_break_can_be_read_back(tmp_path, separator):
    path = tmp_path / "vision_recipes.jsonl"
    recipe = Recipe("rbi-90001", 1, (f"before{separator}after",))
    write_recipes([recipe], path)
    assert read_recipes(path) == [recipe]

"""The reproduce script: what counts as the same, and what it shows. It runs no real step here."""

import importlib.util
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest
from rich.console import Console

from rag_eval.reproduce import (
    Fact,
    compare,
    different_pages,
    fingerprints,
    read_baseline,
    read_document_line,
    read_facts,
    write_baseline,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script():
    """scripts/reproduce.py as a module."""
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["reproduce"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    yield module
    del sys.modules["reproduce"]


@pytest.fixture(autouse=True)
def not_on_github(monkeypatch):
    """Tests also run on GitHub: a test's made-up verdict must never reach the real run's page."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


# --- comparing -------------------------------------------------------------------------------


def test_only_two_equal_values_are_the_same():
    facts = (Fact("a", "A"), Fact("b", "B"), Fact("c", "C"), Fact("d", "D", must_match=False))
    rows = compare(facts, {"a": 1, "b": 2, "d": 3}, {"a": 1, "b": 9, "c": 4})
    assert [row.verdict for row in rows] == ["same", "different", "missing", "info"]


def test_the_lines_of_the_parse_script_are_read():
    line = (
        "rbi-13159: 414 pages, 822,497 chars, 0 low_text, removed 0 repeated + 413 page-number "
        "lines, 8 damaged [996s]"
    )
    done = read_document_line(line)
    assert (done.document_id, done.pages, done.chars, done.damaged) == ("rbi-13159", 414, 822497, 8)
    assert read_document_line("Vision: 0 API calls, 35 cache hits, 0 pages flagged") is None
    assert read_facts("Vision: 0 API calls, 35 cache hits, 1 pages flagged") == {
        "calls": 0,
        "flagged": 1,
    }
    assert read_facts("Glyph repair: 2 of 37 pages fixed, the others go to vision") == {
        "glyphs_fixed": 2,
        "after_text_repair": 37,
    }
    assert read_facts("Recipes: 35 answers rebuilt and equal to the manifest, 0 not") == {
        "recipes": 35
    }
    assert read_facts("37 documents, 2641 pages, 4,811,660 chars (~1 tokens)")["chars"] == 4811660
    assert read_facts("anything else") == {}


def test_one_changed_character_is_found_on_its_page(tmp_path):
    path = tmp_path / "pages.jsonl"

    def written(*texts: str) -> dict[str, list[str]]:
        lines = [json.dumps({"document_id": "d1", "text": text}) for text in texts]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return fingerprints(path)

    built = written("one", "two", "three")
    assert different_pages(written("one", "two", "three"), built) == []
    assert different_pages(written("one", "twø", "three"), built) == [("d1", 2)]
    assert different_pages(written("one", "two"), built) == [("d1", 3)]
    assert different_pages({}, built) == [("d1", 1), ("d1", 2), ("d1", 3)]


def test_baseline_round_trip(tmp_path):
    path = tmp_path / "baseline.json"
    assert read_baseline(path) == {}
    write_baseline({"b": {"x": 1}, "a": "ρ"}, path)
    assert read_baseline(path) == {"a": "ρ", "b": {"x": 1}}


def test_the_readme_lists_every_step(script):
    # Anyone who clones the repo reads the steps there: a new step must be added to the table.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme[readme.index("## Reproduce our results") : readme.index("### When you add")]
    for step in script.STEPS:
        assert f"| {step.title} | {step.module.split(' ')[0]} |" in table, step.title


# --- the script ------------------------------------------------------------------------------


def make_run(script, built=None, answers=None):
    """A run whose console is recorded; `answers` are typed in turn, None means no terminal."""
    console = Console(record=True, width=120, file=io.StringIO())
    run = script.Run(console, built or {}, {}, interactive=answers is not None)
    typed = list(answers or [])
    run.ask = lambda prompt, hidden=False: typed.pop(0)
    return run


def golden_pages(script, path, leave_out=""):
    """A pages file made of the committed quotes alone (no other RBI text), without the first
    quote of the item named by leave_out."""
    texts = defaultdict(list)
    for item in script.read_golden(script.GOLDEN):
        for number, evidence in enumerate(item.evidence):
            quotes = texts[evidence.doc_id, evidence.page]  # the page stays, even if empty
            if (item.id, number) != (leave_out, 0):
                quotes.append(evidence.quote)
    # Every page has a table row and a vision repair, so formula and table items find their kind.
    lines = [
        json.dumps(
            {
                "document_id": document,
                "page": number,
                "title": "Title",
                "citation_url": "https://example.org",
                "text": "\n\n".join([*quotes, "|---|"]),
                "chars": 1,
                "low_text": False,
                "repair": "vision",
                "damage": 0,
            }
        )
        for (document, number), quotes in texts.items()
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_golden_step_finds_each_quote_and_names_a_missing_one(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "PAGES", tmp_path / "pages.jsonl")
    golden_pages(script, script.PAGES)
    facts = script.golden(make_run(script))
    assert facts["problems"] == 0 and facts["found"] == facts["quotes"] > 0
    assert (facts["items"], facts["test"]) == (50, 15)

    first = next(item for item in script.read_golden(script.GOLDEN) if item.evidence)
    golden_pages(script, script.PAGES, leave_out=first.id)
    (tmp_path / "test.lock").write_text("0" * 64 + "\n", encoding="utf-8")
    monkeypatch.setattr(script, "GOLDEN_LOCK", tmp_path / "test.lock")
    run = make_run(script)
    changed = script.golden(run)
    assert changed["found"] == facts["found"] - 1 and changed["problems"] == 2
    shown = run.console.export_text()
    assert (
        f"{first.id}: quote 1 is not on" in shown and "differ from data/golden/test.lock" in shown
    )


def test_a_key_is_reported_as_set_but_never_shown(script, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "very-secret-value")
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    run = make_run(script)
    facts = script.this_computer(run)
    text = run.console.export_text()
    assert "ANTHROPIC_API_KEY is set" in text and "VOYAGE_API_KEY is not set" in text
    assert "very-secret-value" not in text + str(facts)


def test_a_failing_command_stops_the_step_and_shows_its_last_lines(script):
    with pytest.raises(script.StepFailed, match="the reason"):
        list(script.command_lines("-c", "print('the reason'); raise SystemExit(3)"))
    assert list(script.command_lines("-c", "print('₹ ρ')")) == ["₹ ρ"]


def fake_check(key):
    return None if key.get_secret_value() == "good-key" else "Anthropic does not accept this key."


ESTIMATE = (
    "Vision estimate: 2 pages, 2 to send: ~9,000 input + ~2,000 output tokens, ~$0.004 if each "
    "next answer passes, at most $0.310 if every page climbs to the last model"
)


@pytest.fixture
def paid(script, monkeypatch, tmp_path):
    """Fake parse runs: 2 pages flagged without a key, 0 with one. Records each command."""
    monkeypatch.setattr(script, "ROOT", tmp_path)  # an empty ledger
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        script,
        "check_key",
        lambda key: (
            None if key.get_secret_value() == "good-key" else "Anthropic does not accept this key."
        ),
    )
    commands = []

    def lines(*command, secrets=None):
        commands.append((command, secrets))
        if "--no-vision" in command:
            return iter([ESTIMATE, "Vision: 0 API calls, 35 cache hits, 2 pages flagged"])
        return iter(["Vision: 2 API calls, 35 cache hits, 0 pages flagged"])

    monkeypatch.setattr(script, "command_lines", lines)
    return commands


def test_no_key_is_asked_when_every_page_is_repaired_for_free(script, monkeypatch):
    monkeypatch.setattr(
        script,
        "command_lines",
        lambda *c, **k: iter(["Vision: 0 API calls, 35 cache hits, 0 pages flagged"]),
    )
    run = make_run(script, answers=[])  # any question would fail: nothing to answer
    assert script.parse(run)["flagged"] == 0


def test_a_wrong_key_is_refused_and_asked_again(script, paid):
    run = make_run(script, answers=["", "wrong-key", "good-key", "abc", "0", "0.25"])
    assert script.parse(run)["flagged"] == 0
    (free, _), (paying, secrets) = paid
    assert "--no-vision" in free and "--no-vision" not in paying
    assert secrets == {
        "ANTHROPIC_API_KEY": "good-key",
        "BUDGET_PER_RUN_USD": "0.25",
        "BUDGET_TOTAL_USD": "0.25",
    }
    text = run.console.export_text()
    assert "2 pages could not be repaired" in text and "about $0.004, at most $0.310" in text
    assert "does not accept this key" in text and "The key works" in text
    assert "Give a number above 0" in text
    assert "wrong-key" not in text and "good-key" not in text


def test_a_key_that_is_already_set_is_checked_too(script, paid, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "good-key")
    run = make_run(script, answers=["", ""])  # Enter to go on, Enter for the default limit
    script.parse(run)
    assert paid[1][1]["BUDGET_PER_RUN_USD"] == str(script.DEFAULT_LIMIT_USD)
    assert "The Anthropic API key that is already set works" in run.console.export_text()


@pytest.mark.parametrize(
    "answers", [["s"], ["", ""], None], ids=["skipped", "no key given", "no terminal"]
)
def test_without_a_key_nothing_is_paid_and_the_pages_stay_flagged(script, paid, answers):
    run = make_run(script, answers=answers)
    assert script.parse(run)["flagged"] == 2
    assert len(paid) == 1 and paid[0][1] is None


def test_the_parse_step_notices_one_different_document(script, monkeypatch):
    line = "rbi-1: 2 pages, 1,000 chars, 0 low_text, removed 0 repeated, 1 damaged [3s]"
    monkeypatch.setattr(script, "command_lines", lambda *c, **k: iter([line]))
    for counts, matching in (([2, 1000, 1], 1), ([2, 1001, 1], 0)):
        run = make_run(script, {"documents": {"rbi-1": counts}})
        assert script.parse(run)["matching"] == matching
        assert ("✓ same" in run.console.export_text()) is bool(matching)


@pytest.mark.integration
def test_the_whole_run_returns_0_only_if_everything_is_the_same(script, monkeypatch, tmp_path):
    def step(value):
        return script.Step("s", "M9", "A step", "what", "why", (Fact("n", "n"),), lambda run: value)

    def stops(run):
        raise script.StepFailed("no network")

    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "BASELINE", tmp_path / "baseline.json")
    monkeypatch.setattr(script, "STEPS", (step({"n": 1}),))

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["reproduce.py", *arguments])
        return script.main()

    assert run() == 1  # no baseline: nothing was proved
    assert run("--record") == 0
    assert run() == 0
    monkeypatch.setattr(script, "STEPS", (step({"n": 2}),))
    assert run() == 1
    failing = script.Step("s", "M9", "A step", "what", "why", (Fact("n", "n"),), stops)
    monkeypatch.setattr(script, "STEPS", (failing,))
    assert run("--record") == 1  # a run that stopped is never recorded
    assert read_baseline(script.BASELINE)["s"] == {"n": 1}
    logs = [path.read_text(encoding="utf-8") for path in (tmp_path / "runs").rglob("*.txt")]
    assert any("no network" in log for log in logs)


# --- steps that always need a key ------------------------------------------------------------


def test_every_key_a_step_needs_has_a_free_check(script):
    for step in script.STEPS:
        assert set(step.keys) <= script.API_KEYS.keys(), step.key


def paid_step(script, seen):
    def body(run):
        seen.append(dict(run.secrets))
        return {"n": 1}

    return script.Step(
        "p", "M9", "Paid", "what", "why", (Fact("n", "n"),), body, ("ANTHROPIC_API_KEY",)
    )


def test_a_step_that_always_needs_a_key_asks_at_the_start(script, monkeypatch):
    monkeypatch.setattr(script, "check_key", fake_check)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    seen = []
    steps = (paid_step(script, seen),)
    run = make_run(script, answers=["", "wrong-key", "good-key", "1", ""])
    script.ask_at_start(run, steps)
    assert run.secrets["ANTHROPIC_API_KEY"] == "good-key"
    assert run.secrets["BUDGET_PER_RUN_USD"] == "1.0"
    text = run.console.export_text()
    assert "Paid (M9) needs the Anthropic API key" in text and "good-key" not in text
    # Later, a repair that needs the same key does not ask again.
    assert script.allow_paid_calls(run, "a repair", "Repair?")
    assert "Using the key given at the start" in run.console.export_text()


@pytest.mark.integration
def test_without_a_key_the_free_steps_still_run_and_the_paid_ones_do_not(
    script, monkeypatch, tmp_path
):
    seen = []
    free = script.Step("f", "M0", "Free", "what", "why", (Fact("n", "n"),), lambda run: {"n": 1})
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "BASELINE", tmp_path / "baseline.json")
    monkeypatch.setattr(script, "STEPS", (free, paid_step(script, seen)))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["reproduce.py"])
    assert script.main() == 1  # no terminal in tests: nobody can type a key
    assert seen == []
    log = next((tmp_path / "runs").rglob("*.txt")).read_text(encoding="utf-8")
    log = " ".join(log.replace("│", " ").split())  # the panel wraps lines
    assert "Paid (M9) needs the Anthropic API key" in log
    assert "This step and the ones after it did not run" in log


def test_enter_goes_on_s_skips_and_anything_else_asks_again(script):
    run = make_run(script, answers=["what?", "s"])
    assert not run.confirm("Repair?")
    assert "Press Enter, or type s" in run.console.export_text()
    assert make_run(script, answers=[""]).confirm("Repair?")
    assert make_run(script, answers=None).confirm("Ready?", skip="")  # no terminal: go on


# --- the documents ---------------------------------------------------------------------------


def test_a_pdf_changed_by_rbi_is_reported_and_the_repo_copy_is_used(script, monkeypatch):
    commands = []

    def lines(*command, secrets=None):
        commands.append(command[0])
        if command[0] == "scripts/download_corpus.py":
            return iter(["Verified rbi-1 (skipped download)", "Verified rbi-2 (skipped download)"])
        return iter(
            [
                "Same rbi-1",
                "Changed rbi-2: RBI's PDF differs from ours, now updated as on 2027-01-05",
                "RBI check: 1 same, 1 changed, 0 not checked",
            ]
        )

    monkeypatch.setattr(script, "command_lines", lines)
    run = make_run(script, {"corpus": {"verified": 2}}, answers=[""])
    assert script.corpus(run) == {"verified": 2, "rbi_same": 1, "rbi_changed": 1}
    text = " ".join(run.console.export_text().split())
    assert "rbi-2: RBI has changed this PDF since we built the results" in text
    assert "This run uses the repo's copy" in text
    # Skipped: RBI is not contacted at all.
    commands.clear()
    assert script.corpus(make_run(script, answers=["s"])) == {"verified": 2}
    assert commands == ["scripts/download_corpus.py"]


def test_an_unreachable_rbi_does_not_stop_the_run(script, monkeypatch):
    def lines(*command, secrets=None):
        if command[0] == "scripts/download_corpus.py":
            return iter(["Verified rbi-1 (skipped download)"])
        return iter(
            ["Unreachable rbi-1: rbi-1: page is not a PDF. RBI may have served its bot check."]
        )

    monkeypatch.setattr(script, "command_lines", lines)
    run = make_run(script, answers=[""])
    assert script.corpus(run)["rbi_same"] == 0
    assert "Could not check RBI's site" in run.console.export_text()


# --- on GitHub Actions -------------------------------------------------------------------------


def test_rbi_is_not_contacted_with_no_rbi_check(script, monkeypatch):
    commands = []
    monkeypatch.setattr(
        script, "command_lines", lambda *c, **k: commands.append(c[0]) or iter(["Verified rbi-1"])
    )
    run = make_run(script, answers=[])  # any question would fail
    run.check_rbi = False
    assert script.corpus(run) == {"verified": 1}
    assert commands == ["scripts/download_corpus.py"]


@pytest.mark.integration
def test_github_gets_a_markdown_summary_with_every_difference(script, monkeypatch, tmp_path):
    def step(key, value):
        return script.Step(key, "M9", key.title(), "w", "y", (Fact("n", "pages"),), lambda r: value)

    page = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "BASELINE", tmp_path / "baseline.json")
    monkeypatch.setattr(script, "STEPS", (step("a", {"n": 1}), step("b", {"n": 2})))
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--record"])
    assert script.main() == 0
    monkeypatch.setattr(script, "STEPS", (step("a", {"n": 1}), step("b", {"n": 3})))
    monkeypatch.setattr(sys, "argv", ["reproduce.py"])
    assert script.main() == 1
    text = page.read_text(encoding="utf-8").split("## Reproduce on")[-1]
    assert "| A | 1 | 0 | ✓ |" in text and "| B | 0 | 1 | ✗ |" in text
    assert "- B: pages: 2 here 3" in text


def test_a_new_test_needs_no_new_baseline_but_a_skipped_one_fails(script, monkeypatch):
    def checks(summary):
        monkeypatch.setattr(script, "command_lines", lambda *c, **k: iter([summary]))
        return script.code_checks(make_run(script, answers=[]))

    step = next(step for step in script.STEPS if step.run is script.code_checks)
    built = {"lint_errors": 0, "skipped": 0, "tests": 257}
    rows = compare(step.facts, checks("259 passed in 9s"), built)
    assert {row.label: row.verdict for row in rows} == {
        "style errors": "same",
        "unit tests skipped": "same",
        "unit tests passed": "info",
    }
    rows = compare(step.facts, checks("257 passed, 2 skipped in 9s"), built)
    assert [row.label for row in rows if row.verdict == "different"] == ["unit tests skipped"]


@pytest.mark.integration
def test_github_annotations_carry_the_verdict(script, monkeypatch, tmp_path, capsys):
    def step(key, value):
        return script.Step(key, "M9", key.title(), "w", "y", (Fact("n", "pages"),), lambda r: value)

    def commands():
        return [line for line in capsys.readouterr().out.splitlines() if line.startswith("::")]

    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "BASELINE", tmp_path / "baseline.json")
    monkeypatch.setattr(script, "STEPS", (step("a", {"n": 1}), step("b", {"n": 2})))
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "--record"])
    assert script.main() == 0
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["reproduce.py"])
    assert script.main() == 0
    assert commands() == []  # only on GitHub
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert script.main() == 0
    (notice,) = commands()
    assert notice.startswith("::notice title=Reproduce on ")
    assert notice.endswith(
        "%3A same as the build computer::A: 1 of 1 the same%0AB: 1 of 1 the same"
    )
    monkeypatch.setattr(script, "STEPS", (step("a", {"n": 1}), step("b", {"n": 3})))
    assert script.main() == 1
    error_b, verdict = commands()
    assert error_b.startswith("::error title=Reproduce on ")
    assert error_b.endswith("%3A B::pages: build computer 2, here 3")
    assert verdict.endswith("%3A not the same::A: 1 of 1 the same%0AB: 0 of 1 the same")


def test_an_annotation_survives_commas_colons_percents_and_new_lines(script):
    assert script._command("error", "Turn the PDFs into text, and: repair", "50% done\nnext") == (
        "::error title=Turn the PDFs into text%2C and%3A repair::50%25 done%0Anext"
    )
    assert len(script._command("notice", "t", "x" * 9000)) < 4096


def test_a_stopped_run_says_why_in_its_annotation(script):
    (verdict,) = script.annotations({}, "parse_corpus.py failed\nlast line", good=False)
    assert "%3A stopped::parse_corpus.py failed%0Alast line%0A%0A" in verdict
    assert "Check the code%3A not finished" not in verdict  # only the title is escaped that way
    assert "Check the code: not finished" in verdict

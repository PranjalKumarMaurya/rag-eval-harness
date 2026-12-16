"""Run everything built so far on this computer, and compare it with the computer it was built on.

    uv run python scripts/reproduce.py

It runs the same commands as the README, explains each step while it works, and compares the results
with data/reproduce_baseline.json. If a step needs a paid API, it asks for the key and a spending
limit at that moment, and checks the key before going on. A new module adds its step to STEPS, then
runs this script with --record on the build computer.
"""

import argparse
import csv
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pydantic import SecretStr
from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table

from rag_eval.chunking import STRATEGIES, check_lossless, chunk_corpus, jsonl_text, streams
from rag_eval.chunking.measure import quote_hits
from rag_eval.chunking.records import sha256
from rag_eval.golden import (
    check_quotes,
    check_set,
    lock_digest,
    quote_found,
    read_golden,
    read_lock,
    read_pages,
)
from rag_eval.llm import Ledger
from rag_eval.llm.anthropic_provider import check_key
from rag_eval.reproduce import (
    Comparison,
    Fact,
    Value,
    compare,
    different_pages,
    fingerprints,
    read_baseline,
    read_document_line,
    read_facts,
    write_baseline,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "data" / "reproduce_baseline.json"
PAGES = ROOT / "data" / "parsed" / "pages.jsonl"
GOLDEN = ROOT / "data" / "golden" / "golden.jsonl"
GOLDEN_LOCK = ROOT / "data" / "golden" / "test.lock"
LIBRARIES = ("pymupdf4llm", "pymupdf", "pymupdf-layout", "onnxruntime")
KEYS = ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY")
DEFAULT_LIMIT_USD = 0.50
_ESTIMATE = re.compile(r"Vision estimate: .*?(\d+) to send: .*?~\$([\d.]+) if each .*?\$([\d.]+)")
MARKS = {
    "same": "[green]✓ same[/]",
    "different": "[bold red]✗ different[/]",
    "info": "[dim]• for information[/]",
    "missing": "[bold yellow]? nothing to compare[/]",
}


class StepFailed(Exception):
    """A step could not finish. The message says what to do about it."""


@dataclass
class Run:
    """What the steps share: the console, the baseline, and the choices made on the command line."""

    console: Console
    built: dict[str, Any]
    measured: dict[str, Any]
    interactive: bool = True
    secrets: dict[str, str] = field(default_factory=dict)  # keys typed in: memory only, never shown
    check_rbi: bool = True  # --no-rbi-check turns it off, as on GitHub's runners

    def ask(self, prompt: str, hidden: bool = False) -> str:
        """Ask the person at the keyboard. A hidden answer is neither shown nor recorded."""
        return self.console.input(prompt, password=hidden)

    def confirm(self, question: str, skip: str = "type s to skip") -> bool:
        """Wait for Enter -> True, or False if the person types s. Without a terminal: True."""
        if not self.interactive:
            return True
        hint = f"Press Enter to continue, or {skip}" if skip else "Press Enter to continue"
        while True:
            answer = self.ask(f"    {question} [bold]({hint})[/] ").strip().lower()
            if not answer:
                return True
            if skip and answer in ("s", "skip"):
                return False
            self.say("[red]✗ Press Enter, or type s.[/]")

    def say(self, text: str) -> None:
        """Print a comment about what is happening now."""
        self.console.print(Padding(f"[cyan]›[/] {text}", (0, 0, 0, 2)))

    def progress(self) -> Progress:
        """A progress bar that keeps moving while a long document is parsed."""
        return Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed:,.0f} of {task.total:,.0f} {task.fields[unit]}"),
            TimeElapsedColumn(),
            console=self.console,
            transient=True,
        )


@dataclass(frozen=True)
class Step:
    """One thing this project can do, and the facts that show whether it worked."""

    key: str
    module: str
    title: str
    what: str
    why: str
    facts: tuple[Fact, ...]
    run: Callable[[Run], dict[str, Value]]
    keys: tuple[str, ...] = ()  # API keys it always needs; asked for at the start


def command_lines(*command: str, secrets: dict[str, str] | None = None) -> Iterator[str]:
    """A command -> its output, line by line, while it runs. Raises StepFailed if it fails.

    Keys typed in reach the command through its environment only.
    """
    process = subprocess.Popen(
        [sys.executable, *command],
        cwd=ROOT,
        env=os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"} | (secrets or {}),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    last: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        if line:
            last = [*last[-11:], line]
            yield line
    if process.wait():
        raise StepFailed("The command stopped with an error. Its last lines:\n" + "\n".join(last))


# --- the steps -------------------------------------------------------------------------------


def this_computer(run: Run) -> dict[str, Value]:
    """The versions that decide the result, and the machine, for information."""
    run.say("Reading the versions of Python and of the libraries that do the parsing.")
    facts: dict[str, Value] = {name: version(name) for name in LIBRARIES}
    facts |= {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "cores": os.cpu_count() or 0,
    }
    for name in KEYS:  # only whether it is there, never its value
        run.say(f"{name} is {'set' if os.environ.get(name) else 'not set'}.")
    run.say("No paid call is made without asking. A step that always needs one asks at the start;")
    run.say("a step that needs one only to repair something asks at that moment.")
    return facts


# --- paid steps --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ApiKey:
    """A paid API's key: where to get it, and a free check that it works."""

    name: str
    label: str
    where: str
    check: Callable[[SecretStr], str | None]  # None if the key works, else why not


# A module whose step needs another key adds it here, with a free check of its own.
API_KEYS = {
    "ANTHROPIC_API_KEY": ApiKey(
        "ANTHROPIC_API_KEY",
        "Anthropic API key",
        "the Claude Console, under Settings → API keys",
        lambda key: check_key(key),
    ),
}


def ask_for_key(run: Run, name: str = "ANTHROPIC_API_KEY") -> str | None:
    """Ask for one API key until it works -> the key, or None if the person skips."""
    api = API_KEYS[name]
    if key := os.environ.get(name):
        with run.console.status("Checking the key that is already set. This costs nothing."):
            reason = api.check(SecretStr(key))
        if reason is None:
            run.say(f"[green]✓ The {api.label} that is already set works.[/]")
            return key
        run.say(f"[red]✗ The {api.label} that is already set does not work:[/] {reason}")
    run.say(f"A key comes from {api.where}.")
    while True:
        typed = run.ask(f"    Paste your {api.label} (hidden), or press Enter to skip: ", True)
        if not typed.strip():
            return None
        with run.console.status("Checking the key. This costs nothing."):
            reason = api.check(SecretStr(typed.strip()))
        if reason is None:
            run.say(
                "[green]✓ The key works.[/] It is kept in memory for this run only,"
                " never saved or shown."
            )
            return typed.strip()
        run.say(f"[red]✗ {reason}[/] Try again.")


def ask_for_limit(run: Run, suggested: float) -> float:
    """Ask how much this run may spend -> a positive number of US dollars."""
    while True:
        typed = run.ask(
            "    The most this run may spend, in US dollars "
            f"[bold](Enter accepts {suggested:.2f})[/]: "
        ).strip()
        try:
            limit = float(typed.lstrip("$") or suggested)
        except ValueError:
            limit = 0.0
        if limit > 0:
            return limit
        run.say("[red]✗ Give a number above 0, such as 0.50.[/]")


def allow_paid_calls(
    run: Run,
    why: str,
    question: str,
    names: tuple[str, ...] = ("ANTHROPIC_API_KEY",),
    skip: str = "type s to skip",
) -> bool:
    """Explain why paid calls are needed, get working keys and a limit -> whether to go on."""
    run.console.print(
        Padding(Panel(why, title="[bold]This needs a paid API[/]", border_style="yellow"), (1, 2))
    )
    if not run.interactive:
        run.say("Nobody can answer here (no terminal), so no paid call is made.")
        return False
    if not run.confirm(question, skip):
        run.say("Skipped. No paid call is made.")
        return False
    if all(name in run.secrets for name in names):
        run.say("Using the key given at the start, within its spending limit.")
        return True
    keys = {}
    for name in names:
        if name in run.secrets:
            continue
        if (key := ask_for_key(run, name)) is None:
            run.say("Skipped. No paid call is made.")
            return False
        keys[name] = key
    if "BUDGET_PER_RUN_USD" not in run.secrets:
        suggested = float(os.environ.get("BUDGET_PER_RUN_USD", DEFAULT_LIMIT_USD))
        limit = ask_for_limit(run, suggested)
        spent = Ledger(ROOT / "runs").total_spend()  # this computer's earlier runs, if any
        keys |= {"BUDGET_PER_RUN_USD": f"{limit}", "BUDGET_TOTAL_USD": f"{spent + limit}"}
        run.say(f"Paid calls are allowed now, up to ${limit:.2f} in this run.")
    run.secrets |= keys
    return True


def ask_at_start(run: Run, steps: tuple[Step, ...]) -> None:
    """If some step always needs a paid API, get its keys now, so the run doesn't stop halfway."""
    needs = [(step, name) for step in steps for name in step.keys]
    if not needs:
        return
    lines = "\n".join(
        f"  {step.title} ({step.module}) needs the {API_KEYS[name].label}." for step, name in needs
    )
    names = tuple(dict.fromkeys(name for _, name in needs))
    allow_paid_calls(
        run,
        f"{lines}\n\nGive the keys now, so the run does not stop halfway. Without them, the steps\n"
        "before these still run and are compared.",
        "Give the keys now?",
        names,
        "type s to run only the free steps",
    )


def code_checks(run: Run) -> dict[str, Value]:
    """Lint and unit tests, as in `make check`."""
    run.say("Checking the code style with ruff.")
    for _ in command_lines("-m", "ruff", "check", "."):
        pass
    run.say("Running the unit tests. They use small made-up pages and no network.")
    passed = skipped = 0
    for line in command_lines("-m", "pytest", "-q"):
        if match := re.search(r"(\d+) passed", line):
            passed = int(match[1])
        if match := re.search(r"(\d+) skipped", line):
            skipped = int(match[1])
    # A failing test stops the run. The number that pass grows with each module, so it is shown, not
    # compared; a skipped test is compared, because it is a check that did not run on this computer.
    return {"lint_errors": 0, "tests": passed, "skipped": skipped}


def corpus(run: Run) -> dict[str, Value]:
    """Verify the PDFs that come with the repo, then offer to compare them with RBI's site."""
    run.say("The PDFs come with the repo in data/raw/: exact copies, as RBI publishes them.")
    run.say("Each one is used only if its SHA-256 is the one in data/manifest.csv.")
    verified = downloaded = 0
    total = run.built.get("corpus", {}).get("verified", 37)
    try:
        with run.progress() as progress:
            task = progress.add_task("PDFs", total=total, unit="PDFs")
            for line in command_lines("scripts/download_corpus.py"):
                verified += 1
                downloaded += line.startswith("Downloaded")
                progress.update(task, completed=verified, description=escape(line))
    except StepFailed as error:
        raise StepFailed(
            f"{error}\n\nA PDF in data/raw/ is not the one the results were built from. Get the"
            " repo's copy back with:\n  git checkout -- data/raw"
        ) from None
    run.say(
        f"{verified - downloaded} PDFs checked in the repo"
        + (f", {downloaded} missing ones downloaded from RBI." if downloaded else ".")
    )
    facts: dict[str, Value] = {"verified": verified}
    if not run.check_rbi:
        run.say("RBI's site is not checked in this run (--no-rbi-check).")
    elif run.confirm(
        "Check RBI's site for newer versions? It reads each page and PDF, about 2 minutes."
    ):
        facts |= compare_with_rbi(run, total)
    return facts


def compare_with_rbi(run: Run, total: int) -> dict[str, Value]:
    """Compare the repo's PDFs with RBI's current ones -> counts. Never stops the run."""
    same = by_page = changed = 0
    try:
        with run.progress() as progress:
            task = progress.add_task("RBI", total=total, unit="PDFs")
            for line in command_lines("scripts/check_rbi.py"):
                status, _, rest = line.partition(" ")
                document_id, _, detail = rest.partition(": ")
                if status == "Same":
                    same += 1
                elif status == "Same-page":
                    by_page += 1
                elif status == "Changed":
                    changed += 1
                    run.say(
                        f"[yellow]⚠ {document_id}: RBI has changed this PDF since we built the"
                        f" results ({escape(detail)}).[/] This run uses the repo's copy, the one"
                        " the results were built from."
                    )
                elif status == "Unreachable":
                    run.say(
                        f"[yellow]⚠ Could not check RBI's site:[/] {escape(detail)} This run uses"
                        " the repo's copies, so nothing else changes."
                    )
                progress.update(task, completed=same + by_page + changed)
    except StepFailed as error:
        run.say(f"[yellow]⚠ The check stopped:[/] {escape(str(error))}")
    if changed:
        run.say(
            "The project moves to RBI's new versions in an update. Until then, every result here"
            " is built on the repo's copies, so it can still be the same as ours."
        )
    elif same + by_page == total:
        run.say(f"[green]✓ RBI still publishes the same {total} directions.[/]")
    if by_page:
        run.say(
            f"RBI's server did not let a script read the PDFs, so {by_page} were compared by their"
            " page only: the PDF it links and its 'Updated as on' date."
        )
    return {"rbi_same": same + by_page, "rbi_changed": changed}


COMMENTS = (
    (
        "Glyph repair",
        "Some PDFs draw the right formula letters but store wrong ones. The glyph repair reads the "
        "shapes that are drawn, and parses those pages again.",
    ),
    (
        "Recipes",
        "Fractions and roots needed a vision model on the build computer. Here its answers "
        "are rebuilt from your own PDF and a small recipe. An answer counts only if its hash is "
        "the recorded one.",
    ),
    (
        "Vision estimate",
        "Only a page that no free step could repair would go to a model now.",
    ),
    (
        "Vision:",
        "The guard has compared every repaired page with its PDF: words, numbers, their order, and "
        "letters.",
    ),
)


def parse_once(run: Run, paid: bool) -> tuple[dict[str, Value], str]:
    """Parse and repair the corpus once -> its facts, and the cost estimate it printed."""
    built = run.built.get("documents", {})
    total = run.built.get("parse", {}).get("pages", 2641)
    facts: dict[str, Value] = {}
    estimate = ""
    documents: dict[str, list[int]] = {}
    command = ["scripts/parse_corpus.py"] + ([] if paid else ["--no-vision"])
    with run.progress() as progress:
        task = progress.add_task("Parsing", total=total, unit="pages")
        for line in command_lines(*command, secrets=run.secrets if paid else None):
            if done := read_document_line(line):
                counts = [done.pages, done.chars, done.damaged]
                documents[done.document_id] = counts
                verdict = compare(
                    (Fact("counts", ""),),
                    {"counts": str(counts)},
                    {"counts": str(built[done.document_id])} if done.document_id in built else {},
                )[0].verdict
                run.console.print(
                    f"    {done.document_id}  {done.pages:>4} pages  {done.chars:>9,} characters  "
                    f"{done.damaged:>2} damaged pages  {MARKS[verdict]}"
                )
                progress.advance(task, done.pages)
                continue
            if line.startswith("Vision estimate"):
                estimate = line
            for start, comment in COMMENTS:
                if line.startswith(start):
                    run.say(comment)
                    run.console.print(f"    [dim]{escape(line)}[/]")
            facts |= read_facts(line)
    facts["damaged"] = sum(damaged for _, _, damaged in documents.values())
    facts["matching"] = sum(built.get(name, counts) == counts for name, counts in documents.items())
    run.measured["documents"] = documents
    return facts, estimate


def parse(run: Run) -> dict[str, Value]:
    """Parse and repair the corpus for free; pay for the pages left only if the person agrees."""
    run.say("A layout model finds the headings, paragraphs and tables of every page.")
    run.say("A page is damaged if it has wrong characters. The PDF's own text is tried first.")
    run.say("This is the long step. Each document is compared as soon as it is ready.")
    facts, estimate = parse_once(run, paid=False)
    if not facts.get("flagged"):
        return facts
    cost = _ESTIMATE.search(estimate)
    price = f"about ${cost[2]}, at most ${cost[3]}" if cost else "unknown"
    minutes = round(run.built.get("seconds", {}).get("parse", 1500) / 60)
    if allow_paid_calls(
        run,
        f"{facts['flagged']} pages could not be repaired for free on this computer. Claude can\n"
        f"repair them from the page image. Estimated cost: {price}.\n\n"
        f"For that, parsing runs once more: about {minutes} minutes on the build computer.",
        "Repair them with Claude?",
    ):
        facts, _ = parse_once(run, paid=True)
    return facts


def pages(run: Run) -> dict[str, Value]:
    """Compare every page of the result, character by character, through its fingerprint."""
    run.say("Every page's text, title, link and repair step is reduced to a short fingerprint.")
    run.say("One changed character gives another fingerprint.")
    here = fingerprints(PAGES)
    run.measured["fingerprints"] = here
    different = different_pages(here, run.built.get("fingerprints", here))
    for document_id, page in different[:15]:
        run.console.print(f"    [red]✗[/] {document_id} page {page} differs")
    if len(different) > 15:
        run.console.print(f"    [red]… and {len(different) - 15} more[/]")
    total = sum(map(len, here.values()))
    return {"identical": total - len(different), "total": total}


def golden(run: Run) -> dict[str, Value]:
    """Check the golden set's rules and lock, and find each quote on the page just parsed."""
    run.say("Each question gives its evidence as RBI's own words, on a page of one direction.")
    run.say("Each quote must be on that page, character for character, in the text just parsed.")
    items = read_golden(GOLDEN)
    pages = read_pages(PAGES)
    digest = lock_digest(items)
    problems = check_set(items) + check_quotes(items, pages)
    if digest != read_lock(GOLDEN_LOCK):
        problems.append("the test questions differ from data/golden/test.lock")
    for problem in problems[:15]:
        run.console.print(f"    [red]✗[/] {escape(problem)}")
    if len(problems) > 15:
        run.console.print(f"    [red]… and {len(problems) - 15} more[/]")
    quotes = [evidence for item in items for evidence in item.evidence]
    return {
        "items": len(items),
        "test": sum(item.split == "test" for item in items),
        "documents": len({document for item in items for document, _ in item.pages}),
        "quotes": len(quotes),
        "found": sum(quote_found(evidence, pages) for evidence in quotes),
        "problems": len(problems),
        "lock": digest[:12],
    }


def chunks(run: Run) -> dict[str, Value]:
    """Cut the pages three ways; check that each document comes back whole and where the quotes
    land."""
    run.say("Each document's pages are joined into one text and cut into units three ways:")
    run.say("by numbered paragraph (structure), by block and sentence (recursive), every 1,800")
    run.say("characters (fixed). Every character of every page must be in exactly one unit.")
    pages = read_pages(PAGES)
    items = read_golden(GOLDEN)
    all_streams = streams(pages)
    facts: dict[str, Value] = {}
    for name in STRATEGIES:
        result = chunk_corpus(all_streams, name)
        by_document: dict[str, list] = {}
        for unit in result.units:
            by_document.setdefault(unit.doc_id, []).append(unit)
        broken = [
            check
            for doc_id, stream in all_streams.items()
            if not (check := check_lossless(stream, by_document.get(doc_id, []))).ok
        ]
        for check in broken[:5]:
            run.console.print(f"    [red]✗[/] {name}: {check.doc_id}: {escape(check.problems[0])}")
        hits = quote_hits(items, pages, result.units, result.sections)
        held = sum(hit.unit_id is not None for hit in hits)
        whole = len(all_streams) - len(broken)
        run.console.print(
            f"    {name}: {len(result.units):,} units; {whole} of {len(all_streams)} documents "
            f"whole; {held} of {len(hits)} golden quotes in one unit"
        )
        facts |= {
            f"{name}_units": len(result.units),
            f"{name}_whole": whole,
            f"{name}_quotes": held,
            f"{name}_hash": sha256(jsonl_text(result.units))[:12],
        }
    return facts


STEPS = (
    Step(
        "computer",
        "Start",
        "Look at this computer",
        "Reads the versions of Python and of the parsing libraries.",
        "Other versions can give other text. uv.lock should make them the same everywhere.",
        (
            Fact("python", "Python", must_match=False),
            *(Fact(name, name) for name in LIBRARIES),
            Fact("system", "system", must_match=False),
            Fact("cores", "CPU cores", must_match=False),
        ),
        this_computer,
    ),
    Step(
        "checks",
        "M0 · project setup",
        "Check the code",
        "Runs the style check and all unit tests.",
        "Shows that the code itself works here, before any real data is touched.",
        (
            Fact("lint_errors", "style errors"),
            Fact("skipped", "unit tests skipped"),
            Fact("tests", "unit tests passed", must_match=False),
        ),
        code_checks,
    ),
    Step(
        "corpus",
        "M1 · corpus",
        "Check the documents",
        "Checks the 37 RBI Master Directions that come with the repo, and can compare them with "
        "RBI's site.",
        "The same results are only possible from exactly the same files.",
        (
            Fact("verified", "PDFs with the right checksum"),
            Fact("rbi_same", "the same on RBI's site today", must_match=False),
            Fact("rbi_changed", "changed by RBI since", must_match=False),
        ),
        corpus,
    ),
    Step(
        "parse",
        "M2 · parsing",
        "Turn the PDFs into text, and repair damaged pages",
        "Parses every page to Markdown, then repairs damaged ones: first from the PDF's text, then "
        "by glyph, then from the recorded recipes.",
        "Everything after this module searches and quotes this text, so a wrong number here would "
        "become a wrong answer later.",
        (
            Fact("documents", "documents"),
            Fact("pages", "pages"),
            Fact("chars", "characters"),
            Fact("matching", "documents with the same counts"),
            Fact("damaged", "damaged pages found"),
            Fact("after_text_repair", "still damaged after the text repair"),
            Fact("glyphs_fixed", "fixed by the glyph repair"),
            Fact("recipes", "rebuilt from recipes"),
            Fact("flagged", "pages left unrepaired"),
            Fact("calls", "paid API calls"),
        ),
        parse,
    ),
    Step(
        "pages",
        "M2 · parsing",
        "Compare every page",
        "Compares the fingerprint of each page with the one from the build computer.",
        "Equal totals can hide a difference. This can't: it covers every character.",
        (Fact("total", "pages compared"), Fact("identical", "pages exactly the same")),
        pages,
    ),
    Step(
        "golden",
        "M3 · golden set",
        "Check the golden set",
        "Checks the questions in data/golden/golden.jsonl: their rules, the test split's lock, and "
        "each quote on its page of the text just parsed.",
        "The evaluation scores answers against these questions. A quote missing from its page "
        "would mark a right answer wrong.",
        (
            Fact("items", "questions"),
            Fact("test", "of them in the test split"),
            Fact("documents", "documents cited"),
            Fact("quotes", "quotes"),
            Fact("found", "quotes found on their page"),
            Fact("problems", "problems"),
            Fact("lock", "test split lock (start of its SHA-256)"),
        ),
        golden,
    ),
    Step(
        "chunks",
        "M4 · chunking",
        "Cut the pages into chunks",
        "Cuts every document into units three ways (structure, recursive, fixed), checks that each "
        "comes back whole, and finds each golden quote in one unit.",
        "Search will match these units, and each citation points through a unit to its page. A "
        "unit that lost or moved a character would cite the wrong text.",
        tuple(
            fact
            for name in STRATEGIES
            for fact in (
                Fact(f"{name}_units", f"{name}: units"),
                Fact(f"{name}_whole", f"{name}: documents that come back whole"),
                Fact(f"{name}_quotes", f"{name}: golden quotes in one unit"),
                Fact(f"{name}_hash", f"{name}: units (start of their SHA-256)"),
            )
        ),
        chunks,
    ),
)


# --- the screen ------------------------------------------------------------------------------


def shown(value: Value | None) -> str:
    """A value -> how the tables show it."""
    if value is None:
        return "–"
    return f"{value:,}" if isinstance(value, int) else escape(str(value))


def duration(seconds: float | None) -> str:
    """Seconds -> "24 min 10 s"."""
    if seconds is None:
        return "–"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s" if minutes else f"{rest} s"


def comparison_table(rows: list[Comparison]) -> Table:
    """A step's verdicts -> its table."""
    table = Table(box=None, padding=(0, 2), header_style="bold")
    table.add_column("")
    table.add_column("build computer", justify="right")
    table.add_column("this computer", justify="right")
    table.add_column("")
    for row in rows:
        table.add_row(row.label, shown(row.built), shown(row.here), MARKS[row.verdict])
    return table


def git(*arguments: str) -> str:
    """A read-only git command -> its output, or "unknown" without git."""
    try:
        result = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def welcome(run: Run) -> None:
    """Say what will happen, how long it takes, and which version of the code this is."""
    seconds = run.built.get("seconds", {})
    plan = Table(box=None, padding=(0, 2), header_style="bold")
    for name in ("", "step", "module", "time on the build computer"):
        plan.add_column(name)
    for number, step in enumerate(STEPS, start=1):
        plan.add_row(str(number), step.title, step.module, duration(seconds.get(step.key)))
    run.console.print(
        Panel(
            "This runs everything the project can do so far, and compares each result with the\n"
            "computer it was built on.",
            title="[bold]rag-eval-harness · do you get the same results?[/]",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    run.console.print(Padding(plan, (0, 0, 1, 1)))
    changed = git("status", "--porcelain")
    run.say(
        f"Code: branch {escape(git('rev-parse', '--abbrev-ref', 'HEAD'))}, commit "
        f"{escape(git('rev-parse', '--short', 'HEAD'))}"
        + (", [yellow]with local changes[/]" if changed not in ("", "unknown") else "")
    )
    manifest = ROOT / "data" / "manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8", newline="") as file:
            pdfs = list(csv.DictReader(file))
        megabytes = sum(int(row["bytes"]) for row in pdfs) / 1e6
        run.say(
            f"It uses the {len(pdfs)} RBI PDFs ({megabytes:.0f} MB) that come with the repo, and"
            " asks before it contacts RBI's site."
        )
    if seconds:
        run.say(f"On the build computer it took {duration(sum(seconds.values()))} in all.")
    run.say("Nothing is paid without asking you first. Ctrl+C stops the run at any time.")


def run_step(run: Run, number: int, step: Step) -> tuple[list[Comparison], float]:
    """One step -> its verdicts and how long it took."""
    run.console.print()
    run.console.print(
        Rule(
            f"[bold]{number} of {len(STEPS)} · {step.title}[/]  [dim]{step.module}[/]", style="cyan"
        )
    )
    run.console.print(Padding(f"[bold]What:[/] {step.what}\n[bold]Why:[/]  {step.why}", (0, 2)))
    started = time.perf_counter()
    facts = step.run(run)
    seconds = time.perf_counter() - started
    run.measured[step.key] = facts
    run.measured.setdefault("seconds", {})[step.key] = round(seconds)
    rows = compare(step.facts, facts, run.built.get(step.key, {}))
    run.console.print(Padding(comparison_table(rows), (1, 0, 0, 2)))
    return rows, seconds


def summary(run: Run, results: dict[str, tuple[list[Comparison], float]], failure: str) -> bool:
    """Every step's verdicts -> the final table and answer. Returns whether all is the same."""
    table = Table(title="Summary", header_style="bold", title_style="bold")
    for name in ("step", "same", "different", "here", "build computer", "result"):
        table.add_column(name, justify="left" if name in ("step", "result") else "right")
    good = not failure
    for step in STEPS:
        built = duration(run.built.get("seconds", {}).get(step.key))
        if step.key not in results:
            table.add_row(step.title, "–", "–", "–", built, "[yellow]not finished[/]")
            good = False
            continue
        rows, seconds = results[step.key]
        same = sum(row.verdict == "same" for row in rows)
        wrong = sum(row.verdict in ("different", "missing") for row in rows)
        good = good and not wrong
        table.add_row(
            step.title,
            str(same),
            str(wrong),
            duration(seconds),
            built,
            "[red]✗ look above[/]" if wrong else "[green]✓ up to the mark[/]",
        )
    run.console.print()
    run.console.print(table)
    if good:
        text, style = "Everything on this computer is the same as on the build computer.", "green"
    elif failure:
        text, style = f"Stopped before the end.\n\n{escape(failure)}", "red"
    elif not run.built:
        text, style = "There is no baseline yet, so there was nothing to compare with.", "yellow"
    else:
        text = (
            "Some results are not the same. The tables above show which.\n\n"
            "If only some pages differ, the layout model may round differently on this computer.\n"
            "If a library version differs, run `uv sync --locked` and try again."
        )
        style = "yellow"
    run.console.print(Panel(text, border_style=style, padding=(1, 2)))
    if page := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(page, "a", encoding="utf-8") as file:
            file.write(markdown_summary(results, failure, text))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for command in annotations(results, failure, good):
            print(command, flush=True)  # plain print: a workflow command must start its own line
    return good


def markdown_summary(
    results: dict[str, tuple[list[Comparison], float]], failure: str, verdict: str
) -> str:
    """The verdicts -> a Markdown summary for the page of a GitHub Actions run."""
    lines = [
        f"## Reproduce on {platform.system()} {platform.machine()}",
        "",
        "| step | same | different | result |",
        "| --- | --- | --- | --- |",
    ]
    differences = []
    for step in STEPS:
        if step.key not in results:
            lines.append(f"| {step.title} | – | – | not finished |")
            continue
        rows = results[step.key][0]
        wrong = [row for row in rows if row.verdict in ("different", "missing")]
        same = sum(row.verdict == "same" for row in rows)
        lines.append(f"| {step.title} | {same} | {len(wrong)} | {'✗' if wrong else '✓'} |")
        differences += [
            f"- {step.title}: {row.label}: {row.built} here {row.here}" for row in wrong
        ]
    lines += ["", verdict.replace("\n", " "), ""]
    if failure:
        lines += ["```", failure, "```", ""]
    if differences:
        lines += ["Different, as build computer then here:", "", *differences, ""]
    return "\n".join(lines) + "\n"


def annotations(
    results: dict[str, tuple[list[Comparison], float]], failure: str, good: bool
) -> list[str]:
    """The verdicts -> GitHub Actions annotations: one per step with a difference, then the verdict.

    Annotations show on the run's page and in GitHub's public API, which needs no login; the log
    and the saved output do. GitHub keeps 10 errors per step; this writes one per step, plus one.
    """
    where = f"Reproduce on {platform.system()} {platform.machine()}"
    commands, counts = [], []
    for step in STEPS:
        if step.key not in results:
            counts.append(f"{step.title}: not finished")
            continue
        rows = results[step.key][0]
        compared = [row for row in rows if row.verdict != "info"]
        wrong = [row for row in compared if row.verdict != "same"]
        counts.append(f"{step.title}: {len(compared) - len(wrong)} of {len(compared)} the same")
        if wrong:
            text = "; ".join(
                f"{row.label}: build computer {row.built}, here {row.here}" for row in wrong
            )
            commands.append(_command("error", f"{where}: {step.title}", text))
    if good:
        commands.append(
            _command("notice", f"{where}: same as the build computer", "\n".join(counts))
        )
    elif failure:
        commands.append(
            _command("error", f"{where}: stopped", failure + "\n\n" + "\n".join(counts))
        )
    else:
        commands.append(_command("error", f"{where}: not the same", "\n".join(counts)))
    return commands


def _command(kind: str, title: str, message: str) -> str:
    """An annotation as a workflow command, escaped the way GitHub's runner reads it back."""

    def data(text: str) -> str:
        return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")

    if len(message) > 4000:  # the runner drops a message longer than 4,096 characters
        message = message[:3999] + "…"
    title = data(title).replace(":", "%3A").replace(",", "%2C")
    return f"::{kind} title={title}::{data(message)}"


def main() -> int:
    """Run the steps, compare, and return 0 only if everything is the same."""
    parser = argparse.ArgumentParser(description="Run everything, and compare the results.")
    parser.add_argument(
        "--record",
        action="store_true",
        help="on the build computer only: save this run's results as the baseline",
    )
    parser.add_argument(
        "--no-rbi-check",
        action="store_true",
        help="don't contact RBI's site to look for newer versions of the PDFs",
    )
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # a Windows terminal may not use it by itself

    console = Console(record=True, highlight=False)
    run = Run(console, read_baseline(BASELINE), {}, interactive=sys.stdin.isatty())
    run.check_rbi = not args.no_rbi_check
    results: dict[str, tuple[list[Comparison], float]] = {}
    failure = ""
    welcome(run)
    if not run.confirm("Ready?", skip=""):
        return 1
    ask_at_start(run, STEPS)
    for number, step in enumerate(STEPS, start=1):
        if missing := [name for name in step.keys if name not in run.secrets]:
            failure = (
                f"{step.title} needs the {', '.join(API_KEYS[name].label for name in missing)},"
                " and none was given. This step and the ones after it did not run."
            )
            break
        try:
            results[step.key] = run_step(run, number, step)
        except StepFailed as error:
            failure = str(error)
            console.print(Padding(f"[bold red]✗ {escape(step.title)} stopped.[/]", (1, 2)))
            break
    good = summary(run, results, failure)

    log = ROOT / "runs" / "reproduce" / f"{datetime.now():%Y-%m-%d-%H%M%S}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(console.export_text(), encoding="utf-8")
    console.print(f"This output is saved in {log.relative_to(ROOT).as_posix()}")
    if args.record and not failure:
        write_baseline(run.measured, BASELINE)
        console.print(f"Recorded as the new baseline: {BASELINE.relative_to(ROOT).as_posix()}")
        return 0
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

"""Draft golden-set candidates with Claude Haiku: it shows the plan and the cost before any call.

    uv run python scripts/draft_golden.py --estimate      # the tasks and the cost; no call, no key
    uv run --env-file .env python scripts/draft_golden.py  # asks y/N, then drafts

The plan goes to runs/golden/tasks.jsonl and the drafts to runs/golden/candidates.jsonl (both
git-ignored). A rerun drafts only the tasks without a candidate; --count KIND=N adds tasks.
"""

import argparse
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from rag_eval.golden import (
    DRAFT_CAP_USD,
    DRAFT_COUNTS,
    DRAFT_MODEL,
    MIN_PAGE_CHARS,
    PROMPT_VERSION,
    DraftTask,
    KeyTerms,
    draft,
    draft_client,
    estimate_drafts,
    plan_tasks,
    read_candidates,
    read_pages,
    read_tasks,
    write_tasks,
)
from rag_eval.llm import Ledger

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "parsed" / "pages.jsonl"
TASKS = ROOT / "runs" / "golden" / "tasks.jsonl"
CANDIDATES = ROOT / "runs" / "golden" / "candidates.jsonl"


def counts_from(arguments: list[str]) -> dict[str, int]:
    """--count arguments such as "lookup=30" -> the draft counts, the defaults for the rest."""
    counts = dict(DRAFT_COUNTS)
    for argument in arguments:
        kind, _, number = argument.partition("=")
        if kind not in counts or not number.isdigit():
            raise SystemExit(f"--count {argument}: use KIND=N, KIND one of {', '.join(counts)}")
        counts[kind] = int(number)
    return counts


def show_plan(tasks: list[DraftTask], done: set[str], terms: KeyTerms) -> None:
    """Print the tasks by kind, the documents they cover, and each pair with its shared terms."""
    kinds = Counter(task.kind for task in tasks)
    finished = Counter(task.kind for task in tasks if task.id in done)
    print("Tasks (planned, already drafted):")
    for kind, count in kinds.items():
        print(f"  {kind:<13} {count:>3}  {finished[kind]:>3}")
    documents = Counter(d for task in tasks for d in {d for d, _ in task.pages})
    print(
        f"Documents: {len(documents)}, {min(documents.values())} to {max(documents.values())} "
        "tasks each"
    )
    for task in tasks:
        if len(task.pages) == 2:
            first, second = task.pages
            shared = ", ".join(terms.shared(first, second)[:6])
            print(f"  {task.id} {first[0]} p{first[1]} + {second[0]} p{second[1]}: {shared}")


def main() -> int:
    """Plan, estimate, ask, draft; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--estimate", action="store_true", help="print plan and cost, call nothing")
    parser.add_argument(
        "--count",
        action="append",
        default=[],
        metavar="KIND=N",
        help=f"draft N tasks of KIND ({', '.join(DRAFT_COUNTS)}) instead of the default",
    )
    parser.add_argument("--yes", action="store_true", help="don't ask before the paid calls")
    args = parser.parse_args()
    if not PAGES.exists():
        print(
            "data/parsed/pages.jsonl is missing: run scripts/parse_corpus.py first.",
            file=sys.stderr,
        )
        return 1

    pages = read_pages(PAGES)
    tasks = plan_tasks(pages, counts_from(args.count), existing=read_tasks(TASKS))
    done = {candidate.task.id for candidate in read_candidates(CANDIDATES)}
    todo = [task for task in tasks if task.id not in done]
    eligible = {key: record for key, record in pages.items() if record.chars >= MIN_PAGE_CHARS}
    show_plan(tasks, done, KeyTerms(eligible))
    cost = estimate_drafts(todo, pages)
    print(
        f"Drafting: {cost.calls} calls to {DRAFT_MODEL} with {PROMPT_VERSION}, "
        f"~{cost.input_tokens:,} input tokens: ~${cost.expected_usd:.3f} expected, "
        f"at most ${cost.worst_usd:.3f}; this run stops at ${DRAFT_CAP_USD:.2f}"
    )
    if args.estimate or not todo:
        return 0
    if not args.yes and input("Make these paid calls? [y/N] ").strip().lower() != "y":
        print("No call was made.")
        return 0

    write_tasks(tasks, TASKS)
    run_id = f"m3-draft-{datetime.now(UTC).date().isoformat()}"
    ledger = Ledger(ROOT / "runs")
    client, why = draft_client(ledger, run_id)
    if client is None:
        print(f"No call was made: {why}", file=sys.stderr)
        return 1
    result = draft(todo, pages, client, CANDIDATES)
    print(
        f"{result.calls} calls, {result.drafted} candidates ({result.with_problems} with "
        f"problems), {result.errors} API errors; run {run_id} has spent "
        f"${ledger.run_spend(run_id):.4f}"
    )
    print(f"Wrote {CANDIDATES.relative_to(ROOT)}")
    if result.stopped:
        print(f"Stopped early: {result.stopped}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

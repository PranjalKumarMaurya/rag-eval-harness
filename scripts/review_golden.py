"""Review the drafted golden-set candidates, write your own questions, and build the golden set.

    uv run python scripts/review_golden.py review     # accept, edit or reject each candidate
    uv run python scripts/review_golden.py add        # write a question yourself (unanswerable)
    uv run python scripts/review_golden.py finalize   # check everything, split, write the set
    uv run python scripts/review_golden.py lock       # after changing the test split on purpose

Decisions go to runs/golden/review.jsonl as they are made, so review resumes where it stopped;
deleting a line there undoes that decision. finalize writes data/golden/golden.jsonl and
data/golden/test.lock only if every check passes. No step calls an API.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from rich.console import Console

from rag_eval.golden import (
    Terminal,
    add,
    finalize,
    read_candidates,
    read_pages,
    relock,
    review,
)

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "parsed" / "pages.jsonl"
RAW = ROOT / "data" / "raw"
CANDIDATES = ROOT / "runs" / "golden" / "candidates.jsonl"
DECISIONS = ROOT / "runs" / "golden" / "review.jsonl"
GOLDEN = ROOT / "data" / "golden" / "golden.jsonl"
LOCK = ROOT / "data" / "golden" / "test.lock"


def main() -> int:
    """Run the subcommand; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["review", "add", "finalize", "lock"])
    args = parser.parse_args()
    console = Console(highlight=False)

    if args.command == "lock":
        if not GOLDEN.exists():
            print("data/golden/golden.jsonl is missing: run finalize first.", file=sys.stderr)
            return 1
        digest, problems = relock(GOLDEN, LOCK)
        for problem in problems:
            print(problem)
        if problems:
            print(f"{len(problems)} problems: test.lock was not written.", file=sys.stderr)
            return 1
        print(f"Wrote {LOCK.relative_to(ROOT)}: {digest}")
        return 0

    if not PAGES.exists():
        print("data/parsed/pages.jsonl is missing: run parse_corpus.py first.", file=sys.stderr)
        return 1
    pages = read_pages(PAGES)
    terminal = Terminal(ask=input, show=console.print)
    if args.command == "review":
        if not CANDIDATES.exists():
            print("No candidates yet: run scripts/draft_golden.py first.", file=sys.stderr)
            return 1
        review(read_candidates(CANDIDATES), pages, DECISIONS, RAW, terminal, date.today())
    elif args.command == "add":
        add(pages, DECISIONS, terminal, date.today())
    else:
        problems = finalize(DECISIONS, pages, GOLDEN, LOCK)
        for problem in problems:
            print(problem)
        if problems:
            print(f"{len(problems)} problems: nothing was written.", file=sys.stderr)
            return 1
        print(f"Wrote {GOLDEN.relative_to(ROOT)} and {LOCK.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

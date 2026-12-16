"""Cut the parsed pages into units (to search) and sections (to read), by one strategy or all.

    uv run python scripts/chunk_corpus.py                       # structure, the default
    uv run python scripts/chunk_corpus.py --strategy recursive  # or fixed
    uv run python scripts/chunk_corpus.py --strategy all        # all three, to compare them
    uv run python scripts/chunk_corpus.py --report              # all three, and the results page

Reads data/parsed/pages.jsonl (run scripts/parse_corpus.py first) and writes
data/chunks/<strategy>/units.jsonl and sections.jsonl. Both hold RBI text, so data/chunks/ is
git-ignored. Every document must come back whole (lossless) before a strategy's files are
written. --report also measures them against the golden set and writes
docs/results/m4-chunking.md. No step calls an API.
"""

import argparse
import sys
import time
from pathlib import Path

from rag_eval.chunking import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    check_lossless,
    chunk_corpus,
    streams,
    write_jsonl,
)
from rag_eval.chunking.measure import Measures, measure
from rag_eval.chunking.report import chunking_report
from rag_eval.golden import read_golden, read_pages

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "parsed" / "pages.jsonl"
CHUNKS = ROOT / "data" / "chunks"
GOLDEN = ROOT / "data" / "golden" / "golden.jsonl"
REPORT = ROOT / "docs" / "results" / "m4-chunking.md"


def main() -> int:
    """Chunk the corpus by the chosen strategies; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--strategy",
        choices=[*STRATEGIES, "all"],
        default=DEFAULT_STRATEGY,
        help="default: %(default)s",
    )
    parser.add_argument(
        "--report", action="store_true", help="all three strategies, and write the results page"
    )
    args = parser.parse_args()
    if not PAGES.exists():
        print(
            "data/parsed/pages.jsonl is missing: run scripts/parse_corpus.py first.",
            file=sys.stderr,
        )
        return 1

    started = time.perf_counter()
    pages = read_pages(PAGES)
    all_streams = streams(pages)
    items = read_golden(GOLDEN) if args.report else []
    print(f"{len(all_streams)} documents read in {time.perf_counter() - started:.1f} s")
    chosen = list(STRATEGIES) if args.strategy == "all" or args.report else [args.strategy]
    measured: list[Measures] = []
    print(f"{'strategy':<10} {'units':>6} {'sections':>8} {'lossless':>9}  units.jsonl sha256")
    failed = False
    for name in chosen:
        started = time.perf_counter()
        chunks = chunk_corpus(all_streams, name)
        by_document: dict[str, list] = {}
        for unit in chunks.units:
            by_document.setdefault(unit.doc_id, []).append(unit)
        checks = {
            doc: check_lossless(all_streams[doc], by_document.get(doc, [])) for doc in all_streams
        }
        broken = {doc: check.problems for doc, check in checks.items() if not check.ok}
        row = f"{name:<10} {len(chunks.units):>6} {len(chunks.sections):>8}"
        row += f" {len(checks) - len(broken):>5}/{len(checks):<3}"
        if broken:
            failed = True
            print(f"{row}  not written")
            for doc, problems in sorted(broken.items()):
                print(f"  {doc}: {'; '.join(problems[:3])}", file=sys.stderr)
            continue
        folder = CHUNKS / name
        digest = write_jsonl(chunks.units, folder / "units.jsonl")
        write_jsonl(chunks.sections, folder / "sections.jsonl")
        seconds = time.perf_counter() - started
        print(f"{row}  {digest[:16]}  ({seconds:.1f} s)")
        if args.report:
            strategy = STRATEGIES[name]
            measured.append(
                measure(
                    name,
                    all_streams,
                    chunks.units,
                    chunks.sections,
                    digest,
                    items,
                    pages,
                    strategy.links_references,
                )
            )
    print(f"Written to {CHUNKS.relative_to(ROOT)}/<strategy>/ (git-ignored).")
    if failed:
        return 1
    if args.report:
        REPORT.write_text(chunking_report(measured, all_streams), encoding="utf-8", newline="\n")
        print(f"Results page: {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

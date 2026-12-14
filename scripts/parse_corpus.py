"""Parse the verified RBI PDFs into data/parsed/pages.jsonl and write the parse report."""

import sys
import time
from pathlib import Path

from rag_eval.corpus import CorpusError, load_manifest
from rag_eval.parsing import (
    DocumentStats,
    PageRecord,
    ParsingError,
    corpus_totals,
    parse_corpus,
    render_report,
    write_pages,
)


def main() -> int:
    """Parse the repo's corpus, print progress and totals, and return the exit code."""
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    pages_path = data_dir / "parsed" / "pages.jsonl"
    report_path = root / "docs" / "results" / "m2-parse-report.md"

    records: list[PageRecord] = []
    stats: list[DocumentStats] = []
    try:
        documents = load_manifest(data_dir / "manifest.csv")
        started = time.perf_counter()
        for parsed in parse_corpus(documents, data_dir / "raw"):
            done = parsed.stats
            records.extend(parsed.records)
            stats.append(done)
            print(
                f"{done.document_id}: {done.pages} pages, {done.chars:,} chars, "
                f"{len(done.low_text_pages)} low_text, removed {done.cleaning.repeated_lines} "
                f"repeated + {done.cleaning.page_numbers} page-number lines "
                f"[{time.perf_counter() - started:.0f}s]",
                flush=True,
            )
    except (CorpusError, ParsingError) as error:
        print(error, file=sys.stderr)
        return 1

    sha256 = write_pages(records, pages_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(stats, sha256), encoding="utf-8")

    totals = corpus_totals(stats)
    print(
        f"{totals.documents} documents, {totals.pages} pages, {totals.chars:,} chars "
        f"(~{totals.approx_tokens:,} tokens), {totals.low_text_pages} low_text pages, "
        f"removed {totals.repeated_lines} repeated + {totals.page_numbers} page-number lines"
    )
    print(f"Wrote {pages_path.relative_to(root)} (sha256 {sha256})")
    print(f"Wrote {report_path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

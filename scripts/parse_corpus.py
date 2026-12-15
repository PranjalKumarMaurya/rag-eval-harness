"""Parse the verified RBI PDFs, repair damaged pages, and write pages.jsonl and the parse report."""

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from rag_eval.corpus import CorpusError, Document, load_manifest, read_verified_pdf
from rag_eval.glyph_repair import repair_by_glyphs
from rag_eval.guard import GuardError, read_overrides
from rag_eval.llm import Ledger
from rag_eval.parsing import (
    ParsedDocument,
    ParsingError,
    available_cores,
    corpus_totals,
    parse_corpus,
    render_report,
    write_pages,
)
from rag_eval.recipes import (
    read_recipes,
    rebuild_answers,
    updated_recipes,
    write_recipes,
)
from rag_eval.vision import (
    ManifestError,
    VisionCache,
    check_cache,
    escalate,
    estimate,
    read_manifest,
    render_repair_section,
    updated_manifest,
    vision_client,
    write_manifest,
)


def main() -> int:
    """Parse and repair the repo's corpus, print progress and totals, and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="make no API call; damaged pages without a cached answer are flagged",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="accept cached answers that data/vision_manifest.json does not list, and list them",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=available_cores(),
        help="processes that parse documents at the same time (default: every usable core)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    pages_path = root / "data" / "parsed" / "pages.jsonl"
    report_path = root / "docs" / "results" / "m2-parse-report.md"
    ledger = Ledger(root / "runs")
    cache = VisionCache(root / "data" / "vision_cache.jsonl")  # local only: it holds RBI's text
    manifest_path = root / "data" / "vision_manifest.json"
    recipes_path = root / "data" / "vision_recipes.jsonl"
    overrides = read_overrides(root / "data" / "guard_overrides.json")
    damage_path = root / "docs" / "results" / "m2-guard-damage.md"

    def load_pdf(document: Document) -> bytes:
        return read_verified_pdf(document, raw_dir)

    parsed: list[ParsedDocument] = []
    try:
        documents = load_manifest(root / "data" / "manifest.csv")
        started = time.perf_counter()
        print(f"Parsing {len(documents)} documents in {args.workers} processes", flush=True)
        for document in parse_corpus(documents, raw_dir, args.workers):
            parsed.append(document)
            done = document.stats
            print(
                f"{done.document_id}: {done.pages} pages, {done.chars:,} chars, "
                f"{len(done.low_text_pages)} low_text, removed {done.cleaning.repeated_lines} "
                f"repeated + {done.cleaning.page_numbers} page-number lines, "
                f"{len(document.damaged_pages)} damaged [{time.perf_counter() - started:.0f}s]",
                flush=True,
            )

        parsed.sort(key=lambda document: document.document.document_id)  # as with one process
        after_text = parsed
        parsed, glyph_pages = repair_by_glyphs(after_text, load_pdf, overrides)
        print(
            f"Glyph repair: {sum(page.fixed for page in glyph_pages)} of {len(glyph_pages)} pages "
            "fixed, the others go to vision with corrected letters",
            flush=True,
        )
        manifest, recipes = read_manifest(manifest_path), read_recipes(recipes_path)
        rebuilt, failed = rebuild_answers(parsed, recipes, manifest)
        for answer in rebuilt:
            cache.lend(answer)
        print(
            f"Recipes: {len(rebuilt)} answers rebuilt and equal to the manifest, "
            f"{len(failed)} not{': ' + ', '.join(failed) if failed else ''}",
            flush=True,
        )
        if not args.update_manifest:
            check_cache(parsed, cache, manifest, load_pdf, overrides)
        cost = estimate(parsed, cache, load_pdf, overrides)
        print(
            f"Vision estimate: {cost.pending_pages} pages, {cost.pages_to_send} to send: "
            f"~{cost.input_tokens:,} input + ~{cost.output_tokens:,} output tokens, "
            f"~${cost.expected_usd:.3f} if each next answer passes, "
            f"at most ${cost.worst_case_usd:.3f} if every page climbs to the last model",
            flush=True,
        )
        client, unavailable = None, "vision is off (--no-vision)"
        if cost.pages_to_send and not args.no_vision:
            run_id = f"m2-vision-{datetime.now(UTC).date().isoformat()}"
            client, unavailable = vision_client(ledger, run_id)
        result = escalate(parsed, cache, load_pdf, client, unavailable, overrides)
    except (CorpusError, ParsingError, GuardError, ManifestError) as error:
        print(error, file=sys.stderr)
        return 1

    stats = [document.stats for document in result.documents]
    records = [record for document in result.documents for record in document.records]
    sha256 = write_pages(records, pages_path)
    write_manifest(updated_manifest(parsed, result, manifest), manifest_path)
    write_recipes(updated_recipes(parsed, result, recipes), recipes_path)
    damage_test = damage_path.read_text(encoding="utf-8").strip() if damage_path.exists() else ""
    repair_section = render_repair_section(
        after_text, glyph_pages, result, ledger, overrides, damage_test
    )
    report = render_report(stats, sha256, repair_section)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    totals = corpus_totals(stats)
    print(
        f"{totals.documents} documents, {totals.pages} pages, {totals.chars:,} chars "
        f"(~{totals.approx_tokens:,} tokens), {totals.low_text_pages} low_text pages, "
        f"removed {totals.repeated_lines} repeated + {totals.page_numbers} page-number lines"
    )
    print(
        f"Vision: {result.api_calls} API calls, {result.cache_hits} cache hits, "
        f"{len(result.flagged)} pages flagged"
    )
    for document_id, page, reason in result.flagged:
        print(f"  flagged {document_id} p{page}: {reason}")
    print(f"Wrote {pages_path.relative_to(root)} (sha256 {sha256})")
    print(f"Wrote {report_path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

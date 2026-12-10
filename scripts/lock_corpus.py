"""Lock the RBI Master Directions in data/sources.txt into data/manifest.csv and data/raw/."""

import argparse
import sys
from pathlib import Path

from rag_eval.corpus import CorpusError, load_manifest, lock_corpus


def main(argv: list[str] | None = None) -> int:
    """Lock the repo's sources, print one line per document and a total, return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="accept PDFs whose SHA-256 changed since the last lock (RBI edits PDFs in place)",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        help="read the PDFs from this folder (saved from a browser) instead of downloading "
        "them; a run lists the URL of every PDF missing from it",
    )
    args = parser.parse_args(argv)
    pdf_dir = args.pdf_dir.expanduser() if args.pdf_dir else None

    data_dir = Path(__file__).resolve().parents[1] / "data"
    manifest = data_dir / "manifest.csv"
    try:
        for status in lock_corpus(
            data_dir / "sources.txt",
            manifest,
            data_dir / "raw",
            refresh=args.refresh,
            pdf_dir=pdf_dir,
        ):
            print(status, flush=True)
        documents = load_manifest(manifest)
    except CorpusError as error:
        print(error, file=sys.stderr)
        return 1

    total_bytes = sum(document.bytes for document in documents)
    print(f"{len(documents)} documents, {total_bytes / 1_000_000:.1f} MB total")
    return 0


if __name__ == "__main__":
    sys.exit(main())

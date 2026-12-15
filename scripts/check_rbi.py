"""Compare the PDFs in data/raw with the ones RBI publishes now. Writes nothing."""

import sys
from collections import Counter
from pathlib import Path

from rag_eval.corpus import CorpusError, check_rbi, load_manifest


def main() -> int:
    """Print one line per document and a total -> 0, or 1 if the manifest can't be read."""
    manifest = Path(__file__).resolve().parents[1] / "data" / "manifest.csv"
    counts: Counter[str] = Counter()
    try:
        total = len(load_manifest(manifest))
        for check in check_rbi(manifest):
            counts[check.status] += 1
            detail = f": {check.detail}" if check.detail else ""
            label = check.status.replace("_", "-").capitalize()
            print(f"{label} {check.document_id}{detail}", flush=True)
    except CorpusError as error:
        print(error, file=sys.stderr)
        return 1
    same, by_page, changed = counts["same"], counts["same_page"], counts["changed"]
    print(
        f"RBI check: {same} same file, {by_page} same page, {changed} changed, "
        f"{total - same - by_page - changed} not checked"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

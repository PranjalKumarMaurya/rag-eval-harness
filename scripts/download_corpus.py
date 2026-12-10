"""Download the RBI Master Direction PDFs in data/manifest.csv and verify their checksums."""

import sys
from pathlib import Path

from rag_eval.corpus import CorpusError, download_corpus


def main() -> int:
    """Download the repo's manifest and return the command exit code."""
    data_dir = Path(__file__).resolve().parents[1] / "data"
    try:
        for status in download_corpus(data_dir / "manifest.csv", data_dir / "raw"):
            print(status)
    except CorpusError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

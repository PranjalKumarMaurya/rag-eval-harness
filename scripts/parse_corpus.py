"""Parse the verified local corpus and print one JSON object per section."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from rag_eval.corpus import CorpusError
from rag_eval.parsing import parse_corpus


def main() -> int:
    """Print parsed sections as JSONL and return the command exit code."""
    data_dir = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=data_dir / "manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=data_dir / "raw")
    args = parser.parse_args()

    try:
        sections = parse_corpus(args.manifest, args.raw_dir)
    except CorpusError as error:
        print(error, file=sys.stderr)
        return 1

    for section in sections:
        print(json.dumps(asdict(section)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

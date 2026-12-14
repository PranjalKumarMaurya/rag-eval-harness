"""Damage test for the vision guard: how many small errors does each guard version notice?

Run with: uv run python experiments/guard_damage_test.py

Needs data/raw (the download script) and the local data/vision_cache.jsonl. Makes no API call.
The cache is not committed, because it holds converted RBI text. With a cache of your own the
counts will differ a little, because the answers do.

1. Takes the first cached answer to each page, so a later answer to a page cannot change the table.
2. Makes one change at a time to it: a number changed by 1, or a table row or prose line deleted.
3. Asks each guard version. A change counts as caught if the guard now gives a reason for rejection
   that it does not give for the undamaged answer.
4. Writes docs/results/m2-guard-damage.md.

The older guard versions are kept here as small frozen copies, so the table can be reproduced
without checking out old commits.
"""

import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

from rag_eval.parsing import (
    WRONG_SCRIPT,
    damage,
    is_doubled,
    markdown_table,
    normalise,
    strip_glued_headers,
    strip_markup,
)
from rag_eval.vision import CacheEntry, VisionCache, page_blocks

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "vision_cache.jsonl"
RESULT = ROOT / "docs" / "results" / "m2-guard-damage.md"

# The running headers that cleaning removes, copied from docs/results/m2-parse-report.md. Finding
# them again would mean parsing both documents in full.
HEADERS = {
    "rbi-13399": (
        "_Reserve Bank of India (Commercial Banks - Capital Charge for Credit Risk – "
        "Standardised Approach) Directions, #_",
    ),
    "rbi-13400": (
        "_Reserve Bank of India (Commercial Banks-Asset Classification, Provisioning and "
        "Income Recognition) Directions, #_",
    ),
}

Check = Callable[[str], str | None]  # an answer -> why it is rejected, or None
LATEX = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$", re.DOTALL)

# --- guards v3 and v4, frozen ----------------------------------------------------------------

_WORD = re.compile(r"\d+|[^\W\d_]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_MATH_DIGITS = re.compile(r"[\U0001d7ce-\U0001d7ff]{3,}")
_DIGIT_GAP = re.compile(r"(?<=\d)(?:[*_~]|</?\w+>)+(?=[\d.])|(?<=\d)(?=[²³¹⁰-₟])")


def _tokens(pattern: re.Pattern[str], text: str) -> Counter[str]:
    plain = unicodedata.normalize("NFKC", strip_markup(_DIGIT_GAP.sub(" ", text))).casefold()
    return Counter(pattern.findall(plain))


def _page_text(blocks: list[dict], headers: tuple[str, ...]) -> tuple[str, str]:
    """A page's blocks -> its text outside and inside math fonts, less header and page number."""
    repeated = {normalise(strip_markup(header)) for header in headers}
    lines = []
    for line in (line for block in blocks for line in block.get("lines", [])):
        text = "".join(span["text"] for span in line["spans"]).strip()
        if text and normalise(text) not in repeated:
            baseline = max(span["origin"][1] for span in line["spans"])
            lines.append((baseline, text, line["spans"]))
    lowest = max(lines, key=lambda line: line[:2])
    if re.fullmatch(r"\d{1,4}", lowest[1]):
        lines.remove(lowest)
    prose, formulas = (
        "\n".join(
            " ".join(span["text"] for span in spans if ("Math" in span["font"]) == math_font)
            for _, _, spans in lines
        )
        for math_font in (False, True)
    )
    formulas = WRONG_SCRIPT.sub(" ", formulas)
    formulas = _MATH_DIGITS.sub(lambda run: " " if is_doubled(run[0]) else run[0], formulas)
    return prose, formulas


def number_guard(blocks: list[dict], headers: tuple[str, ...], *, formula_numbers: bool) -> Check:
    """A page -> guard v3, or with `formula_numbers` guard v4: 98% of words and every number."""
    prose, formulas = _page_text(blocks, headers)
    words = _tokens(_WORD, prose)
    numbers = _tokens(_NUMBER, prose)
    if formula_numbers:
        numbers += _tokens(_NUMBER, formulas)

    def check(answer: str) -> str | None:
        if damage(answer):
            return "damage"
        if (_tokens(_WORD, answer) & words).total() / words.total() < 0.98:
            return "word recall"
        return "numbers missing" if numbers - _tokens(_NUMBER, answer) else None

    return check


def guards(entry: CacheEntry, content: bytes) -> dict[str, Check]:
    """An answer's page -> each guard version to compare, by name."""
    blocks = page_blocks(content, entry.page)
    headers = HEADERS.get(entry.document_id, ())
    return {
        "v3": number_guard(blocks, headers, formula_numbers=False),
        "v4": number_guard(blocks, headers, formula_numbers=True),
    }


# --- damage ----------------------------------------------------------------------------------


def damaged_copies(answer: str) -> Iterator[tuple[str, str]]:
    """An answer -> (kind of damage, the answer with one such change), for every place it fits."""
    formulas = [match.span() for match in LATEX.finditer(answer)]
    for number in re.finditer(r"\d+", answer):
        inside = any(start <= number.start() < end for start, end in formulas)
        kind = "number changed by 1, " + ("in a formula" if inside else "outside formulas")
        yield kind, f"{answer[: number.start()]}{int(number[0]) + 1}{answer[number.end() :]}"
    lines = answer.splitlines()
    for index, line in enumerate(lines):
        if _tokens(_WORD, line).total() < 2 or line.startswith(("|---", "$$")):
            continue
        kind = "table row deleted" if line.startswith("|") else "prose line deleted"
        yield kind, "\n".join(lines[:index] + lines[index + 1 :])


# --- the test --------------------------------------------------------------------------------


def main() -> int:
    """Run the damage test, print and write its table, and return the exit code."""
    if not CACHE.exists():
        print(f"{CACHE.relative_to(ROOT)} is missing: run scripts/parse_corpus.py first")
        return 1
    first: dict[tuple[str, int], CacheEntry] = {}
    for entry in VisionCache(CACHE).entries():
        first.setdefault((entry.document_id, entry.page), entry)

    cases: Counter[str] = Counter()
    caught: dict[str, Counter[str]] = {}
    for (document_id, _), entry in sorted(first.items()):
        content = (ROOT / "data" / "raw" / f"{document_id}.pdf").read_bytes()
        answer, _ = strip_glued_headers(entry.text, HEADERS.get(document_id, ()))
        checks = guards(entry, content)
        undamaged = {name: check(answer) for name, check in checks.items()}
        for kind, copy in damaged_copies(answer):
            cases[kind] += 1
            for name, check in checks.items():
                reason = check(copy)
                caught.setdefault(name, Counter())[kind] += reason not in (None, undamaged[name])

    names = list(caught)
    table = markdown_table(
        ["damage", "cases", *(f"guard {name} caught" for name in names)],
        [[kind, str(n), *(str(caught[name][kind]) for name in names)] for kind, n in cases.items()],
    )
    RESULT.write_text(
        "<!-- Generated by experiments/guard_damage_test.py -->\n\n"
        f"One change at a time to the first answer to each of {len(first)} pages:\n\n{table}\n",
        encoding="utf-8",
    )
    print(table)
    print(f"\nWrote {RESULT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

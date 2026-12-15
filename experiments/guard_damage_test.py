"""Damage test for the vision guard: how many small errors does each guard version notice?

Run with: uv run python experiments/guard_damage_test.py

Needs data/raw (the download script) and the local data/vision_cache.jsonl. Makes no API call.
The cache is not committed, because it holds converted RBI text. With a cache of your own the
counts will differ a little, because the answers do.

1. Takes the first cached answer to each page, so a later answer to a page cannot change the table.
2. Makes one change at a time to it: a number changed, added or swapped with the next one in its
   line, a formula letter changed, or a table row or prose line deleted.
3. Asks each guard version. A change counts as caught if the guard now gives a reason for rejection
   that it does not give for the undamaged answer.
4. Counts the undamaged answers that each version rejects, over all cached answers.
5. Writes docs/results/m2-guard-damage.md.

v5 is the guard in use (rag_eval.guard). v3 and v4 are kept here as small frozen copies, so the
table can be reproduced without checking out old commits.
"""

import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

from rag_eval.glyphs import page_characters
from rag_eval.guard import (
    GUARD_VERSION,
    Override,
    build_reference,
    page_blocks,
    read_overrides,
    rejection,
)
from rag_eval.parsing import (
    WRONG_SCRIPT,
    damage,
    is_doubled,
    markdown_table,
    normalise,
    strip_glued_headers,
    strip_markup,
)
from rag_eval.vision import CacheEntry, VisionCache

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


def guards(entry: CacheEntry, overrides: list[Override]) -> dict[str, Check]:
    """An answer -> each guard version, set up for its page, by name."""
    content = (ROOT / "data" / "raw" / f"{entry.document_id}.pdf").read_bytes()
    blocks = page_blocks(content, entry.page)
    headers = HEADERS.get(entry.document_id, ())
    here = [o for o in overrides if (o.document_id, o.page) == (entry.document_id, entry.page)]
    reference = build_reference(blocks, page_characters(content, entry.page), headers, here)
    return {
        "v3": number_guard(blocks, headers, formula_numbers=False),
        "v4": number_guard(blocks, headers, formula_numbers=True),
        GUARD_VERSION.removeprefix("m2-guard-"): lambda a: rejection(a, "end_turn", reference),
    }


# --- damage ----------------------------------------------------------------------------------


def damaged_copies(answer: str) -> Iterator[tuple[str, str]]:
    """An answer -> (kind of damage, the answer with one such change), for every place it fits."""
    formulas = [match.span() for match in LATEX.finditer(answer)]
    for number in re.finditer(r"\d+", answer):
        before, after = answer[: number.start()], answer[number.end() :]
        inside = any(start <= number.start() < end for start, end in formulas)
        place = "in a formula" if inside else "outside formulas"
        yield f"number changed by 1, {place}", f"{before}{int(number[0]) + 1}{after}"
        yield f"number added, {place}", f"{before}{number[0]} 7 {after}"
    for start, end in formulas:
        for letter in re.finditer(r"\\rho|(?<![\\A-Za-z])[A-Za-z](?![A-Za-z{])", answer[start:end]):
            other = "p" if letter[0] == "\\rho" else letter[0].swapcase()
            at, until = start + letter.start(), start + letter.end()
            yield "formula letter changed (ρ to p, K to k)", f"{answer[:at]}{other}{answer[until:]}"
    for line in re.finditer(r".+", answer):
        if line[0].startswith("|---"):
            continue
        kind = "table row" if line[0].startswith("|") else "prose line"
        found = list(re.finditer(r"\d+(?:\.\d+)?", line[0]))
        for one, two in zip(found, found[1:], strict=False):
            if one[0] != two[0]:
                swapped = f"{line[0][: one.start()]}{two[0]}{line[0][one.end() : two.start()]}"
                swapped += f"{one[0]}{line[0][two.end() :]}"
                yield (
                    f"two neighbouring numbers swapped, {kind}",
                    answer[: line.start()] + swapped + answer[line.end() :],
                )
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
    overrides = read_overrides(ROOT / "data" / "guard_overrides.json")
    entries = VisionCache(CACHE).entries()
    cases: Counter[str] = Counter()
    caught: dict[str, Counter[str]] = {}
    rejected: dict[str, list[str]] = {}
    seen: set[tuple[str, int]] = set()
    for entry in entries:
        answer, _ = strip_glued_headers(entry.text, HEADERS.get(entry.document_id, ()))
        checks = guards(entry, overrides)
        undamaged = {name: check(answer) for name, check in checks.items()}
        for name, reason in undamaged.items():
            rejected.setdefault(name, [])
            if reason:
                step = f"{entry.model}, {entry.prompt_version}"
                rejected[name].append(f"{entry.document_id} p{entry.page} ({step}): {reason}")
        if (entry.document_id, entry.page) in seen:
            continue
        seen.add((entry.document_id, entry.page))
        for kind, copy in damaged_copies(answer):
            cases[kind] += 1
            for name, check in checks.items():
                reason = check(copy)
                caught.setdefault(name, Counter())[kind] += reason not in (None, undamaged[name])

    names = list(caught)
    rows = [
        [kind, str(cases[kind]), *(str(caught[n][kind]) for n in names)] for kind in sorted(cases)
    ]
    rows.append(
        ["undamaged answers rejected", str(len(entries)), *(str(len(rejected[n])) for n in names)]
    )
    table = markdown_table(["damage", "cases", *(f"guard {name}" for name in names)], rows)
    refused = "\n".join(f"- {line}" for line in rejected[names[-1]]) or "- none"
    text = (
        f"One change at a time to the first answer to each of {len(seen)} pages, and how many of "
        f"the changes each guard version caught:\n\n{table}\n\n"
        f"Undamaged answers that {names[-1]} rejects:\n\n{refused}"
    )
    RESULT.write_text(
        f"<!-- Generated by experiments/guard_damage_test.py -->\n\n{text}\n", encoding="utf-8"
    )
    print(text)
    print(f"\nWrote {RESULT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

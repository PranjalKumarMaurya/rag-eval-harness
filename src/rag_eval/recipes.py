"""Repair recipes: how to turn a page's free parse into the accepted vision answer, without a model.

The accepted answers are converted RBI text, so the repository does not hold them. A recipe holds
only what a clone cannot make itself: "copy characters 0 to 812 of your own page, insert this
formula, copy 815 to 1400". The manifest's hash proves that the rebuilt answer is the accepted one.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

from rag_eval.parsing import ParsedDocument
from rag_eval.vision import RECIPE_RUN, CacheEntry, ManifestEntry, VisionResult

_TOKEN = re.compile(r"\s+|\w+|[^\w\s]")  # together they cover every character of a text

Step = tuple[int, int] | str  # characters to copy from the page, or text to insert


@dataclass(frozen=True)
class Recipe:
    """The steps that turn one page's text before vision into its accepted answer."""

    document_id: str
    page: int
    steps: tuple[Step, ...]


def make_steps(page: str, answer: str) -> tuple[Step, ...]:
    """A page's text before vision and the accepted answer -> the steps from one to the other."""
    old, new = _TOKEN.findall(page), _TOKEN.findall(answer)
    starts = [0]  # where each token of the page starts
    for token in old:
        starts.append(starts[-1] + len(token))
    steps: list[Step] = []
    for kind, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if kind == "equal":
            steps.append((starts[a], starts[b]))
        elif kind != "delete":
            steps.append("".join(new[c:d]))
    return tuple(steps)


def follow(steps: tuple[Step, ...], page: str) -> str:
    """Steps and a page's text before vision -> the answer. On another text it is nonsense."""
    return "".join(step if isinstance(step, str) else page[step[0] : step[1]] for step in steps)


def read_recipes(path: Path) -> list[Recipe]:
    """Path of vision_recipes.jsonl -> its recipes; none if the file does not exist."""
    if not path.exists():
        return []
    # Split at "\n" only. str.splitlines() also splits at U+0085, U+2028 and U+2029, which
    # json.dumps(ensure_ascii=False) leaves unescaped in a recipe's text. ("\r" is always escaped,
    # and read_text turns a Windows "\r\n" into "\n".)
    lines = path.read_text(encoding="utf-8").split("\n")
    items = [json.loads(line) for line in lines if line]
    return [
        Recipe(
            item["document_id"],
            item["page"],
            tuple(step if isinstance(step, str) else (step[0], step[1]) for step in item["steps"]),
        )
        for item in items
    ]


def write_recipes(recipes: list[Recipe], path: Path) -> None:
    """Recipes -> the file, one page per line, sorted by document and page."""
    ordered = sorted(recipes, key=lambda recipe: (recipe.document_id, recipe.page))
    lines = [json.dumps(asdict(recipe), ensure_ascii=False) + "\n" for recipe in ordered]
    path.write_text("".join(lines), encoding="utf-8")


def rebuild_answers(
    documents: list[ParsedDocument], recipes: list[Recipe], manifest: list[ManifestEntry]
) -> tuple[list[CacheEntry], list[str]]:
    """Documents before vision, recipes, manifest -> the answers rebuilt, and the pages that failed.

    An answer counts only if the PDF and the answer both have the manifest's hash. So a changed PDF,
    or a parser that gives other text on this machine, can never produce a wrong page: that page is
    listed as failed and goes to vision.
    """
    by_page = {(recipe.document_id, recipe.page): recipe for recipe in recipes}
    listed = {(entry.document_id, entry.page): entry for entry in manifest}
    rebuilt, failed = [], []
    for parsed in documents:
        for record in parsed.records:
            page = (record.document_id, record.page)
            if not record.pending or page not in by_page or page not in listed:
                continue
            entry = listed[page]
            answer = follow(by_page[page].steps, record.text)
            same = hashlib.sha256(answer.encode("utf-8")).hexdigest() == entry.answer_sha256
            if not same or parsed.document.sha256 != entry.pdf_sha256:
                failed.append(f"{record.document_id} p{record.page}")
                continue
            rebuilt.append(
                CacheEntry(
                    pdf_sha256=entry.pdf_sha256,
                    page=entry.page,
                    model=entry.model,
                    prompt_version=entry.prompt_version,
                    document_id=entry.document_id,
                    run_id=RECIPE_RUN,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    stop_reason="end_turn",
                    accepted=True,
                    reason=None,
                    output=answer,
                    guard_version=entry.guard_version,
                )
            )
    return rebuilt, failed


def updated_recipes(
    documents: list[ParsedDocument], result: VisionResult, recipes: list[Recipe]
) -> list[Recipe]:
    """Documents before vision, the result, the old recipes -> the new recipes.

    A page that used an answer gets the recipe for it. A page still waiting for one keeps its old
    recipe, and a page that no longer needs vision loses it, as in the manifest.
    """
    texts = {(r.document_id, r.page): r.text for d in documents for r in d.records if r.pending}
    new = {(r.document_id, r.page): r for r in recipes if (r.document_id, r.page) in texts}
    for attempt in result.used:
        page = (attempt.entry.document_id, attempt.entry.page)
        new[page] = Recipe(*page, make_steps(texts[page], attempt.entry.output))
    return list(new.values())

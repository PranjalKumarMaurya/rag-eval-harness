"""Record one real Anthropic answer to a synthetic page, for the offline contract test.

It makes ONE paid call (Claude Haiku 5.5, about $0.002, at most about $0.009) through the
budget-checked client, so the call is in the spend ledger and within the budget. Run it yourself,
with the keys from .env:

    uv run --env-file .env python scripts/record_contract.py

It sends what the vision rung sends: tests/fixtures/contract/page.md (Markdown as a parser gives it,
with one damaged formula) and an image of page.html. Then it writes the API's answer to
tests/fixtures/contract/anthropic_response.json, and the request, with the image as its SHA-256, to
anthropic_request.json. The page is invented text: no RBI text is sent or saved.
"""

import base64
import copy
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from rag_eval.config import ConfigError, load_settings
from rag_eval.llm import (
    BudgetedClient,
    BudgetExceeded,
    BudgetGuard,
    Ledger,
    ProviderError,
    TextOutput,
    cost_usd,
)
from rag_eval.llm.anthropic_provider import Recorded, anthropic_provider, recording_sdk
from rag_eval.parsing import damage
from rag_eval.vision import (
    HAIKU,
    MAX_OUTPUT_TOKENS,
    PROMPTS,
    PROVIDER,
    build_request,
    estimate_input_tokens,
    page_png,
)

PROMPT_VERSION = "m2-glyph-v1"  # the ladder's first step
PLANTED_DAMAGE = 5  # in page.md: two U+FFFD and three runs of doubled math letters
MARGIN = 60  # points of white around the text on the A4 page


def render(html: str) -> bytes:
    """The page's HTML -> a one-page A4 PDF."""
    with pymupdf.open() as doc:
        page = doc.new_page()  # A4
        page.insert_htmlbox(page.rect + (MARGIN, MARGIN, -MARGIN, -MARGIN), html)
        return doc.tobytes()


def without_image(request: dict) -> dict:
    """A Messages API request -> a copy whose image data is replaced by the data's SHA-256."""
    copied = copy.deepcopy(request)
    source = copied["messages"][0]["content"][0]["source"]
    png = base64.standard_b64decode(source["data"])
    source["data"] = f"sha256:{hashlib.sha256(png).hexdigest()}"
    return copied


def write_json(value: object, path: Path) -> None:
    """A JSON value -> the file, indented, ending in a newline."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    """Make the one call, save what was sent and answered, and return the exit code."""
    root = Path(__file__).resolve().parents[1]
    folder = root / "tests" / "fixtures" / "contract"
    markdown = (folder / "page.md").read_text(encoding="utf-8").rstrip("\n")
    if (found := damage(markdown)) != PLANTED_DAMAGE:
        print(f"page.md should hold the {PLANTED_DAMAGE} planted damaged spots, not {found}.")
        print("Nothing was sent.")
        return 1
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"{error}\nRun: uv run --env-file .env python scripts/record_contract.py")
        return 1

    content = render((folder / "page.html").read_text(encoding="utf-8"))
    request = build_request(
        page_png(content, 1, PROMPTS[PROMPT_VERSION].dpi), markdown, PROMPT_VERSION
    )
    tokens_in = estimate_input_tokens(content, 1, markdown, PROMPT_VERSION)
    worst = cost_usd(PROVIDER, HAIKU, tokens_in, MAX_OUTPUT_TOKENS)
    print(f"One call to {HAIKU}, about {tokens_in:,} input tokens, at most ${worst:.4f}.")

    ledger = Ledger(root / "runs")
    responses: Recorded = []
    key = settings.anthropic_api_key
    client = BudgetedClient(
        provider=PROVIDER,
        provider_fn=anthropic_provider(key, client=recording_sdk(key, responses)),
        run_id=f"m2b-contract-{datetime.now(UTC).date().isoformat()}",
        guard=BudgetGuard(ledger, settings.budget_per_run_usd, settings.budget_total_usd),
        ledger=ledger,
    )
    try:
        result = client.call(
            HAIKU, request, estimated_input_tokens=tokens_in, max_output_tokens=MAX_OUTPUT_TOKENS
        )
    except (BudgetExceeded, ProviderError) as error:
        print(f"No answer, nothing written: {error}")
        return 1

    status, body = responses[-1]
    if status != 200:
        print(f"The last response had HTTP status {status}; nothing written.")
        return 1
    write_json(json.loads(body), folder / "anthropic_response.json")
    write_json({"model": HAIKU, **without_image(request)}, folder / "anthropic_request.json")

    answer = result.output
    if not isinstance(answer, TextOutput):
        raise TypeError(f"expected TextOutput from the provider, got {type(answer)}")
    cost = cost_usd(PROVIDER, HAIKU, result.input_tokens, result.output_tokens)
    print(f"Answered: {result.input_tokens:,} input and {result.output_tokens:,} output tokens,")
    print(f"${cost:.4f} (in the ledger as run {client.run_id}), stop reason {answer.stop_reason}.")
    print(f"Wrote {folder / 'anthropic_response.json'} and {folder / 'anthropic_request.json'}.")
    print("Next: uv run pytest -q tests/test_anthropic_provider.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

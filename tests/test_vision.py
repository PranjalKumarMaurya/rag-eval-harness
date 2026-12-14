"""The vision rung: small PDFs, a fake provider and a temp ledger. No network, no pymupdf4llm."""

import base64
import functools
import hashlib
import json
from datetime import date

import pymupdf
import pytest

from rag_eval.corpus import Document
from rag_eval.llm import ProviderError, ProviderResult, TextOutput
from rag_eval.parsing import Cleaning, PageRecord, ParsedDocument, damage
from rag_eval.vision import (
    MAX_OUTPUT_TOKENS,
    MODEL,
    VisionCache,
    escalate,
    estimate,
    reference_words,
    render_repair_section,
    vision_client,
    word_recall,
    words,
)

PROSE = "The exposure amount after risk mitigation shall be calculated by a bank each quarter."
DAMAGED = f"{PROSE}\n\n4 5 �"
GOOD = f"{PROSE}\n\n$$\\frac{{4}}{{5}}$$"


class VisionProvider:
    """Returns the given answers in turn (the last one repeats); raises any that is an error."""

    def __init__(self) -> None:
        self.answers: list[TextOutput | Exception] = [TextOutput(GOOD, "end_turn")]
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, model: str, request: dict) -> ProviderResult:
        answer = self.answers[min(len(self.calls), len(self.answers) - 1)]
        self.calls.append((model, request))
        if isinstance(answer, Exception):
            raise answer
        return ProviderResult(output=answer, input_tokens=4_000, output_tokens=1_000)


@pytest.fixture
def fake_provider() -> VisionProvider:
    """Replaces conftest's provider, so make_client builds a client around this one."""
    return VisionProvider()


@pytest.fixture
def cache(tmp_path) -> VisionCache:
    return VisionCache(tmp_path / "vision_cache.jsonl")


@functools.lru_cache  # PyMuPDF gives each PDF a random id, so building it twice changes its hash
def make_pdf(pages: int) -> bytes:
    """A PDF with PROSE on each page."""
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(72, 100, 523, 200), PROSE, fontsize=11)
    return doc.tobytes()


def make_parsed(texts: list[str]) -> tuple[ParsedDocument, bytes]:
    """Page texts as the deterministic repair left them -> a parsed document and its PDF."""
    content = make_pdf(len(texts))
    document = Document(
        document_id="rbi-90001",
        title="Sample",
        citation_url="https://example.org/1",
        pdf_url="https://example.org/1.pdf",
        sha256=hashlib.sha256(content).hexdigest(),
        bytes=len(content),
        retrieved_on=date(2026, 12, 11),
        updated_as_on=None,
        license="RBI public document; not redistributed",
    )
    records = [
        PageRecord("rbi-90001", n, "Sample", "u", text, len(text), False, "none", damage(text))
        for n, text in enumerate(texts, start=1)
    ]
    damaged = tuple(record.page for record in records if record.damage)
    return ParsedDocument(document, records, Cleaning(0, 0, ()), damaged), content


def run(texts, cache, client, unavailable=""):
    """Escalate one document; returns the result and its page records."""
    parsed, content = make_parsed(texts)
    result = escalate([parsed], cache, lambda document: content, client, unavailable)
    return result, result.documents[0].records


# --- which pages go, and what is sent --------------------------------------------------------


def test_only_the_still_damaged_page_goes_to_vision(cache, make_client, fake_provider, ledger):
    result, records = run([PROSE, DAMAGED], cache, make_client())
    assert [(r.repair, r.damage) for r in records] == [("none", 0), ("vision", 0)]
    assert records[0].text == PROSE
    assert records[1].text == GOOD
    assert records[1].chars == len(GOOD)
    assert (result.api_calls, result.cache_hits, result.flagged) == (1, 0, [])
    assert len(fake_provider.calls) == 1


def test_request_holds_the_page_image_and_the_markdown_as_tagged_data(
    cache, make_client, fake_provider
):
    run([DAMAGED], cache, make_client())
    [(model, request)] = fake_provider.calls
    assert model == MODEL
    assert request["max_tokens"] == MAX_OUTPUT_TOKENS
    image, text = request["messages"][0]["content"]
    png = base64.b64decode(image["source"]["data"])
    pixmap = pymupdf.Pixmap(png)
    assert (pixmap.width, pixmap.height) == (1240, 1755)  # A4 at 150 dpi
    assert f"<page_markdown>\n{DAMAGED}\n</page_markdown>" in text["text"]


def test_a_code_fence_around_the_whole_answer_is_removed(cache, make_client, fake_provider):
    fake_provider.answers = [TextOutput(f"```markdown\n{GOOD}\n```", "end_turn")]
    _, [record] = run([DAMAGED], cache, make_client())
    assert record.text == GOOD


# --- the guard -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (TextOutput(DAMAGED, "end_turn"), "U+FFFD"),
        (TextOutput(f"{PROSE} \U0001d43e\U0001d43e", "end_turn"), "damaged text"),
        (TextOutput("The exposure amount. $x$", "end_turn"), "word recall"),
        (TextOutput(GOOD, "max_tokens"), "stopped early (max_tokens)"),
        (TextOutput("", "refusal"), "stopped early (refusal)"),
        (TextOutput("", "end_turn"), "empty"),
    ],
)
def test_a_bad_answer_is_rejected_flagged_and_the_page_keeps_its_text(
    cache, make_client, fake_provider, answer, reason
):
    fake_provider.answers = [answer]
    result, [record] = run([DAMAGED], cache, make_client())
    assert (record.repair, record.text) == ("flagged", DAMAGED)
    assert record.damage == 1
    [(document_id, page, why)] = result.flagged
    assert (document_id, page) == ("rbi-90001", 1)
    assert reason in why


def test_reference_words_leave_out_formulas_header_and_page_number():
    def line(y: float, *spans: tuple[str, str]) -> dict:
        return {"bbox": (0, 0, 0, y), "spans": [{"font": f, "text": t} for f, t in spans]}

    blocks = [
        {"lines": [line(40, ("Arial", "Directions, 2026"))]},
        {"type": 1},  # an image block has no lines
        {"lines": [line(100, ("Arial", "where "), ("CambriaMath", "KK"), ("Arial", " is 35"))]},
        {"lines": [line(800, ("Arial", "47"))]},
    ]
    assert reference_words(blocks, {"Directions, #"}) == words("where is 35")


def test_word_recall_counts_repeats():
    assert word_recall("bank bank shall", words("bank bank bank shall")) == 0.75
    assert word_recall("**Bank** <u>shall</u>", words("bank shall")) == 1.0


# --- the cache -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "repair"), [(GOOD, "vision"), ("The exposure amount.", "flagged")]
)
def test_a_cached_answer_makes_no_call_and_gives_the_same_pages(
    cache, make_client, fake_provider, ledger, answer, repair
):
    fake_provider.answers = [TextOutput(answer, "end_turn")]
    first, first_records = run([DAMAGED], cache, make_client())
    assert first_records[0].repair == repair

    # A new process: the cache is read back from disk, and there is no client at all.
    second, second_records = run([DAMAGED], VisionCache(cache.path), None, "no key")
    assert second_records == first_records
    assert (second.api_calls, second.cache_hits) == (0, 1)
    assert len(fake_provider.calls) == 1

    parsed, _ = make_parsed([DAMAGED])
    sections = [render_repair_section([parsed], result, ledger) for result in (first, second)]
    assert sections[0] == sections[1]
    assert "| run-1 | 1 | 4,000 | 1,000 | 0.0009 |" in sections[0]


def test_cache_line_holds_the_key_the_cost_and_the_verdict(cache, make_client, fake_provider):
    fake_provider.answers = [TextOutput("The exposure amount.", "end_turn")]
    parsed, _ = make_parsed([DAMAGED])
    run([DAMAGED], cache, make_client())
    [line] = cache.path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(line)
    assert (entry["pdf_sha256"], entry["page"]) == (parsed.document.sha256, 1)
    assert entry["model"] == MODEL
    assert entry["prompt_version"]
    assert (entry["input_tokens"], entry["output_tokens"]) == (4_000, 1_000)
    assert entry["cost_usd"] == pytest.approx(0.0009)  # 4,000 x $0.10 + 1,000 x $0.50 per MTok
    assert entry["accepted"] is False
    assert "word recall" in entry["reason"]


# --- stopping without crashing ---------------------------------------------------------------


def test_budget_refusal_flags_the_remaining_pages_without_a_call(
    cache, make_client, fake_provider, ledger
):
    # One call may cost up to about $0.0085 and then costs $0.0009, so the second is refused.
    result, records = run([DAMAGED] * 3, cache, make_client(per_run_cap_usd=0.009))
    assert [record.repair for record in records] == ["vision", "flagged", "flagged"]
    assert all("budget guard refused" in why for _, _, why in result.flagged)
    assert len(fake_provider.calls) == 1
    assert len(ledger.run_records("run-1")) == 1


def test_missing_key_flags_the_pages_and_names_the_variable(cache, ledger, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "BUDGET_TOTAL_USD", "BUDGET_PER_RUN_USD"):
        monkeypatch.delenv(name, raising=False)
    client, unavailable = vision_client(ledger, "run-1")
    assert client is None
    result, [sound, damaged] = run([PROSE, DAMAGED], cache, client, unavailable)
    assert (sound.repair, damaged.repair) == ("none", "flagged")
    assert "ANTHROPIC_API_KEY" in result.flagged[0][2]


def test_settings_in_the_environment_give_a_client_with_the_per_run_cap(ledger, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    monkeypatch.setenv("BUDGET_TOTAL_USD", "5")
    monkeypatch.setenv("BUDGET_PER_RUN_USD", "0.5")
    client, unavailable = vision_client(ledger, "m2-vision-2026-12-14")
    assert client is not None
    assert (client.run_id, unavailable) == ("m2-vision-2026-12-14", "")


def test_an_api_error_flags_the_page_and_is_not_cached(cache, make_client, fake_provider):
    fake_provider.answers = [ProviderError("OverloadedError"), TextOutput(GOOD, "end_turn")]
    result, records = run([DAMAGED] * 2, cache, make_client())
    assert [record.repair for record in records] == ["flagged", "vision"]
    assert result.flagged == [("rbi-90001", 1, "API error: OverloadedError")]
    _, records = run([DAMAGED] * 2, cache, make_client())  # the next run tries page 1 again
    assert [record.repair for record in records] == ["vision", "vision"]


def test_three_api_errors_in_a_row_stop_the_calls(cache, make_client, fake_provider):
    fake_provider.answers = [ProviderError("AuthenticationError (HTTP 401)")]
    result, records = run([DAMAGED] * 5, cache, make_client())
    assert len(fake_provider.calls) == 3
    assert [record.repair for record in records] == ["flagged"] * 5
    assert "3 API errors in a row" in result.flagged[-1][2]


def test_every_call_writes_one_ledger_line(cache, make_client, fake_provider, ledger):
    good = TextOutput(GOOD, "end_turn")
    fake_provider.answers = [good, ProviderError("x"), TextOutput("", "refusal"), good]
    result, _ = run([DAMAGED] * 4, cache, make_client())
    assert result.api_calls == len(fake_provider.calls) == 4
    lines = ledger.run_records("run-1")
    assert [(line.model, line.status) for line in lines] == [
        (MODEL, "ok"),
        (MODEL, "error"),
        (MODEL, "ok"),
        (MODEL, "ok"),
    ]


# --- estimate and report ---------------------------------------------------------------------


def test_estimate_counts_uncached_pages_only_and_covers_the_real_request(cache, make_client):
    parsed, content = make_parsed([PROSE, DAMAGED, DAMAGED])
    before = estimate([parsed], cache, lambda document: content)
    assert (before.damaged_pages, before.calls) == (2, 2)
    assert before.input_tokens > 2 * 45 * 63  # the image alone is 45 x 63 patches
    assert 0 < before.expected_usd < before.worst_case_usd

    run([PROSE, DAMAGED, DAMAGED], cache, make_client())
    after = estimate([parsed], cache, lambda document: content)
    assert (after.damaged_pages, after.calls, after.worst_case_usd) == (2, 0, 0.0)


def test_report_counts_each_stage_and_lists_flagged_pages(cache, ledger):
    parsed, content = make_parsed([PROSE, DAMAGED])
    result = escalate([parsed], cache, lambda document: content, None, "vision is off")
    section = render_repair_section([parsed], result, ledger)
    assert "| after vision | 1 |" in section
    assert "| flagged | 1 |" in section
    assert "- rbi-90001 p2: vision is off" in section
    assert "no API cost" in section

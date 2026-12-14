"""The vision rung: small PDFs, a fake provider and a temp ledger. No network, no pymupdf4llm."""

import base64
import dataclasses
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
    GUARD_VERSION,
    HAIKU,
    LADDER,
    MAX_OUTPUT_TOKENS,
    PROMPTS,
    ManifestError,
    VisionCache,
    build_reference,
    check_cache,
    escalate,
    estimate,
    numbers,
    read_manifest,
    rejection,
    render_repair_section,
    updated_manifest,
    vision_client,
    word_recall,
    words,
    write_manifest,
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
    assert model == HAIKU
    assert request["max_tokens"] == MAX_OUTPUT_TOKENS
    image, text = request["messages"][0]["content"]
    png = base64.b64decode(image["source"]["data"])
    pixmap = pymupdf.Pixmap(png)
    assert (pixmap.width, pixmap.height) == (1240, 1755)  # A4 at 150 dpi
    assert f"<page_markdown>\n{DAMAGED}\n</page_markdown>" in text["text"]


@pytest.mark.parametrize(
    "answer",
    [f"```markdown\n{GOOD}\n```", f"<page_markdown>\n{GOOD}\n</page_markdown>\n"],
)
def test_a_wrapper_around_the_whole_answer_is_removed_but_cached_as_given(
    cache, make_client, fake_provider, answer
):
    fake_provider.answers = [TextOutput(answer, "end_turn")]
    _, [record] = run([DAMAGED], cache, make_client())
    assert record.text == GOOD
    assert json.loads(cache.path.read_text(encoding="utf-8"))["output"] == answer

    # The same from the cache, where rbi-13159 p155 and p209 have such answers.
    _, [cached] = run([DAMAGED], VisionCache(cache.path), None, "no key")
    assert (cached.repair, cached.text) == ("vision", GOOD)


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


def text_block(*lines: list[str | tuple[str, str]]) -> list[dict]:
    """Lines, each a list of span texts -> the blocks PyMuPDF would give, one line below another.

    A span is its text, in Arial, or a pair of font and text.
    """

    def span(item: str | tuple[str, str], y: int) -> dict:
        font, text = ("Arial", item) if isinstance(item, str) else item
        return {"font": font, "text": text, "origin": (0, y)}

    return [{"lines": [{"spans": [span(i, y) for i in line]} for y, line in enumerate(lines)]}]


def math(text: str) -> tuple[str, str]:
    """Text -> a span in the corpus's formula font."""
    return ("CambriaMath", text)


def test_reference_leaves_out_formula_words_header_and_page_number():
    header, formula, number = text_block(
        ["Directions, 2026"], ["where ", math("KK"), " is 35"], ["47"]
    )[0]["lines"]
    # An image block has no lines. The formula comes last, but the page number is lower on the page.
    blocks = [{"lines": [header]}, {"type": 1}, {"lines": [number]}, {"lines": [formula]}]
    reference = build_reference(blocks, ("_Directions, #_",))
    assert reference.words == words("where is 35")
    assert reference.numbers == {"35": 1}


def test_digits_and_letters_glued_together_match_the_same_text_with_a_space():
    assert words("≤ 10years") == words("≤ 10 years")
    assert words("CET1 capital") == words("CET 1 capital")
    assert words("1 0 years") != words("10 years")  # digits are never glued or split


def test_neighbouring_spans_and_lines_do_not_merge_their_digits():
    superscript = build_reference(text_block(["(1-1", "2", ")"])).words
    assert superscript == words("(1-1^2)")
    assert "12" not in superscript
    assert build_reference(text_block(["43"], ["75 crore"])).words == words("43 75 crore")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.5 and 10years", ["0.5", "10"]),
        ("0.03*2*200*.952", ["0.03", "2", "200", "952"]),  # an asterisk that multiplies
        ("(1-1<sup>2</sup>)", ["1", "1", "2"]),
        ("(1-1²)", ["1", "1", "2"]),
        ("**10** per cent", ["10"]),
        ("16,17", ["16", "17"]),
    ],
)
def test_numbers_are_read_whole_and_never_merged(text, expected):
    assert sorted(numbers(text).elements()) == sorted(expected)


LONG = " ".join([PROSE] * 20)  # 280 words, so one wrong number is far above 98% recall


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("30 per cent, 4 and 4, or 0.5", None),
        ("30 per cent, 4 and 4, or 0.5, or 7", None),  # a fraction may be missing from the PDF
        ("35 per cent, 4 and 4, or 0.5", "numbers missing: 30 ×1"),
        ("30 per cent, 4 and, or 0.5", "numbers missing: 4 ×1"),  # both 4s must be there
        ("30 per cent, 4 and 4, or 5.0", "numbers missing: 0.5 ×1"),
    ],
)
def test_every_number_in_the_text_must_be_in_the_answer(answer, reason):
    reference = build_reference(text_block([LONG], ["30 per cent, 4 and 4, or 0.5"], ["end"]))
    answer = f"{LONG} {answer} end"
    assert word_recall(answer, reference.words) >= 0.98
    assert rejection(answer, "end_turn", reference) == reason


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("The weight is 5 per cent. $RW = 5 * 0.929$", None),
        # The 5 in the formula must not stand in for the one the sentence lost.
        ("The weight is 6 per cent. $RW = 5 * 0.929$", "numbers missing: 5 ×1"),
        ("The weight is 5 per cent. $RW = 5 * 0.992$", "numbers missing: 0.929 ×1"),
    ],
)
def test_a_formula_number_is_counted_on_both_sides(answer, reason):
    blocks = text_block([LONG], ["The weight is 5 per cent."], [math("RRRR= 5 ∗0.929")], ["end"])
    assert rejection(f"{LONG} {answer} end", "end_turn", build_reference(blocks)) == reason


def test_a_formula_set_in_the_body_font_may_be_answered_in_latex():
    # As on rbi-13159 p151. Stripping LaTeX from the answer before counting would reject this.
    blocks = text_block([LONG], ["MT = 1 + 0.8(ML - 1)"], ["end"])
    answer = f"{LONG}\n\n$$M_T = 1 + 0.8(M_L - 1)$$\n\nend"
    assert rejection(answer, "end_turn", build_reference(blocks)) is None


def test_doubled_digits_and_misencoded_brackets_are_not_required():
    def bold(digits: str) -> str:
        return "".join(chr(0x1D7CE + int(digit)) for digit in digits)

    # rbi-13399 p83 stores the bold amount 50.10 as 5555. 1111, and brackets as Malayalam digits.
    blocks = text_block([math(f"= ₹{bold('5555')}. {bold('1111')}")], [math("\u0d6b1 − 11\u0d6f")])
    assert build_reference(blocks).numbers == {"1": 1, "11": 1}


def test_a_changed_number_sends_the_page_up_the_ladder(cache, make_client, fake_provider):
    texts = [f"{LONG} 30 per cent \ufffd"]
    parsed, _ = make_parsed(texts)
    doc = pymupdf.open()
    doc.new_page().insert_textbox(pymupdf.Rect(20, 20, 575, 800), f"{LONG} 30 per cent end")
    content = doc.tobytes()
    wrong, right = f"{LONG} 35 per cent end $x$", f"{LONG} 30 per cent end $x$"
    fake_provider.answers = [TextOutput(wrong, "end_turn"), TextOutput(right, "end_turn")]
    result = escalate([parsed], cache, lambda document: content, make_client())
    assert [a.reason for a in result.attempts] == ["numbers missing: 30 ×1", None]
    assert result.documents[0].records[0].text == right


def test_a_missing_table_row_still_fails_the_guard():
    rows = [("<= 1 year", "0.5"), ("> 1 year, <= 3 years", "2"), ("> 3 years, <= 5 years", "4")]
    rows += [("> 5 years, <= 10 years", "6"), ("> 10 years", "12"), ("All others", "15")]
    reference = build_reference(text_block([PROSE], *([a, b] for a, b in rows)))
    table = [f"|{a.replace(' year', 'year')}|{b}|" for a, b in rows]  # glued, as the parser does
    assert rejection("\n".join([PROSE, *table]), "end_turn", reference) is None
    for gone in range(len(table)):
        kept = table[:gone] + table[gone + 1 :]
        assert "word recall" in rejection("\n".join([PROSE, *kept]), "end_turn", reference)


def test_a_header_copied_into_the_answer_is_cut_before_the_check_and_from_the_page(
    cache, make_client, fake_provider
):
    header = "_Reserve Bank of India (Sample Rules) Directions, 2026_"
    parsed, content = make_parsed([DAMAGED])
    cleaning = Cleaning(1, 0, ((header.replace("2026", "#"), 1),))
    parsed = dataclasses.replace(parsed, cleaning=cleaning)
    fake_provider.answers = [TextOutput(f"> {header} {GOOD}", "end_turn")]
    result = escalate([parsed], cache, lambda document: content, make_client())
    assert result.documents[0].records[0].text == f"> {GOOD}"


def test_word_recall_counts_repeats():
    assert word_recall("bank bank shall", words("bank bank bank shall")) == 0.75
    assert word_recall("**Bank** <u>shall</u>", words("bank shall")) == 1.0


# --- the cache -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "repair", "calls"),
    [(GOOD, "vision", 1), ("The exposure amount.", "flagged", 3)],  # flagged: every step failed
)
def test_a_cached_answer_makes_no_call_and_gives_the_same_pages(
    cache, make_client, fake_provider, ledger, answer, repair, calls
):
    fake_provider.answers = [TextOutput(answer, "end_turn")]
    first, first_records = run([DAMAGED], cache, make_client())
    assert first_records[0].repair == repair

    # A new process: the cache is read back from disk, and there is no client at all.
    second, second_records = run([DAMAGED], VisionCache(cache.path), None, "no key")
    assert second_records == first_records
    assert (second.api_calls, second.cache_hits) == (0, calls)
    assert len(fake_provider.calls) == calls

    parsed, _ = make_parsed([DAMAGED])
    sections = [render_repair_section([parsed], result, ledger) for result in (first, second)]
    assert sections[0] == sections[1]
    assert f"| run-1 | {calls} | {calls * 4_000:,} | {calls * 1_000:,} |" in sections[0]


def test_cache_line_holds_the_key_the_cost_and_the_verdict(cache, make_client, fake_provider):
    fake_provider.answers = [TextOutput("The exposure amount.", "end_turn")]
    parsed, _ = make_parsed([DAMAGED])
    run([DAMAGED], cache, make_client())
    entry = json.loads(cache.path.read_text(encoding="utf-8").splitlines()[0])
    assert (entry["pdf_sha256"], entry["page"]) == (parsed.document.sha256, 1)
    assert entry["model"] == HAIKU
    assert entry["prompt_version"] == "m2-formula-v1"
    assert (entry["input_tokens"], entry["output_tokens"]) == (4_000, 1_000)
    assert entry["cost_usd"] == pytest.approx(0.0009)  # 4,000 x $0.10 + 1,000 x $0.50 per MTok
    assert entry["accepted"] is False
    assert "word recall" in entry["reason"]


# --- the manifest ----------------------------------------------------------------------------


def manifest_after(texts, cache, client, manifest=()):
    """Escalate the pages -> the manifest that run would write."""
    parsed, _ = make_parsed(texts)
    result, _ = run(texts, cache, client, "no key")
    return updated_manifest([parsed], result, list(manifest))


def check(texts, cache, manifest):
    parsed, content = make_parsed(texts)
    check_cache([parsed], cache, manifest, lambda document: content)


def test_manifest_lists_the_accepted_answer_by_hash_and_never_its_text(
    cache, make_client, fake_provider, tmp_path
):
    answer = f"```markdown\n{GOOD}\n```"
    fake_provider.answers = [TextOutput(answer, "end_turn")]
    path = tmp_path / "vision_manifest.json"
    write_manifest(manifest_after([PROSE, DAMAGED], cache, make_client()), path)
    parsed, _ = make_parsed([PROSE, DAMAGED])
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {
            "document_id": "rbi-90001",
            "page": 2,
            "pdf_sha256": parsed.document.sha256,
            "model": HAIKU,
            "prompt_version": "m2-formula-v1",
            "guard_version": GUARD_VERSION,
            "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),  # as given
        }
    ]
    assert PROSE not in path.read_text(encoding="utf-8")
    check([PROSE, DAMAGED], cache, read_manifest(path))  # raises nothing


def test_a_changed_or_unlisted_cached_answer_stops_the_run(cache, make_client):
    manifest = manifest_after([DAMAGED], cache, make_client())
    with pytest.raises(ManifestError, match="rbi-90001 p1"):
        check([DAMAGED], cache, [])
    edited = cache.path.read_text(encoding="utf-8").replace("each quarter", "each quarter ")
    cache.path.write_text(edited, encoding="utf-8")
    with pytest.raises(ManifestError, match="--update-manifest"):
        check([DAMAGED], VisionCache(cache.path), manifest)


def test_a_newer_guard_that_accepts_the_same_answer_still_matches(cache, make_client):
    [entry] = manifest_after([DAMAGED], cache, make_client())
    check([DAMAGED], cache, [dataclasses.replace(entry, guard_version="m2-guard-v1")])


def test_without_a_cache_nothing_is_checked_and_the_manifest_survives(cache, make_client, tmp_path):
    manifest = manifest_after([DAMAGED], cache, make_client())
    empty = VisionCache(tmp_path / "none.jsonl")
    check([DAMAGED], empty, manifest)
    assert manifest_after([DAMAGED], empty, None, manifest) == manifest  # no key: page flagged
    assert manifest_after([PROSE], empty, None, manifest) == []  # the page is not damaged any more


# --- the ladder: Haiku v1, Haiku v2, Sonnet v2 ------------------------------------------------

ACCEPT = TextOutput(GOOD, "end_turn")
REJECT = TextOutput("The exposure amount.", "end_turn")  # low word recall
V1, V2 = "m2-formula-v1", "m2-formula-v2"


def test_ladder_is_the_agreed_order():
    assert LADDER == (
        ("claude-haiku-5-5", V1),
        ("claude-haiku-5-5", V2),
        ("claude-sonnet-5-5", V2),
    )


@pytest.mark.parametrize(
    ("answers", "steps", "repair"),
    [
        ([ACCEPT], [(HAIKU, V1)], "vision"),
        ([REJECT, ACCEPT], [(HAIKU, V1), (HAIKU, V2)], "vision"),
        ([REJECT, REJECT, ACCEPT], list(LADDER), "vision"),
        ([REJECT, REJECT, REJECT], list(LADDER), "flagged"),
    ],
)
def test_a_page_climbs_only_after_a_rejection_and_stops_at_the_first_accepted_answer(
    cache, make_client, fake_provider, answers, steps, repair
):
    fake_provider.answers = answers
    result, [record] = run([DAMAGED], cache, make_client())
    versions = {prompt.system: version for version, prompt in PROMPTS.items()}
    sent = [(model, versions[request["system"]]) for model, request in fake_provider.calls]
    assert sent == steps
    assert [(a.entry.model, a.entry.prompt_version) for a in result.attempts] == steps
    assert record.repair == repair

    # A rerun replays the same climb from the cache and calls nothing.
    again, [record_again] = run([DAMAGED], VisionCache(cache.path), make_client())
    assert (again.api_calls, again.cache_hits) == (0, len(steps))
    assert len(fake_provider.calls) == len(steps)
    assert record_again == record


def test_v2_adds_one_rule_to_v1_and_sends_a_200_dpi_image(cache, make_client, fake_provider):
    fake_provider.answers = [REJECT, ACCEPT]
    run([DAMAGED], cache, make_client())
    (_, first), (_, second) = fake_provider.calls
    added = second["system"].removeprefix(first["system"])
    assert added.startswith("\n- Transcribe the ENTIRE page. Keep every table row and every number")
    image = second["messages"][0]["content"][0]["source"]["data"]
    pixmap = pymupdf.Pixmap(base64.b64decode(image))
    assert (pixmap.width, pixmap.height) == (1653, 2339)


def test_a_failed_call_does_not_climb_to_a_dearer_model(cache, make_client, fake_provider):
    fake_provider.answers = [REJECT, ProviderError("OverloadedError"), ACCEPT]
    result, [record] = run([DAMAGED], cache, make_client())
    assert [model for model, _ in fake_provider.calls] == [HAIKU, HAIKU]
    assert record.repair == "flagged"
    [(_, _, why)] = result.flagged
    assert why.startswith(f"{HAIKU} {V1}: word recall")
    assert why.endswith(f"; {HAIKU} {V2}: API error: OverloadedError")


def test_old_cache_entries_stay_and_only_the_steps_left_are_estimated_and_paid(
    cache, make_client, fake_provider
):
    fake_provider.answers = [REJECT, ProviderError("x")]
    run([DAMAGED], cache, make_client())  # v1 is rejected and cached; the failed v2 call is not
    history = cache.path.read_text(encoding="utf-8")
    parsed, content = make_parsed([DAMAGED])
    cost = estimate([parsed], cache, lambda document: content)
    assert cost.pages_to_send == 1
    assert 0.16 < cost.worst_case_usd < 0.20  # Haiku v2, then Sonnet: 16,000 x $10 per MTok = $0.16

    fake_provider.answers = [ACCEPT]
    result, [record] = run([DAMAGED], cache, make_client())
    assert (result.cache_hits, result.api_calls, record.repair) == (1, 1, "vision")
    assert cache.path.read_text(encoding="utf-8").startswith(history)


def test_sonnet_is_priced_as_sonnet_in_the_cache_and_the_ledger(
    cache, make_client, fake_provider, ledger
):
    fake_provider.answers = [REJECT, REJECT, ACCEPT]
    run([DAMAGED], cache, make_client())
    entries = [json.loads(line) for line in cache.path.read_text(encoding="utf-8").splitlines()]
    expected = [0.0009, 0.0009, 0.018]  # Sonnet: 4,000 x $2 + 1,000 x $10 per MTok
    assert [entry["cost_usd"] for entry in entries] == pytest.approx(expected)
    assert [line.cost_usd for line in ledger.run_records("run-1")] == pytest.approx(expected)


def test_report_shows_every_attempt_on_a_page_that_climbed(
    cache, make_client, fake_provider, ledger
):
    almost = TextOutput(GOOD.replace("quarter", ""), "end_turn")
    fake_provider.answers = [almost, ACCEPT]
    parsed, _ = make_parsed([DAMAGED])
    result, _ = run([DAMAGED], cache, make_client())
    section = render_repair_section([parsed], result, ledger)
    page = "| rbi-90001 p1 |"
    then = f"{GUARD_VERSION}: word recall 0.929 is below 0.98"
    now = "0.929 | quarter ×1 | no: word recall 0.929 is below 0.98 | no | 0.0009 |"
    assert f"{page} {HAIKU} | {V1} | {then} | {now}" in section
    then = f"{GUARD_VERSION}: accepted"
    assert f"{page} {HAIKU} | {V2} | {then} | 1.000 | none | yes | yes | 0.0009 |" in section
    assert "2 answers to 1 pages. Accepted when answered: 1." in section


def test_old_rejections_are_judged_again_and_the_highest_accepted_answer_wins(
    cache, make_client, fake_provider, ledger
):
    # Three answers that an older guard rejected, as lines written before guard_version existed.
    parsed, _ = make_parsed([DAMAGED])
    bad = "The exposure amount."
    texts = {LADDER[0]: bad, LADDER[1]: GOOD, LADDER[2]: f"{GOOD}\n\nfrom Sonnet"}
    lines = [
        {
            "pdf_sha256": parsed.document.sha256,
            "page": 1,
            "model": model,
            "prompt_version": version,
            "document_id": "rbi-90001",
            "run_id": "old-run",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost_usd": 0.001,
            "stop_reason": "end_turn",
            "accepted": False,
            "reason": "word recall 0.900 is below 0.98",
            "output": text,
        }
        for (model, version), text in texts.items()
    ]
    history = "".join(json.dumps(line) + "\n" for line in lines)
    cache.path.write_text(history, encoding="utf-8")

    result, [record] = run([DAMAGED], VisionCache(cache.path), make_client())
    assert (record.repair, record.text) == ("vision", GOOD)  # Haiku v2, not Sonnet
    assert (result.api_calls, result.cache_hits, fake_provider.calls) == (0, 3, [])
    assert cache.path.read_text(encoding="utf-8") == history
    section = render_repair_section([parsed], result, ledger)
    assert "3 answers to 1 pages. Accepted when answered: 0." in section
    assert f"{GUARD_VERSION}: 2." in section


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
    assert result.flagged == [
        ("rbi-90001", 1, f"{HAIKU} m2-formula-v1: API error: OverloadedError")
    ]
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
    result, _ = run([DAMAGED] * 3, cache, make_client())  # page 3: refused, then v2 is good
    assert result.api_calls == len(fake_provider.calls) == 4
    lines = ledger.run_records("run-1")
    assert [(line.model, line.status) for line in lines] == [
        (HAIKU, "ok"),
        (HAIKU, "error"),
        (HAIKU, "ok"),
        (HAIKU, "ok"),
    ]


# --- estimate and report ---------------------------------------------------------------------


def test_estimate_counts_uncached_pages_only_and_covers_the_real_request(cache, make_client):
    parsed, content = make_parsed([PROSE, DAMAGED, DAMAGED])
    before = estimate([parsed], cache, lambda document: content)
    assert (before.damaged_pages, before.pages_to_send) == (2, 2)
    assert before.input_tokens > 2 * 45 * 63  # the image alone is 45 x 63 patches
    assert 0 < before.expected_usd < before.worst_case_usd

    run([PROSE, DAMAGED, DAMAGED], cache, make_client())
    after = estimate([parsed], cache, lambda document: content)
    assert (after.damaged_pages, after.pages_to_send, after.worst_case_usd) == (2, 0, 0.0)


def test_report_counts_each_stage_and_lists_flagged_pages(cache, ledger):
    parsed, content = make_parsed([PROSE, DAMAGED])
    result = escalate([parsed], cache, lambda document: content, None, "vision is off")
    section = render_repair_section([parsed], result, ledger)
    assert "| after vision | 1 |" in section
    assert "| flagged | 1 |" in section
    assert f"- rbi-90001 p2: {HAIKU} m2-formula-v1: vision is off" in section
    assert "no API cost" in section
    assert "formula-only crops" in section

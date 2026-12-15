"""The Anthropic adapter, run through the real SDK with a fake HTTP transport (no network)."""

import copy
import json
from pathlib import Path

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from rag_eval.llm import BudgetedClient, BudgetGuard, ProviderError, TextOutput, cost_usd
from rag_eval.llm.anthropic_provider import anthropic_provider, check_key, keep_responses
from rag_eval.vision import HAIKU, MAX_OUTPUT_TOKENS, PROVIDER, build_request

# The real SDK runs end to end here, down to its HTTP layer.
pytestmark = pytest.mark.integration

REQUEST = {"max_tokens": 50, "messages": [{"role": "user", "content": "PAGE-TEXT"}]}


def provider_for(handler):
    """A provider whose SDK client sends its HTTP requests to `handler`."""
    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    sdk = anthropic.Anthropic(api_key="test-key", http_client=http_client, max_retries=0)
    return anthropic_provider(SecretStr("test-key"), client=sdk)


def message(stop_reason: str, content: list[dict]) -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


def test_text_after_a_thinking_block_is_returned_with_the_token_counts():
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        thinking = {"type": "thinking", "thinking": "", "signature": "s"}
        text = {"type": "text", "text": "# Page"}
        return httpx2.Response(200, json=message("end_turn", [thinking, text]))

    result = provider_for(handler)("claude-haiku-5-5", REQUEST)
    assert result.output == TextOutput("# Page", "end_turn")
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    assert sent == [{"model": "claude-haiku-5-5", **REQUEST}]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_an_incomplete_answer_is_returned_so_its_tokens_reach_the_ledger(stop_reason):
    provider = provider_for(lambda request: httpx2.Response(200, json=message(stop_reason, [])))
    result = provider("claude-haiku-5-5", REQUEST)
    assert result.output == TextOutput("", stop_reason)
    assert result.output_tokens == 30


def test_http_error_names_the_status_but_not_the_request():
    body = {"type": "error", "error": {"type": "authentication_error", "message": "PAGE-TEXT"}}
    provider = provider_for(lambda request: httpx2.Response(401, json=body))
    with pytest.raises(ProviderError) as caught:
        provider("claude-haiku-5-5", REQUEST)
    assert str(caught.value) == "AuthenticationError (HTTP 401)"


def test_connection_error_becomes_a_provider_error():
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(ProviderError, match="APIConnectionError"):
        provider_for(handler)("claude-haiku-5-5", REQUEST)


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (200, None),
        (401, "does not accept this key"),
        (403, "not allowed"),
        (529, "HTTP 529"),
    ],
)
def test_a_key_is_checked_by_listing_one_model(status, reason):
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        body = {"data": [], "has_more": False, "first_id": None, "last_id": None}
        return httpx2.Response(status, json=body if status == 200 else {"type": "error"})

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    sdk = anthropic.Anthropic(api_key="test-key", http_client=http_client, max_retries=0)
    result = check_key(SecretStr("test-key"), client=sdk)
    assert result is None if reason is None else reason in result
    assert sent[0].method == "GET" and sent[0].url.path == "/v1/models"  # free: no tokens
    assert "test-key" not in (result or "")


def test_no_connection_is_named_as_such():
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route")

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    sdk = anthropic.Anthropic(api_key="test-key", http_client=http_client, max_retries=0)
    assert "Could not reach Anthropic" in check_key(SecretStr("test-key"), client=sdk)


# --- contract: one real answer, recorded once, replayed offline ----------------------------------

# Recorded by scripts/record_contract.py from one paid call on an invented page (no RBI text).
CONTRACT = Path(__file__).parent / "fixtures" / "contract"


def without_image_data(request: dict) -> dict:
    """A request -> a copy without the image data: the recording keeps only its SHA-256."""
    copied = copy.deepcopy(request)
    del copied["messages"][0]["content"][0]["source"]["data"]
    return copied


def test_a_recorded_answer_replays_through_the_sdk_the_adapter_and_the_ledger(ledger):
    recorded = json.loads((CONTRACT / "anthropic_response.json").read_text(encoding="utf-8"))
    sent_then = json.loads((CONTRACT / "anthropic_request.json").read_text(encoding="utf-8"))
    markdown = (CONTRACT / "page.md").read_text(encoding="utf-8").rstrip("\n")
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=recorded)

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    sdk = anthropic.Anthropic(api_key="test-key", http_client=http_client, max_retries=0)
    client = BudgetedClient(
        provider=PROVIDER,
        provider_fn=anthropic_provider(SecretStr("test-key"), client=sdk),
        run_id="contract",
        guard=BudgetGuard(ledger, 1.0, 10.0),
        ledger=ledger,
    )
    request = build_request(b"any image", markdown, "m2-glyph-v1")
    result = client.call(
        HAIKU, request, estimated_input_tokens=4_000, max_output_tokens=MAX_OUTPUT_TOKENS
    )

    # What the vision rung sends today is what the API accepted when the answer was recorded. A
    # changed prompt, model or option fails here: record again with scripts/record_contract.py.
    assert without_image_data(sent[0]) == without_image_data(sent_then)
    # The real answer starts with a thinking block, so the text is picked by type.
    assert [block["type"] for block in recorded["content"]] == ["thinking", "text"]
    assert result.output == TextOutput(recorded["content"][1]["text"], recorded["stop_reason"])
    usage = recorded["usage"]
    assert (result.input_tokens, result.output_tokens) == (
        usage["input_tokens"],
        usage["output_tokens"],
    )
    [line] = ledger.run_records("contract")
    assert line.cost_usd == cost_usd(PROVIDER, HAIKU, usage["input_tokens"], usage["output_tokens"])


def test_the_recording_hook_keeps_each_status_and_body():
    responses: list[tuple[int, bytes]] = []
    body = message("end_turn", [{"type": "text", "text": "# Page"}])
    http_client = httpx2.Client(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(200, json=body)),
        event_hooks={"response": [keep_responses(responses)]},
    )
    sdk = anthropic.Anthropic(api_key="test-key", http_client=http_client, max_retries=0)
    anthropic_provider(SecretStr("test-key"), client=sdk)("claude-haiku-5-5", REQUEST)
    [(status, content)] = responses
    assert status == 200 and json.loads(content) == body

"""The Anthropic adapter, run through the real SDK with a fake HTTP transport (no network)."""

import json

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from rag_eval.llm import ProviderError, TextOutput
from rag_eval.llm.anthropic_provider import anthropic_provider, check_key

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

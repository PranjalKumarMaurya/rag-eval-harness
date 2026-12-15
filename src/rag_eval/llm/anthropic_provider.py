"""The Anthropic adapter for BudgetedClient: one Messages API request -> text and token counts."""

from collections.abc import Callable

import anthropic
import httpx2
from pydantic import SecretStr

from rag_eval.llm.client import ProviderError, ProviderFn, ProviderResult, TextOutput


def anthropic_provider(api_key: SecretStr, client: anthropic.Anthropic | None = None) -> ProviderFn:
    """API key -> a provider function whose request is the keyword arguments of messages.create.

    A refused or cut-off answer is returned with its stop_reason, not raised: its tokens are billed,
    so they must reach the ledger. An SDK error becomes a ProviderError that holds only the error's
    type and HTTP status, never the request. The SDK's own defaults stay: 2 retries, and a 10-minute
    timeout, because giving up sooner could drop an answer that is already billed.
    """
    sdk = client or anthropic.Anthropic(api_key=api_key.get_secret_value())

    def call(model: str, request: object) -> ProviderResult:
        """(model, messages.create arguments) -> the answer's text, stop reason and tokens."""
        if not isinstance(request, dict):
            raise TypeError(f"expected a dict of messages.create arguments, got {type(request)}")
        try:
            message = sdk.messages.create(model=model, **request)
        except anthropic.APIStatusError as error:
            raise ProviderError(f"{type(error).__name__} (HTTP {error.status_code})") from error
        except anthropic.APIError as error:
            raise ProviderError(type(error).__name__) from error
        # Thinking blocks may come first, so pick the text by type, not by position.
        text = "".join(block.text for block in message.content if block.type == "text")
        return ProviderResult(
            output=TextOutput(text, str(message.stop_reason)),
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )

    return call


def check_key(api_key: SecretStr, client: anthropic.Anthropic | None = None) -> str | None:
    """API key -> None if Anthropic accepts it, or why not, in plain words. Costs nothing.

    It lists one model, which needs a valid key but uses no tokens. So a key without credit passes;
    its first paid call fails instead.
    """
    sdk = client or anthropic.Anthropic(
        api_key=api_key.get_secret_value(), max_retries=1, timeout=30.0
    )
    try:
        sdk.models.list(limit=1)
    except anthropic.AuthenticationError:
        return "Anthropic does not accept this key. It may be mistyped, revoked or expired."
    except anthropic.PermissionDeniedError:
        return "This key is not allowed to use the API (permission denied)."
    except anthropic.APIConnectionError:
        return "Could not reach Anthropic. Check the internet connection."
    except anthropic.APIStatusError as error:
        return f"Anthropic answered with an error (HTTP {error.status_code}). Try again later."
    return None


# --- recording one real answer, for the contract test -------------------------------------------

Recorded = list[tuple[int, bytes]]  # (HTTP status, body) of each response, in order


def keep_responses(responses: Recorded) -> Callable[[httpx2.Response], None]:
    """An empty list -> an HTTP event hook that appends each response's status and body to it."""

    def keep(response: httpx2.Response) -> None:
        response.read()  # a response hook runs before the body is read
        responses.append((response.status_code, response.content))

    return keep


def recording_sdk(api_key: SecretStr, responses: Recorded) -> anthropic.Anthropic:
    """API key and an empty list -> an SDK client that records every response into the list.

    Only scripts/record_contract.py uses it. The SDK's own HTTP client is kept, with its timeouts,
    limits and retries; the only change is the hook.
    """
    http_client = anthropic.DefaultHttpxClient(
        event_hooks={"response": [keep_responses(responses)]}
    )
    return anthropic.Anthropic(api_key=api_key.get_secret_value(), http_client=http_client)

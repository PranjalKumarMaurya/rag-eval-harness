"""Settings come from env vars; a missing key gives a clear error that never contains a key."""

import traceback

import pytest

from rag_eval.config import ConfigError, load_settings

# Sentinels look like keys but are fake; the tests assert they never appear in errors or reprs.
ANTHROPIC_SENTINEL = "sk-ant-TEST-SENTINEL-do-not-leak-1111"
VOYAGE_SENTINEL = "pa-TEST-SENTINEL-do-not-leak-2222"

ALL_VARS = ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "BUDGET_TOTAL_USD", "BUDGET_PER_RUN_USD")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Start every test with none of our variables set, whatever the developer's shell has."""
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_loads_all_settings_from_env(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ANTHROPIC_API_KEY", ANTHROPIC_SENTINEL)
    clean_env.setenv("VOYAGE_API_KEY", VOYAGE_SENTINEL)
    clean_env.setenv("BUDGET_TOTAL_USD", "20")
    clean_env.setenv("BUDGET_PER_RUN_USD", "2.5")

    settings = load_settings()

    assert settings.anthropic_api_key.get_secret_value() == ANTHROPIC_SENTINEL
    assert settings.voyage_api_key.get_secret_value() == VOYAGE_SENTINEL
    assert settings.budget_total_usd == 20.0
    assert settings.budget_per_run_usd == 2.5


def test_missing_key_error_names_variable_and_does_not_leak_key(
    clean_env: pytest.MonkeyPatch,
) -> None:
    # Voyage key IS set; Anthropic key is missing. The error must name ANTHROPIC_API_KEY
    # without echoing the Voyage key anywhere, including the full formatted traceback.
    clean_env.setenv("VOYAGE_API_KEY", VOYAGE_SENTINEL)
    clean_env.setenv("BUDGET_TOTAL_USD", "20")
    clean_env.setenv("BUDGET_PER_RUN_USD", "2")

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    message = str(excinfo.value)
    full_traceback = "".join(traceback.format_exception(excinfo.value))
    assert "ANTHROPIC_API_KEY" in message
    assert "Field required" in message
    assert VOYAGE_SENTINEL not in message
    assert VOYAGE_SENTINEL not in full_traceback
    # Pydantic truncates input_value to ~50 bytes, so a leak can show only a key's first
    # characters; checking for the whole sentinel alone would miss that. No input_value at all:
    assert "input_value" not in full_traceback
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


def test_the_voyage_key_may_be_missing_until_a_module_embeds(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ANTHROPIC_API_KEY", ANTHROPIC_SENTINEL)
    clean_env.setenv("BUDGET_TOTAL_USD", "20")
    clean_env.setenv("BUDGET_PER_RUN_USD", "2")
    assert load_settings().voyage_api_key is None


def test_invalid_budget_error_does_not_echo_values(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ANTHROPIC_API_KEY", ANTHROPIC_SENTINEL)
    clean_env.setenv("VOYAGE_API_KEY", VOYAGE_SENTINEL)
    clean_env.setenv("BUDGET_TOTAL_USD", "-5")
    clean_env.setenv("BUDGET_PER_RUN_USD", "not-a-number")

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    full_traceback = "".join(traceback.format_exception(excinfo.value))
    assert "BUDGET_TOTAL_USD" in full_traceback
    assert "BUDGET_PER_RUN_USD" in full_traceback
    assert "input_value" not in full_traceback
    for secret in (ANTHROPIC_SENTINEL, VOYAGE_SENTINEL, "not-a-number"):
        assert secret not in full_traceback


def test_settings_repr_hides_keys(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ANTHROPIC_API_KEY", ANTHROPIC_SENTINEL)
    clean_env.setenv("VOYAGE_API_KEY", VOYAGE_SENTINEL)
    clean_env.setenv("BUDGET_TOTAL_USD", "20")
    clean_env.setenv("BUDGET_PER_RUN_USD", "2")

    shown = repr(load_settings()) + str(load_settings())

    assert ANTHROPIC_SENTINEL not in shown
    assert VOYAGE_SENTINEL not in shown

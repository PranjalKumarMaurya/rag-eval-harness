"""Settings loaded from environment variables only; errors never echo a value."""

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Raised when required settings are missing or invalid. Never contains a setting's value."""


class Settings(BaseSettings):
    """API keys and spend caps, read from environment variables of the same name (upper-case)."""

    # No env_file: values come from the process environment only. To load .env, run
    # `uv run --env-file .env ...` so the code itself never opens the secrets file.
    model_config = SettingsConfigDict(hide_input_in_errors=True, frozen=True)

    anthropic_api_key: SecretStr
    voyage_api_key: SecretStr | None = None  # required from the module that embeds
    budget_total_usd: float = Field(gt=0)
    budget_per_run_usd: float = Field(gt=0)


def load_settings() -> Settings:
    """Read settings from the environment -> Settings, or raise ConfigError naming bad variables."""
    try:
        # pydantic-settings fills the required fields from the environment at run time; pyright
        # sees only the constructor's signature, so it reports them missing.
        return Settings()  # pyright: ignore[reportCallIssue]
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']).upper()} ({err['msg']})"
            for err in exc.errors(include_url=False, include_context=False, include_input=False)
        ]
        # `from None` drops the original ValidationError from the traceback, so nothing from the
        # raw input (which may hold a key that *was* set) can reach a log via exception chaining.
        raise ConfigError(
            "Missing or invalid environment settings: " + "; ".join(problems)
        ) from None

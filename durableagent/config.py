"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for DurableAgent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = (
        "postgresql+psycopg://durableagent:durableagent@localhost:5432/durableagent"
    )
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "replace-with-your-gateway-key"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 60.0
    llm_input_cost_per_1k_usd: float = 0.0
    llm_output_cost_per_1k_usd: float = 0.0
    llm_retry_max_attempts: int = 3
    tool_retry_max_attempts: int = 3
    retry_base_delay_seconds: float = 0.5
    retry_max_delay_seconds: float = 30.0
    retry_jitter_ratio: float = 0.2
    web_fetch_allowlist: str = ""
    worker_id: str = ""
    worker_poll_interval_seconds: float = 0.5
    worker_lease_seconds: float = 30.0
    worker_heartbeat_interval_seconds: float = 5.0
    otel_service_name: str = "durableagent"
    otel_exporter: str = "none"
    app_env: str = "development"
    log_level: str = "INFO"

    def parsed_web_fetch_allowlist(self) -> list[str]:
        """Parse comma-separated hostnames allowed for the web_fetch tool."""
        return [
            entry.strip().lower().rstrip(".")
            for entry in self.web_fetch_allowlist.split(",")
            if entry.strip()
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

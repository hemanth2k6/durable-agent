"""OpenAI-compatible client wrapper for the configured LLM Gateway."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletion

from durableagent.config import Settings, get_settings


class LLMGatewayClient:
    """Thin wrapper around the OpenAI SDK pointed at an LLM Gateway base URL."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        default_model: str,
        timeout_seconds: float = 60.0,
        client: OpenAI | None = None,
    ) -> None:
        normalized_base_url = base_url.strip()
        if not normalized_base_url:
            raise ValueError("LLM_BASE_URL must not be empty")

        self.base_url = normalized_base_url
        self.default_model = default_model
        self._client = client or OpenAI(
            base_url=normalized_base_url,
            api_key=api_key,
            timeout=timeout_seconds,
        )

    @property
    def client(self) -> OpenAI:
        """Expose the underlying OpenAI client instance."""
        return self._client

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        """Send a chat completion request through the LLM Gateway."""
        kwargs: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        return self._client.chat.completions.create(**kwargs)


def build_llm_client(settings: Settings) -> LLMGatewayClient:
    """Construct an LLMGatewayClient from application settings."""
    return LLMGatewayClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        default_model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )


@lru_cache(maxsize=1)
def get_llm_client() -> LLMGatewayClient:
    """Return the cached LLM Gateway client configured from env."""
    return build_llm_client(get_settings())

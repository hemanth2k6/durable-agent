"""Unit tests for the OpenAI-compatible LLM Gateway client."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest
from openai import OpenAI

from durableagent.config import Settings
from durableagent.llm import LLMGatewayClient, build_llm_client


def test_rejects_empty_base_url() -> None:
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        LLMGatewayClient(
            base_url="   ",
            api_key="test-key",
            default_model="gpt-4o-mini",
        )


def test_build_llm_client_uses_settings() -> None:
    settings = Settings(
        llm_base_url="http://gateway.internal:9000/v1",
        llm_api_key="gw-secret",
        llm_model="custom-model",
        llm_timeout_seconds=15.0,
    )
    gw_client = build_llm_client(settings)

    assert gw_client.base_url == "http://gateway.internal:9000/v1"
    assert gw_client.default_model == "custom-model"
    assert str(gw_client.client.base_url).rstrip("/") == "http://gateway.internal:9000/v1"


def test_chat_completion_forwards_arguments() -> None:
    mock_openai = MagicMock(spec=OpenAI)
    mock_openai.chat.completions.create.return_value = MagicMock(id="cmpl_123")

    gw_client = LLMGatewayClient(
        base_url="http://gateway.local/v1",
        api_key="test-key",
        default_model="default-model",
        client=mock_openai,
    )

    messages = [{"role": "user", "content": "Hello"}]
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]

    gw_client.chat_completion(
        messages,
        model="override-model",
        tools=tools,
        temperature=0.2,
        max_tokens=128,
    )

    mock_openai.chat.completions.create.assert_called_once_with(
        model="override-model",
        messages=messages,
        tools=tools,
        temperature=0.2,
        max_tokens=128,
    )


def test_chat_completion_hits_gateway_base_url_and_auth_header() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gw-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    openai_client = OpenAI(
        base_url="http://my-gateway.test:8000/v1",
        api_key="gateway-token",
        http_client=http_client,
    )
    gw_client = LLMGatewayClient(
        base_url="http://my-gateway.test:8000/v1",
        api_key="gateway-token",
        default_model="gw-model",
        client=openai_client,
    )

    response = gw_client.chat_completion(
        [{"role": "user", "content": "ping"}],
    )

    assert response.choices[0].message.content == "ok"
    assert captured["url"] == "http://my-gateway.test:8000/v1/chat/completions"
    assert captured["auth"] == "Bearer gateway-token"
    assert captured["body"] == {
        "model": "gw-model",
        "messages": [{"role": "user", "content": "ping"}],
    }

"""Tests for the tool registry and built-in sample tools."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pytest

from durableagent.tools import (
    ToolExecutionError,
    ToolNotAllowedError,
    ToolNotFoundError,
    ToolRegistry,
    ToolTimeoutError,
    ToolValidationError,
    build_default_registry,
)
from durableagent.tools.builtin import safe_calculate


def test_registry_validation_and_openai_export() -> None:
    registry = ToolRegistry()

    @registry.register(
        "echo",
        description="Echo a message.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        timeout_seconds=2.0,
        side_effecting=False,
    )
    def echo(text: str) -> str:
        return text

    spec = registry.get("echo")
    assert spec.side_effecting is False
    assert spec.timeout_seconds == 2.0

    exported = registry.to_openai_tools(["echo"])
    assert exported[0]["type"] == "function"
    assert exported[0]["function"]["name"] == "echo"

    # Mutating exported schema must not affect the registry.
    exported[0]["function"]["parameters"]["properties"]["extra"] = {"type": "string"}
    assert "extra" not in registry.get("echo").parameters["properties"]

    with pytest.raises(ValueError, match="blank"):
        registry.register("  ", description="bad", parameters={"type": "object"})

    with pytest.raises(ValueError, match="already registered"):
        registry.register("echo", description="dup", parameters={"type": "object"})

    with pytest.raises(ValueError, match="positive"):
        registry.register(
            "bad_timeout",
            description="bad",
            parameters={"type": "object"},
            timeout_seconds=0,
        )

    with pytest.raises(ValueError, match="type='object'"):
        registry.register(
            "non_object",
            description="bad",
            parameters={"type": "string"},
        )

    with pytest.raises(ValueError, match="Invalid JSON schema"):
        registry.register(
            "bad_schema",
            description="bad",
            parameters={"type": "object", "properties": {"x": {"type": 123}}},
        )

    with pytest.raises(ToolNotFoundError):
        registry.get("missing")


def test_registry_argument_validation_timeout_and_runtime_error() -> None:
    registry = ToolRegistry()

    @registry.register(
        "add",
        description="Add two integers.",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        timeout_seconds=1.0,
    )
    def add(a: int, b: int) -> int:
        return a + b

    @registry.register(
        "slow",
        description="Sleeps past its timeout.",
        parameters={"type": "object", "properties": {}},
        timeout_seconds=0.05,
    )
    def slow() -> str:
        time.sleep(0.5)
        return "done"

    @registry.register(
        "boom",
        description="Raises a runtime error.",
        parameters={"type": "object", "properties": {}},
    )
    def boom() -> None:
        raise RuntimeError("kaboom")

    assert registry.execute("add", {"a": 2, "b": 3}) == 5

    with pytest.raises(ToolValidationError, match="JSON object"):
        registry.execute("add", ["not", "a", "dict"])  # type: ignore[arg-type]

    with pytest.raises(ToolValidationError, match="required property"):
        registry.execute("add", {"a": 2})

    with pytest.raises(ToolValidationError, match="is not of type 'integer'"):
        registry.execute("add", {"a": 2, "b": "three"})

    with pytest.raises(ToolValidationError, match="Additional properties"):
        registry.execute("add", {"a": 2, "b": 3, "c": 4})

    start = time.monotonic()
    with pytest.raises(ToolTimeoutError, match="timed out"):
        registry.execute("slow", {})
    elapsed = time.monotonic() - start
    assert elapsed < 0.4

    with pytest.raises(ToolExecutionError, match="kaboom"):
        registry.execute("boom", {})


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(10 - 4) / 2", 3.0),
        ("17 // 5", 3),
        ("17 % 5", 2),
        ("2 ** 8", 256),
        ("-5 + +2", -3),
    ],
)
def test_calculator_valid_expressions(expr: str, expected: int | float) -> None:
    registry = build_default_registry()
    result = registry.execute("calculator", {"expression": expr})
    assert result == {"expression": expr, "value": expected}


@pytest.mark.parametrize(
    "expr",
    [
        "1 / 0",
        "__import__('os').system('echo hi')",
        "abs(-1)",
        "True + 1",
        "2 ** 1000",
        "1 + (2",
        "x + 1",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expr: str) -> None:
    with pytest.raises(ToolValidationError):
        safe_calculate(expr)


def test_web_fetch_allowlist_and_truncation() -> None:
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="0123456789abcdef",
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    registry = build_default_registry(
        web_fetch_allowlist=["example.com", "*.trusted.org"],
        http_client=client,
    )

    assert registry.get("web_fetch").side_effecting is False

    res = registry.execute(
        "web_fetch",
        {"url": "https://example.com/page", "max_chars": 5},
    )
    assert res == {
        "url": "https://example.com/page",
        "status_code": 200,
        "content_type": "text/plain",
        "body": "01234",
        "truncated": True,
    }

    sub_res = registry.execute(
        "web_fetch",
        {"url": "https://api.trusted.org/data"},
    )
    assert sub_res["status_code"] == 200
    assert sub_res["truncated"] is False
    assert len(requests_seen) == 2

    # Blocked hosts, subdomain confusion, non-http schemes, embedded credentials.
    for blocked_url in [
        "https://evil.com/",
        "https://evil-example.com/",
        "https://sub.example.com/",
        "https://trusted.org/",
        "file:///etc/passwd",
        "https://user:pass@example.com/",
    ]:
        with pytest.raises(ToolNotAllowedError):
            registry.execute("web_fetch", {"url": blocked_url})

    # Empty allowlist denies all hosts by default.
    empty_registry = build_default_registry(http_client=client)
    with pytest.raises(ToolNotAllowedError):
        empty_registry.execute("web_fetch", {"url": "https://example.com/"})


def test_send_email_is_side_effecting_and_records_outbox() -> None:
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(email_outbox=outbox)

    spec = registry.get("send_email")
    assert spec.side_effecting is True

    result = registry.execute(
        "send_email",
        {
            "to": "alice@example.com",
            "subject": "Status update",
            "body": "All checks passed.",
        },
    )
    assert result["status"] == "sent"
    assert result["mock"] is True
    assert result["to"] == "alice@example.com"
    assert len(outbox) == 1
    assert outbox[0]["message_id"] == result["message_id"]
    assert outbox[0]["body"] == "All checks passed."

    with pytest.raises(ToolValidationError):
        registry.execute(
            "send_email",
            {"to": "not-an-email", "subject": "Hi", "body": "Body"},
        )

"""Built-in sample tools: web_fetch, calculator, and mock send_email."""

from __future__ import annotations

import ast
import operator
import uuid
from collections.abc import Callable, Collection
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

import httpx

from durableagent.config import get_settings
from durableagent.tools.registry import (
    ToolNotAllowedError,
    ToolRegistry,
    ToolValidationError,
)

_BINARY_OPS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPONENT = 100
_MAX_EXPRESSION_DEPTH = 32


def _normalize_allowlist(allowlist: Collection[str]) -> list[str]:
    normalized: list[str] = []
    for raw in allowlist:
        entry = raw.strip().lower().rstrip(".")
        if entry.startswith("*."):
            entry = entry[1:]
        if entry:
            normalized.append(entry)
    return normalized


def _is_host_allowed(hostname: str, allowlist: list[str]) -> bool:
    host = hostname.lower().rstrip(".")
    for entry in allowlist:
        if entry.startswith("."):
            if host.endswith(entry) and len(host) > len(entry):
                return True
        elif host == entry:
            return True
    return False


def _validate_fetch_url(url: str, allowlist: list[str]) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise ToolNotAllowedError(
            f"URL scheme '{parsed.scheme or ''}' is not allowed; only http and https are permitted"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ToolNotAllowedError("URLs containing embedded credentials are not allowed")
    if not parsed.hostname:
        raise ToolValidationError("URL must include a hostname")
    if not _is_host_allowed(parsed.hostname, allowlist):
        raise ToolNotAllowedError(
            f"Host '{parsed.hostname}' is not in the web_fetch allowlist"
        )
    return url


def _eval_ast_node(node: ast.AST, depth: int = 0) -> int | float:
    if depth > _MAX_EXPRESSION_DEPTH:
        raise ToolValidationError("Expression nesting depth exceeded")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolValidationError("Only numeric literals are allowed in calculator expressions")
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolValidationError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand, depth + 1))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolValidationError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left, depth + 1)
        right = _eval_ast_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ToolValidationError(
                f"Exponent magnitude exceeds maximum allowed ({_MAX_EXPONENT})"
            )
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolValidationError("Division by zero")
        return op_fn(left, right)

    raise ToolValidationError(f"Unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> int | float:
    """Safely evaluate a basic arithmetic expression using Python's AST."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolValidationError(f"Invalid arithmetic expression: {exc.msg}") from exc
    return _eval_ast_node(tree)


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    web_fetch_allowlist: Collection[str] = (),
    http_client: httpx.Client | None = None,
    email_outbox: list[dict[str, Any]] | None = None,
    web_fetch_timeout_seconds: float = 10.0,
    send_email_requires_approval: bool = True,
) -> list[dict[str, Any]]:
    """Register the 3 sample tools on the given registry and return the mock outbox."""
    allowlist = _normalize_allowlist(web_fetch_allowlist)
    outbox = email_outbox if email_outbox is not None else []

    @registry.register(
        "web_fetch",
        description="Fetch text content from an HTTP(S) URL whose hostname is in the allowlist.",
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "minLength": 1,
                    "description": "HTTP or HTTPS URL to fetch.",
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20000,
                    "default": 4000,
                    "description": "Maximum number of response body characters to return.",
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        timeout_seconds=web_fetch_timeout_seconds,
        side_effecting=False,
    )
    def web_fetch(url: str, max_chars: int = 4000) -> dict[str, Any]:
        validated_url = _validate_fetch_url(url, allowlist)
        if http_client is not None:
            response = http_client.get(validated_url, follow_redirects=False)
        else:
            with httpx.Client(
                timeout=web_fetch_timeout_seconds,
                follow_redirects=False,
            ) as client:
                response = client.get(validated_url)

        body = response.text
        return {
            "url": validated_url,
            "status_code": response.status_code,
            "content_type": response.headers.get("content-type", ""),
            "body": body[:max_chars],
            "truncated": len(body) > max_chars,
        }

    @registry.register(
        "calculator",
        description="Safely evaluate a basic arithmetic expression (+, -, *, /, //, %, **).",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 200,
                    "description": "Arithmetic expression to evaluate, e.g. '(12 + 8) * 3'.",
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        timeout_seconds=5.0,
        side_effecting=False,
    )
    def calculator(expression: str) -> dict[str, Any]:
        return {
            "expression": expression,
            "value": safe_calculate(expression),
        }

    @registry.register(
        "send_email",
        description="Mock side-effecting email tool that records messages in an in-memory outbox.",
        parameters={
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "minLength": 3,
                    "pattern": r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
                    "description": "Recipient email address.",
                },
                "subject": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 255,
                    "description": "Email subject line.",
                },
                "body": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Plain-text email body.",
                },
            },
            "required": ["to", "subject", "body"],
            "additionalProperties": False,
        },
        timeout_seconds=5.0,
        side_effecting=True,
        requires_approval=send_email_requires_approval,
    )
    def send_email(to: str, subject: str, body: str) -> dict[str, Any]:
        message_id = f"mock-{uuid.uuid4().hex}"
        outbox.append(
            {
                "message_id": message_id,
                "to": to,
                "subject": subject,
                "body": body,
                "sent_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        return {
            "status": "sent",
            "mock": True,
            "message_id": message_id,
            "to": to,
            "subject": subject,
        }

    return outbox


def build_default_registry(
    *,
    web_fetch_allowlist: Collection[str] = (),
    http_client: httpx.Client | None = None,
    email_outbox: list[dict[str, Any]] | None = None,
    send_email_requires_approval: bool = True,
) -> ToolRegistry:
    """Create a ToolRegistry populated with the 3 sample built-in tools."""
    registry = ToolRegistry()
    register_builtin_tools(
        registry,
        web_fetch_allowlist=web_fetch_allowlist,
        http_client=http_client,
        email_outbox=email_outbox,
        send_email_requires_approval=send_email_requires_approval,
    )
    return registry


@lru_cache(maxsize=1)
def get_tool_registry() -> ToolRegistry:
    """Return the cached application ToolRegistry configured from env."""
    settings = get_settings()
    return build_default_registry(
        web_fetch_allowlist=settings.parsed_web_fetch_allowlist(),
    )

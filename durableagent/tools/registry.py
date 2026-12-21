"""Decorator-based tool registry with JSON Schema validation and timeouts."""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, TypeVar

from jsonschema import Draft202012Validator, SchemaError

F = TypeVar("F", bound=Callable[..., Any])


class ToolError(Exception):
    """Base error for tool registration, validation, and execution failures."""


class ToolNotFoundError(ToolError):
    """Raised when a requested tool is not registered."""


class ToolNotAllowedError(ToolError):
    """Raised when an agent or tool policy forbids an invocation."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail JSON Schema validation."""


class ToolTimeoutError(ToolError):
    """Raised when a tool exceeds its configured timeout."""


class ToolExecutionError(ToolError):
    """Raised when a tool function raises an unexpected runtime error."""


@dataclass(frozen=True)
class ToolSpec:
    """Registered tool metadata and callable."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    timeout_seconds: float = 10.0
    side_effecting: bool = False
    requires_approval: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize this tool into OpenAI function-calling schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }


class ToolRegistry:
    """Stores callable tools with schema validation, timeout, and side-effect flags."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        *,
        description: str,
        parameters: dict[str, Any],
        timeout_seconds: float = 10.0,
        side_effecting: bool = False,
        requires_approval: bool = False,
    ) -> Callable[[F], F]:
        """Decorator registering a callable as a validated tool."""
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Tool name must not be blank")
        if normalized_name in self._tools:
            raise ValueError(f"Tool '{normalized_name}' is already registered")
        if not description.strip():
            raise ValueError("Tool description must not be blank")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if parameters.get("type") != "object":
            raise ValueError("Tool parameters JSON schema must have type='object'")

        try:
            Draft202012Validator.check_schema(parameters)
        except SchemaError as exc:
            raise ValueError(f"Invalid JSON schema for tool '{normalized_name}': {exc.message}") from exc

        schema_copy = copy.deepcopy(parameters)

        def decorator(func: F) -> F:
            self._tools[normalized_name] = ToolSpec(
                name=normalized_name,
                description=description.strip(),
                parameters=schema_copy,
                func=func,
                timeout_seconds=timeout_seconds,
                side_effecting=side_effecting,
                requires_approval=requires_approval,
            )
            return func

        return decorator

    def get(self, name: str) -> ToolSpec:
        """Return the ToolSpec for the given tool name."""
        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFoundError(f"Tool '{name}' is not registered")
        return spec

    def list_tools(self, allowed: Collection[str] | None = None) -> list[ToolSpec]:
        """Return registered tools, optionally restricted to an allowed name list."""
        if allowed is None:
            return list(self._tools.values())
        return [self.get(name) for name in allowed]

    def to_openai_tools(self, allowed: Collection[str] | None = None) -> list[dict[str, Any]]:
        """Export tool definitions in OpenAI chat-completions tool format."""
        return [spec.to_openai_tool() for spec in self.list_tools(allowed)]

    def validate_arguments(self, spec: ToolSpec, arguments: Any) -> dict[str, Any]:
        """Validate tool call arguments against the tool's JSON Schema."""
        if not isinstance(arguments, dict):
            raise ToolValidationError(
                f"Arguments for tool '{spec.name}' must be a JSON object"
            )

        validator = Draft202012Validator(spec.parameters)
        errors = sorted(validator.iter_errors(arguments), key=lambda err: list(err.path))
        if errors:
            messages = []
            for err in errors:
                location = ".".join(str(part) for part in err.path)
                prefix = f"{location}: " if location else ""
                messages.append(f"{prefix}{err.message}")
            raise ToolValidationError(
                f"Invalid arguments for tool '{spec.name}': {'; '.join(messages)}"
            )
        return arguments

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Validate arguments and run a registered tool under its timeout."""
        spec = self.get(name)
        validated_args = self.validate_arguments(spec, arguments)

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(spec.func, **validated_args)
        try:
            result = future.result(timeout=spec.timeout_seconds)
        except FuturesTimeoutError as exc:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise ToolTimeoutError(
                f"Tool '{spec.name}' timed out after {spec.timeout_seconds}s"
            ) from exc
        except ToolError:
            executor.shutdown(wait=False)
            raise
        except Exception as exc:
            executor.shutdown(wait=False)
            raise ToolExecutionError(f"Tool '{spec.name}' failed: {exc}") from exc
        else:
            executor.shutdown(wait=False)
            return result

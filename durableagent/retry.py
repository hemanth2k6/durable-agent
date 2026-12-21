"""Retry policies with exponential backoff, jitter, and transient error detection."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from durableagent.tools.registry import ToolExecutionError, ToolTimeoutError


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff retry policy with symmetric jitter."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 30.0
    jitter_ratio: float = 0.2

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be >= 0")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be >= base_delay_seconds")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be between 0.0 and 1.0")

    def compute_delay(
        self,
        attempt: int,
        *,
        rng: Callable[[], float] = random.random,
    ) -> float:
        """Compute retry delay in seconds after the given 1-indexed attempt."""
        exp_delay = min(
            self.max_delay_seconds,
            self.base_delay_seconds * (2 ** max(0, attempt - 1)),
        )
        if exp_delay == 0.0 or self.jitter_ratio == 0.0:
            return exp_delay
        jitter_factor = 1.0 + (2.0 * rng() - 1.0) * self.jitter_ratio
        return max(0.0, min(self.max_delay_seconds, exp_delay * jitter_factor))


def is_transient_llm_error(exc: Exception) -> bool:
    """Return True if an LLM call failure is likely transient and safe to retry."""
    if isinstance(
        exc,
        (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            InternalServerError,
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500
    return False


def is_transient_tool_error(exc: Exception, *, side_effecting: bool) -> bool:
    """Return True if a tool error is transient and safe to retry automatically.

    Side-effecting tools are never automatically retried after execution starts
    to avoid duplicate side effects.
    """
    if side_effecting:
        return False

    if isinstance(
        exc,
        (
            ToolTimeoutError,
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    if isinstance(exc, ToolExecutionError) and exc.__cause__ is not None:
        return isinstance(
            exc.__cause__,
            (
                httpx.TimeoutException,
                httpx.TransportError,
                TimeoutError,
                ConnectionError,
            ),
        )
    return False

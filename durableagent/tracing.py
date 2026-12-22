"""OpenTelemetry tracing helpers: one trace per run, one span per step."""

from __future__ import annotations

from functools import lru_cache

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import (
    Link,
    NonRecordingSpan,
    SpanContext,
    TraceFlags,
    Tracer,
)

from durableagent.config import get_settings


def build_tracer(
    *,
    service_name: str = "durableagent",
    exporter: str = "none",
) -> Tracer:
    """Create a Tracer backed by an isolated TracerProvider."""
    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name})
    )
    if exporter.strip().lower() == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    return provider.get_tracer(service_name)


@lru_cache(maxsize=1)
def get_tracer() -> Tracer:
    """Return the cached application Tracer configured from env."""
    settings = get_settings()
    return build_tracer(
        service_name=settings.otel_service_name,
        exporter=settings.otel_exporter,
    )


def format_trace_id(trace_id: int) -> str:
    """Format an OpenTelemetry 128-bit trace ID as 32 lowercase hex chars."""
    return f"{trace_id:032x}"


def format_span_id(span_id: int) -> str:
    """Format an OpenTelemetry 64-bit span ID as 16 lowercase hex chars."""
    return f"{span_id:016x}"


def make_parent_context(trace_id_hex: str | None) -> trace.Context | None:
    """Build a remote SpanContext so resumed workers continue the same run trace."""
    if not trace_id_hex:
        return None
    try:
        trace_int = int(trace_id_hex, 16)
    except ValueError:
        return None
    if trace_int == 0:
        return None
    ctx = SpanContext(
        trace_id=trace_int,
        span_id=1,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(NonRecordingSpan(ctx))


def make_trace_link(trace_id_hex: str | None) -> list[Link]:
    """Create an OpenTelemetry Link pointing at a source run's trace ID."""
    if not trace_id_hex:
        return []
    try:
        trace_int = int(trace_id_hex, 16)
    except ValueError:
        return []
    if trace_int == 0:
        return []
    return [
        Link(
            SpanContext(
                trace_id=trace_int,
                span_id=1,
                is_remote=True,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
        )
    ]

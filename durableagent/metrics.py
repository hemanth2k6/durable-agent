"""Prometheus metrics exposition derived authoritatively from the database."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from durableagent.models import Run, RunStatus, Step, StepType

STEP_LATENCY_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class DatabaseMetricsCollector:
    """Custom Prometheus collector reading runs, latencies, retries, and takeovers from DB."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def collect(self):
        # 1. Runs by status
        runs_by_status = GaugeMetricFamily(
            "durableagent_runs_by_status",
            "Current number of runs grouped by status.",
            labels=["status"],
        )
        status_rows = self._db.execute(
            select(Run.status, func.count(Run.id)).group_by(Run.status)
        ).all()
        counts_by_status = {row[0]: int(row[1]) for row in status_rows}
        for run_status in RunStatus:
            runs_by_status.add_metric(
                [run_status.value],
                counts_by_status.get(run_status.value, 0),
            )
        yield runs_by_status

        # 2. Step latency histogram grouped by (type, status)
        step_latency = HistogramMetricFamily(
            "durableagent_step_duration_seconds",
            "Recorded step execution latency in seconds.",
            labels=["type", "status"],
        )
        latency_rows = self._db.execute(
            select(Step.type, Step.status, Step.started_at, Step.finished_at).where(
                Step.started_at.is_not(None),
                Step.finished_at.is_not(None),
            )
        ).all()
        grouped_durations: dict[tuple[str, str], list[float]] = defaultdict(list)
        for step_type, step_status, started_at, finished_at in latency_rows:
            elapsed = max(
                0.0,
                (_as_utc(finished_at) - _as_utc(started_at)).total_seconds(),
            )
            grouped_durations[(step_type, step_status)].append(elapsed)

        for (step_type, step_status), durations in sorted(grouped_durations.items()):
            buckets = []
            for bound in STEP_LATENCY_BUCKETS:
                buckets.append((str(bound), sum(1 for d in durations if d <= bound)))
            buckets.append(("+Inf", len(durations)))
            step_latency.add_metric(
                [step_type, step_status],
                buckets=buckets,
                sum_value=sum(durations),
            )
        yield step_latency

        # 3. Retries by step type (attempt - 1 across all steps)
        retries_total = CounterMetricFamily(
            "durableagent_retries_total",
            "Total number of step retry attempts beyond attempt 1.",
            labels=["type"],
        )
        attempt_rows = self._db.execute(select(Step.type, Step.attempt)).all()
        retries_by_type: dict[str, int] = {t.value: 0 for t in StepType}
        for step_type, attempt in attempt_rows:
            if attempt > 1:
                retries_by_type[step_type] = retries_by_type.get(step_type, 0) + (attempt - 1)
        for step_type, retry_count in sorted(retries_by_type.items()):
            retries_total.add_metric([step_type], retry_count)
        yield retries_total

        # 4. Lease takeovers across all workers
        takeovers_total = CounterMetricFamily(
            "durableagent_lease_takeovers_total",
            "Total number of expired run leases reclaimed by another worker.",
        )
        takeover_sum = self._db.scalar(
            select(func.coalesce(func.sum(Run.lease_takeovers), 0))
        )
        takeovers_total.add_metric([], int(takeover_sum or 0))
        yield takeovers_total


def render_metrics(db: Session) -> tuple[bytes, str]:
    """Render Prometheus exposition bytes and content type for the current DB state."""
    registry = CollectorRegistry(auto_describe=False)
    registry.register(DatabaseMetricsCollector(db))
    return generate_latest(registry), CONTENT_TYPE_LATEST

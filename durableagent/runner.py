"""Durable execution loop with budgets, retries, dead-letter, approvals, and cancellation."""

from __future__ import annotations

import copy
import json
import random
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from opentelemetry.trace import Link, Status, StatusCode, Tracer
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, selectinload

from durableagent.config import get_settings
from durableagent.llm import LLMGatewayClient
from durableagent.models import (
    AgentDefinition,
    ApprovalStatus,
    Run,
    RunStatus,
    Step,
    StepStatus,
    StepType,
    ToolEffect,
    ToolEffectStatus,
)
from durableagent.retry import (
    RetryPolicy,
    is_transient_llm_error,
    is_transient_tool_error,
)
from durableagent.tools.registry import (
    ToolError,
    ToolNotAllowedError,
    ToolNotFoundError,
    ToolRegistry,
    ToolTimeoutError,
    ToolValidationError,
)
from durableagent.tracing import (
    format_span_id,
    format_trace_id,
    get_tracer,
    make_parent_context,
)


class RunNotFoundError(Exception):
    """Raised when a requested Run does not exist."""


class RunStateError(Exception):
    """Raised when a Run cannot be executed or transitioned in its current state."""


class LeaseLostError(Exception):
    """Raised when another worker takes over the run lease mid-execution."""


class AmbiguousSideEffectError(ToolError):
    """Raised when a side-effecting tool may have executed before a crash or timeout."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _budget_used(
    steps: int,
    tokens: int,
    cost_usd: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "steps": steps,
        "tokens": tokens,
        "cost_usd": round(cost_usd, 10),
        "elapsed_seconds": round(max(0.0, elapsed_seconds), 6),
    }


def _format_initial_user_message(run_input: dict[str, Any]) -> str:
    if isinstance(run_input.get("prompt"), str):
        return run_input["prompt"]
    return json.dumps(run_input, default=str)


def _serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls:
        entry: dict[str, Any] = {
            "id": tc.id,
            "type": getattr(tc, "type", "function"),
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        # Preserve vendor extensions (e.g. Gemini extra_content.google.thought_signature)
        extra_content = getattr(tc, "extra_content", None)
        if extra_content is None:
            model_extra = getattr(tc, "model_extra", None)
            if isinstance(model_extra, dict):
                extra_content = model_extra.get("extra_content")
        if extra_content is not None:
            entry["extra_content"] = extra_content
        serialized.append(entry)
    return serialized


def _parse_tool_arguments(raw_arguments: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(raw_arguments)
    except (TypeError, json.JSONDecodeError) as exc:
        return None, f"Tool arguments are not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "Tool arguments must decode to a JSON object"
    return parsed, None


class AgentRunner:
    """Executes or resumes a Run with replay, idempotency, budgets, retries, and approvals."""

    def __init__(
        self,
        db: Session,
        llm_client: LLMGatewayClient,
        registry: ToolRegistry,
        *,
        llm_retry_policy: RetryPolicy | None = None,
        tool_retry_policy: RetryPolicy | None = None,
        input_cost_per_1k_usd: float | None = None,
        output_cost_per_1k_usd: float | None = None,
        clock: Callable[[], datetime] | None = None,
        rng: Callable[[], float] | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        settings = get_settings()
        self.db = db
        self.llm_client = llm_client
        self.registry = registry
        self._tracer = tracer or get_tracer()
        self.llm_retry_policy = llm_retry_policy or RetryPolicy(
            max_attempts=settings.llm_retry_max_attempts,
            base_delay_seconds=settings.retry_base_delay_seconds,
            max_delay_seconds=settings.retry_max_delay_seconds,
            jitter_ratio=settings.retry_jitter_ratio,
        )
        self.tool_retry_policy = tool_retry_policy or RetryPolicy(
            max_attempts=settings.tool_retry_max_attempts,
            base_delay_seconds=settings.retry_base_delay_seconds,
            max_delay_seconds=settings.retry_max_delay_seconds,
            jitter_ratio=settings.retry_jitter_ratio,
        )
        self.input_cost_per_1k_usd = (
            settings.llm_input_cost_per_1k_usd
            if input_cost_per_1k_usd is None
            else input_cost_per_1k_usd
        )
        self.output_cost_per_1k_usd = (
            settings.llm_output_cost_per_1k_usd
            if output_cost_per_1k_usd is None
            else output_cost_per_1k_usd
        )
        self._clock = clock or _utcnow
        self._rng = rng or random.random

    def _elapsed_seconds(self, started_at: datetime) -> float:
        now = _as_utc(self._clock())
        start = _as_utc(started_at)
        assert now is not None and start is not None
        return max(0.0, (now - start).total_seconds())

    def _compute_turn_cost_usd(self, usage: Any, total_tokens: int) -> float:
        if usage is not None:
            for attr in ("cost_usd", "cost"):
                val = getattr(usage, attr, None)
                if val is None and isinstance(getattr(usage, "model_extra", None), dict):
                    val = usage.model_extra.get(attr)
                if isinstance(val, (int, float)) and val >= 0:
                    return float(val)

            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            if prompt_tokens is not None or completion_tokens is not None:
                in_tok = int(prompt_tokens or 0)
                out_tok = int(completion_tokens or 0)
                return (
                    in_tok * self.input_cost_per_1k_usd
                    + out_tok * self.output_cost_per_1k_usd
                ) / 1000.0

        return (total_tokens * self.input_cost_per_1k_usd) / 1000.0

    def _check_budget_exceeded(
        self,
        agent_budget: dict[str, Any],
        *,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
        before_new_step: bool,
    ) -> str | None:
        max_steps = int(agent_budget.get("max_steps", 20))
        max_tokens = int(agent_budget.get("max_tokens", 100000))
        max_cost_usd = float(agent_budget.get("max_cost_usd", 1.0))
        raw_wall_clock = agent_budget.get("max_wall_clock_seconds")
        max_wall_clock = float(raw_wall_clock) if raw_wall_clock is not None else None

        elapsed = self._elapsed_seconds(started_at)
        if max_wall_clock is not None and elapsed >= max_wall_clock:
            return f"Exceeded max_wall_clock_seconds ({max_wall_clock})"
        if before_new_step and steps >= max_steps:
            return f"Exceeded max_steps ({max_steps})"
        if tokens > max_tokens or (before_new_step and max_tokens > 0 and tokens >= max_tokens):
            return f"Exceeded max_tokens ({max_tokens})"
        if cost_usd > max_cost_usd or (
            before_new_step and max_cost_usd > 0 and cost_usd >= max_cost_usd
        ):
            return f"Exceeded max_cost_usd ({max_cost_usd})"
        return None

    def _reload_run(self, run_id: uuid.UUID) -> Run:
        self.db.expire_all()
        stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
        return self.db.scalars(stmt).one()

    def _assert_lease_and_read_cancel(
        self,
        run_id: uuid.UUID,
        lease_owner: str | None,
    ) -> bool:
        stmt = select(Run.status, Run.lease_owner, Run.cancel_requested).where(
            Run.id == run_id
        )
        if lease_owner is not None:
            stmt = stmt.with_for_update()
        row = self.db.execute(stmt).first()
        if row is None or row.status != RunStatus.RUNNING.value:
            self.db.rollback()
            raise LeaseLostError(f"Lease lost for run {run_id}")
        if lease_owner is not None and row.lease_owner != lease_owner:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} (expected owner '{lease_owner}')"
            )
        return bool(row.cancel_requested)

    def _assert_lease_held(self, run_id: uuid.UUID, lease_owner: str | None) -> None:
        if lease_owner is None:
            return
        self._assert_lease_and_read_cancel(run_id, lease_owner)

    def _update_budget_used(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> None:
        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        result = self.db.execute(
            stmt.values(
                budget_used=_budget_used(
                    steps,
                    tokens,
                    cost_usd,
                    self._elapsed_seconds(started_at),
                ),
                updated_at=self._clock(),
            )
        )
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while updating budget_used"
            )

    def _terminate_run(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
        output: dict[str, Any] | None = None,
        error: str | None = None,
        dead_letter_reason: str | None = None,
    ) -> Run:
        now = self._clock()
        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        values: dict[str, Any] = {
            "status": status,
            "budget_used": _budget_used(
                steps,
                tokens,
                cost_usd,
                self._elapsed_seconds(started_at),
            ),
            "finished_at": now,
            "lease_owner": None,
            "lease_expires_at": None,
            "next_attempt_at": None,
            "updated_at": now,
        }
        if output is not None:
            values["output"] = output
        if error is not None:
            values["error"] = error
        if dead_letter_reason is not None:
            values["dead_letter_reason"] = dead_letter_reason

        result = self.db.execute(stmt.values(**values))
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while transitioning to '{status}'"
            )
        self.db.commit()
        return self._reload_run(run_id)

    def _complete_run(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None,
        output: dict[str, Any],
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        return self._terminate_run(
            run_id,
            status=RunStatus.COMPLETED.value,
            lease_owner=lease_owner,
            output=output,
            steps=steps,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

    def _fail_run(
        self,
        run_id: uuid.UUID,
        error: str,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        return self._terminate_run(
            run_id,
            status=RunStatus.FAILED.value,
            lease_owner=lease_owner,
            error=error,
            steps=steps,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

    def _budget_exceeded_run(
        self,
        run_id: uuid.UUID,
        reason: str,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        return self._terminate_run(
            run_id,
            status=RunStatus.BUDGET_EXCEEDED.value,
            lease_owner=lease_owner,
            error=reason,
            steps=steps,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

    def _cancel_run(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        return self._terminate_run(
            run_id,
            status=RunStatus.CANCELLED.value,
            lease_owner=lease_owner,
            error="Run cancelled",
            steps=steps,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

    def _dead_letter_step_and_run(
        self,
        run_id: uuid.UUID,
        step: Step,
        exc: Exception | str,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        error_text = str(exc)
        error_type = type(exc).__name__ if isinstance(exc, Exception) else "RetryExhausted"
        now = self._clock()
        self._assert_lease_held(run_id, lease_owner)
        step.status = StepStatus.DEAD_LETTER.value
        step.last_error = error_text
        step.next_retry_at = None
        step.output = {
            "error": error_text,
            "error_type": error_type,
            "attempts": step.attempt,
        }
        step.finished_at = now
        reason = (
            f"Step {step.seq} ({step.type}) exhausted {step.attempt} attempts: {error_text}"
        )
        return self._terminate_run(
            run_id,
            status=RunStatus.DEAD_LETTER.value,
            lease_owner=lease_owner,
            error=reason,
            dead_letter_reason=reason,
            steps=steps,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

    def _schedule_retry(
        self,
        run_id: uuid.UUID,
        step: Step,
        exc: Exception,
        *,
        policy: RetryPolicy,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        now = self._clock()
        delay = policy.compute_delay(step.attempt, rng=self._rng)
        next_at = now + timedelta(seconds=delay)
        self._assert_lease_held(run_id, lease_owner)
        step.status = StepStatus.PENDING.value
        step.last_error = str(exc)
        step.next_retry_at = next_at
        step.finished_at = None

        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        result = self.db.execute(
            stmt.values(
                status=RunStatus.PENDING.value,
                next_attempt_at=next_at,
                error=str(exc),
                budget_used=_budget_used(
                    steps,
                    tokens,
                    cost_usd,
                    self._elapsed_seconds(started_at),
                ),
                lease_owner=None,
                lease_expires_at=None,
                updated_at=now,
            )
        )
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while scheduling retry"
            )
        self.db.commit()
        return self._reload_run(run_id)

    def _pause_for_approval(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> Run:
        now = self._clock()
        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        result = self.db.execute(
            stmt.values(
                status=RunStatus.WAITING_APPROVAL.value,
                budget_used=_budget_used(
                    steps,
                    tokens,
                    cost_usd,
                    self._elapsed_seconds(started_at),
                ),
                lease_owner=None,
                lease_expires_at=None,
                next_attempt_at=None,
                updated_at=now,
            )
        )
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while pausing for approval"
            )
        self.db.commit()
        return self._reload_run(run_id)

    def _claim_tool_effect(
        self,
        *,
        idempotency_key: str,
        run_id: uuid.UUID,
        step_id: uuid.UUID,
        tool_name: str,
        lease_owner: str | None,
    ) -> tuple[bool, ToolEffect | None]:
        """Atomically claim an idempotency key before running a side-effecting tool."""
        self._assert_lease_held(run_id, lease_owner)
        values = {
            "idempotency_key": idempotency_key,
            "run_id": run_id,
            "step_id": step_id,
            "tool_name": tool_name,
            "status": ToolEffectStatus.CLAIMED.value,
            "result": None,
        }
        dialect_name = self.db.get_bind().dialect.name
        if dialect_name == "postgresql":
            stmt = (
                pg_insert(ToolEffect)
                .values(**values)
                .on_conflict_do_nothing(index_elements=["idempotency_key"])
            )
        elif dialect_name == "sqlite":
            stmt = (
                sqlite_insert(ToolEffect)
                .values(**values)
                .on_conflict_do_nothing(index_elements=["idempotency_key"])
            )
        else:
            raise RuntimeError(
                f"Unsupported database dialect for idempotent tool claims: {dialect_name}"
            )

        stmt = stmt.returning(ToolEffect.idempotency_key)
        inserted_key = self.db.execute(stmt).scalar_one_or_none()
        self.db.commit()
        if inserted_key is not None:
            return True, None
        return False, self.db.get(ToolEffect, idempotency_key)

    def _load_existing_steps(self, run_id: uuid.UUID) -> dict[int, Step]:
        stmt = select(Step).where(Step.run_id == run_id).order_by(Step.seq.asc())
        return {step.seq: step for step in self.db.scalars(stmt).all()}

    def execute_run(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None = None,
        span_links: list[Link] | None = None,
    ) -> Run:
        """Execute a pending run or resume a leased running run from persisted steps."""
        run = self.db.get(Run, run_id)
        if run is None:
            raise RunNotFoundError(f"Run {run_id} not found")

        resumed = run.trace_id is not None
        parent_context = make_parent_context(run.trace_id)
        attributes: dict[str, Any] = {
            "durableagent.run_id": str(run_id),
            "durableagent.agent_definition_id": str(run.agent_definition_id),
            "durableagent.resumed": resumed,
        }
        if lease_owner is not None:
            attributes["durableagent.worker_id"] = lease_owner
        if run.replayed_from_run_id is not None:
            attributes["replay.source_run_id"] = str(run.replayed_from_run_id)

        with self._tracer.start_as_current_span(
            "durableagent.run",
            context=parent_context,
            links=span_links or [],
            attributes=attributes,
        ) as run_span:
            trace_id_hex = run.trace_id or format_trace_id(
                run_span.get_span_context().trace_id
            )
            if run.trace_id is None:
                run.trace_id = trace_id_hex
                self.db.commit()

            try:
                result_run = self._execute_run_loop(
                    run_id,
                    lease_owner=lease_owner,
                )
            except Exception as exc:
                run_span.set_status(Status(StatusCode.ERROR, str(exc)))
                run_span.record_exception(exc)
                raise

            usage = result_run.budget_used or {}
            run_span.set_attribute("durableagent.run.status", result_run.status)
            run_span.set_attribute("durableagent.budget.steps", int(usage.get("steps", 0)))
            run_span.set_attribute("durableagent.budget.tokens", int(usage.get("tokens", 0)))
            run_span.set_attribute("durableagent.budget.cost_usd", float(usage.get("cost_usd", 0.0)))
            run_span.set_attribute(
                "durableagent.budget.elapsed_seconds",
                float(usage.get("elapsed_seconds", 0.0)),
            )
            if result_run.status in {
                RunStatus.FAILED.value,
                RunStatus.DEAD_LETTER.value,
                RunStatus.BUDGET_EXCEEDED.value,
            }:
                run_span.set_status(
                    Status(StatusCode.ERROR, result_run.error or result_run.status)
                )
            return result_run

    def _execute_run_loop(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None = None,
    ) -> Run:
        run = self.db.get(Run, run_id)
        if run is None:
            raise RunNotFoundError(f"Run {run_id} not found")

        if lease_owner is None:
            if run.status != RunStatus.PENDING.value:
                raise RunStateError(
                    f"Run {run_id} is in status '{run.status}' and cannot be executed"
                )
            run.status = RunStatus.RUNNING.value
            if run.started_at is None:
                run.started_at = self._clock()
            run.next_attempt_at = None
            self.db.commit()
        else:
            if run.status != RunStatus.RUNNING.value or run.lease_owner != lease_owner:
                raise LeaseLostError(
                    f"Run {run_id} is not leased by worker '{lease_owner}'"
                )

        started_at = _as_utc(run.started_at) or self._clock()
        agent = self.db.get(AgentDefinition, run.agent_definition_id)
        if agent is None:
            raise RunStateError(
                f"AgentDefinition {run.agent_definition_id} for run {run_id} not found"
            )

        existing_steps = self._load_existing_steps(run_id)
        seq = 0
        total_tokens = 0
        total_cost_usd = 0.0
        agent_budget = dict(agent.budget or {})
        model = agent.model or self.llm_client.default_model
        allowed_tools = list(agent.allowed_tools)
        allowed_tools_set = set(allowed_tools)

        try:
            openai_tools = self.registry.to_openai_tools(allowed_tools)
        except ToolNotFoundError as exc:
            return self._fail_run(
                run_id,
                str(exc),
                lease_owner=lease_owner,
                steps=seq,
                tokens=total_tokens,
                cost_usd=total_cost_usd,
                started_at=started_at,
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": agent.system_prompt},
            {"role": "user", "content": _format_initial_user_message(run.input)},
        ]

        while True:
            existing_llm = existing_steps.get(seq)

            if existing_llm is not None and existing_llm.type == StepType.LLM.value:
                if existing_llm.status == StepStatus.COMPLETED.value:
                    output = existing_llm.output or {}
                    content = output.get("content")
                    serialized_tool_calls = list(output.get("tool_calls") or [])
                    usage = output.get("usage") or {}
                    turn_tokens = int(usage.get("total_tokens", 0))
                    turn_cost = float(usage.get("cost_usd", 0.0))
                    seq += 1
                    total_tokens += turn_tokens
                    total_cost_usd = round(total_cost_usd + turn_cost, 10)

                    if not serialized_tool_calls:
                        if self._assert_lease_and_read_cancel(run_id, lease_owner):
                            return self._cancel_run(
                                run_id,
                                lease_owner=lease_owner,
                                steps=seq,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            )
                        return self._complete_run(
                            run_id,
                            lease_owner=lease_owner,
                            output={"content": content},
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": serialized_tool_calls,
                        }
                    )
                elif existing_llm.status == StepStatus.DEAD_LETTER.value:
                    output = existing_llm.output or {}
                    reason = output.get("error", "LLM step dead-lettered")
                    seq += 1
                    return self._terminate_run(
                        run_id,
                        status=RunStatus.DEAD_LETTER.value,
                        lease_owner=lease_owner,
                        error=reason,
                        dead_letter_reason=reason,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    )
                elif existing_llm.status == StepStatus.FAILED.value:
                    output = existing_llm.output or {}
                    error_msg = output.get("error", "LLM call failed")
                    seq += 1
                    return self._fail_run(
                        run_id,
                        f"LLM call failed: {error_msg}",
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    )
                else:
                    # Either scheduled retry ('pending') or crashed mid-call ('running').
                    if self._assert_lease_and_read_cancel(run_id, lease_owner):
                        return self._cancel_run(
                            run_id,
                            lease_owner=lease_owner,
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )
                    budget_reason = self._check_budget_exceeded(
                        agent_budget,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                        before_new_step=True,
                    )
                    if budget_reason is not None:
                        return self._budget_exceeded_run(
                            run_id,
                            budget_reason,
                            lease_owner=lease_owner,
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )
                    if existing_llm.attempt >= self.llm_retry_policy.max_attempts:
                        return self._dead_letter_step_and_run(
                            run_id,
                            existing_llm,
                            existing_llm.last_error or "Previous LLM attempts crashed",
                            lease_owner=lease_owner,
                            steps=seq + 1,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )

                    existing_llm.attempt += 1
                    existing_llm.status = StepStatus.RUNNING.value
                    existing_llm.next_retry_at = None
                    existing_llm.input = {
                        "model": model,
                        "messages": copy.deepcopy(messages),
                        "tools": openai_tools,
                    }
                    existing_llm.started_at = self._clock()
                    existing_llm.finished_at = None
                    self.db.commit()

                    content, serialized_tool_calls, done = self._execute_llm_step(
                        run_id=run_id,
                        llm_step=existing_llm,
                        agent_budget=agent_budget,
                        messages=messages,
                        model=model,
                        openai_tools=openai_tools,
                        lease_owner=lease_owner,
                        seq=seq,
                        total_tokens=total_tokens,
                        total_cost_usd=total_cost_usd,
                        started_at=started_at,
                    )
                    if isinstance(done, Run):
                        return done
                    seq, total_tokens, total_cost_usd = done
                    if not serialized_tool_calls:
                        return self._complete_run(
                            run_id,
                            lease_owner=lease_owner,
                            output={"content": content},
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": serialized_tool_calls,
                        }
                    )
            else:
                if self._assert_lease_and_read_cancel(run_id, lease_owner):
                    return self._cancel_run(
                        run_id,
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    )
                budget_reason = self._check_budget_exceeded(
                    agent_budget,
                    steps=seq,
                    tokens=total_tokens,
                    cost_usd=total_cost_usd,
                    started_at=started_at,
                    before_new_step=True,
                )
                if budget_reason is not None:
                    return self._budget_exceeded_run(
                        run_id,
                        budget_reason,
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    )

                llm_step = Step(
                    run_id=run_id,
                    seq=seq,
                    type=StepType.LLM.value,
                    input={
                        "model": model,
                        "messages": copy.deepcopy(messages),
                        "tools": openai_tools,
                    },
                    status=StepStatus.RUNNING.value,
                    attempt=1,
                    idempotency_key=f"{run_id}:{seq}:llm",
                    started_at=self._clock(),
                )
                self.db.add(llm_step)
                self.db.commit()
                existing_steps[seq] = llm_step

                content, serialized_tool_calls, done = self._execute_llm_step(
                    run_id=run_id,
                    llm_step=llm_step,
                    agent_budget=agent_budget,
                    messages=messages,
                    model=model,
                    openai_tools=openai_tools,
                    lease_owner=lease_owner,
                    seq=seq,
                    total_tokens=total_tokens,
                    total_cost_usd=total_cost_usd,
                    started_at=started_at,
                )
                if isinstance(done, Run):
                    return done
                seq, total_tokens, total_cost_usd = done
                if not serialized_tool_calls:
                    return self._complete_run(
                        run_id,
                        lease_owner=lease_owner,
                        output={"content": content},
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    )
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": serialized_tool_calls,
                    }
                )

            for tool_call in serialized_tool_calls:
                tool_call_id = tool_call["id"]
                tool_name = tool_call["function"]["name"]
                raw_arguments = tool_call["function"]["arguments"]
                idempotency_key = f"{run_id}:{seq}:tool:{tool_call_id}"
                existing_tool = existing_steps.get(seq)

                if existing_tool is not None and existing_tool.type == StepType.TOOL.value:
                    if existing_tool.status == StepStatus.COMPLETED.value:
                        output = existing_tool.output or {}
                        tool_content = json.dumps(output.get("result"), default=str)
                        seq += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": tool_content,
                            }
                        )
                        continue
                    if existing_tool.status in {
                        StepStatus.FAILED.value,
                        StepStatus.REJECTED.value,
                    }:
                        output = existing_tool.output or {}
                        payload: dict[str, Any] = {
                            "error": output.get("error"),
                            "error_type": output.get("error_type"),
                        }
                        if existing_tool.status == StepStatus.REJECTED.value:
                            payload["rejected"] = True
                        tool_content = json.dumps(payload)
                        seq += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": tool_content,
                            }
                        )
                        continue
                    if existing_tool.status == StepStatus.DEAD_LETTER.value:
                        output = existing_tool.output or {}
                        reason = output.get("error", f"Tool step {seq} dead-lettered")
                        seq += 1
                        return self._terminate_run(
                            run_id,
                            status=RunStatus.DEAD_LETTER.value,
                            lease_owner=lease_owner,
                            error=reason,
                            dead_letter_reason=reason,
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )
                    if existing_tool.status == StepStatus.WAITING_APPROVAL.value:
                        return self._pause_for_approval(
                            run_id,
                            lease_owner=lease_owner,
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )

                if self._assert_lease_and_read_cancel(run_id, lease_owner):
                    return self._cancel_run(
                        run_id,
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    )

                parsed_args, parse_error = _parse_tool_arguments(raw_arguments)
                spec = None
                side_effecting: bool | None = None
                try:
                    spec = self.registry.get(tool_name)
                    side_effecting = spec.side_effecting
                except ToolNotFoundError:
                    side_effecting = None

                if existing_tool is None:
                    budget_reason = self._check_budget_exceeded(
                        agent_budget,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                        before_new_step=True,
                    )
                    if budget_reason is not None:
                        return self._budget_exceeded_run(
                            run_id,
                            budget_reason,
                            lease_owner=lease_owner,
                            steps=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )

                    # Pause before execution if tool requires human approval (after validation).
                    if (
                        spec is not None
                        and spec.requires_approval
                        and tool_name in allowed_tools_set
                        and parse_error is None
                        and parsed_args is not None
                    ):
                        try:
                            self.registry.validate_arguments(spec, parsed_args)
                        except ToolValidationError:
                            pass
                        else:
                            approval_step = Step(
                                run_id=run_id,
                                seq=seq,
                                type=StepType.TOOL.value,
                                input={
                                    "tool_call_id": tool_call_id,
                                    "name": tool_name,
                                    "raw_arguments": raw_arguments,
                                    "arguments": parsed_args,
                                },
                                status=StepStatus.WAITING_APPROVAL.value,
                                approval_status=ApprovalStatus.PENDING.value,
                                attempt=1,
                                idempotency_key=idempotency_key,
                                started_at=self._clock(),
                            )
                            self.db.add(approval_step)
                            self.db.commit()
                            existing_steps[seq] = approval_step
                            return self._pause_for_approval(
                                run_id,
                                lease_owner=lease_owner,
                                steps=seq,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            )

                    tool_step = Step(
                        run_id=run_id,
                        seq=seq,
                        type=StepType.TOOL.value,
                        input={
                            "tool_call_id": tool_call_id,
                            "name": tool_name,
                            "raw_arguments": raw_arguments,
                            "arguments": parsed_args,
                        },
                        status=StepStatus.RUNNING.value,
                        attempt=1,
                        idempotency_key=idempotency_key,
                        started_at=self._clock(),
                    )
                    self.db.add(tool_step)
                    self.db.commit()
                    existing_steps[seq] = tool_step
                    resuming_step = False
                else:
                    tool_step = existing_tool
                    resuming_step = True

                # Check idempotency ledger before touching any side-effecting tool.
                if side_effecting:
                    recorded = self.db.get(ToolEffect, tool_step.idempotency_key)
                    if recorded is not None:
                        outcome = self._handle_existing_effect(
                            recorded=recorded,
                            run_id=run_id,
                            tool_step=tool_step,
                            tool_name=tool_name,
                            lease_owner=lease_owner,
                            seq=seq,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        )
                        if isinstance(outcome, Run):
                            return outcome
                        tool_content, seq = outcome
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": tool_content,
                            }
                        )
                        continue

                if resuming_step:
                    is_fresh_approval = (
                        tool_step.status == StepStatus.PENDING.value
                        and tool_step.approval_status == ApprovalStatus.APPROVED.value
                    )
                    if not is_fresh_approval:
                        if (
                            not side_effecting
                            and tool_step.attempt >= self.tool_retry_policy.max_attempts
                        ):
                            return self._dead_letter_step_and_run(
                                run_id,
                                tool_step,
                                tool_step.last_error or "Previous tool attempts crashed",
                                lease_owner=lease_owner,
                                steps=seq + 1,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            )
                        tool_step.attempt += 1

                    self._assert_lease_held(run_id, lease_owner)
                    tool_step.status = StepStatus.RUNNING.value
                    tool_step.next_retry_at = None
                    tool_step.started_at = self._clock()
                    tool_step.finished_at = None
                    self.db.commit()

                with self._tracer.start_as_current_span(
                    "durableagent.step.tool",
                    attributes={
                        "durableagent.run_id": str(run_id),
                        "durableagent.step_id": str(tool_step.id),
                        "durableagent.step.seq": seq,
                        "durableagent.step.type": StepType.TOOL.value,
                        "durableagent.step.attempt": tool_step.attempt,
                        "durableagent.step.idempotency_key": tool_step.idempotency_key,
                        "durableagent.tool.name": tool_name,
                        "durableagent.tool.side_effecting": bool(side_effecting),
                    },
                ) as step_span:
                    tool_step.span_id = format_span_id(step_span.get_span_context().span_id)
                    tool_effect: ToolEffect | None = None
                    try:
                        if tool_name not in allowed_tools_set:
                            raise ToolNotAllowedError(
                                f"Tool '{tool_name}' is not allowed for this agent"
                            )
                        if parse_error is not None or parsed_args is None:
                            raise ToolValidationError(parse_error or "Invalid tool arguments")
                        active_spec = self.registry.get(tool_name)
                        step_span.set_attribute(
                            "durableagent.tool.requires_approval",
                            bool(active_spec.requires_approval),
                        )
                        self.registry.validate_arguments(active_spec, parsed_args)

                        if active_spec.side_effecting:
                            won, existing_effect = self._claim_tool_effect(
                                idempotency_key=tool_step.idempotency_key,
                                run_id=run_id,
                                step_id=tool_step.id,
                                tool_name=tool_name,
                                lease_owner=lease_owner,
                            )
                            if not won:
                                if existing_effect is None:
                                    raise AmbiguousSideEffectError(
                                        f"Side-effecting tool '{tool_name}' could not claim idempotency key '{tool_step.idempotency_key}'"
                                    )
                                outcome = self._handle_existing_effect(
                                    recorded=existing_effect,
                                    run_id=run_id,
                                    tool_step=tool_step,
                                    tool_name=tool_name,
                                    lease_owner=lease_owner,
                                    seq=seq,
                                    tokens=total_tokens,
                                    cost_usd=total_cost_usd,
                                    started_at=started_at,
                                )
                                if isinstance(outcome, Run):
                                    step_span.set_attribute(
                                        "durableagent.step.status",
                                        tool_step.status,
                                    )
                                    step_span.set_status(
                                        Status(StatusCode.ERROR, outcome.error or "ambiguous")
                                    )
                                    return outcome
                                tool_content, seq = outcome
                                step_span.set_attribute(
                                    "durableagent.step.status",
                                    tool_step.status,
                                )
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_call_id,
                                        "content": tool_content,
                                    }
                                )
                                continue
                            tool_effect = self.db.get(ToolEffect, tool_step.idempotency_key)

                        result = self.registry.execute(tool_name, parsed_args)
                    except ToolTimeoutError as exc:
                        step_span.set_status(Status(StatusCode.ERROR, str(exc)))
                        if side_effecting:
                            self._assert_lease_held(run_id, lease_owner)
                            # Keep tool_effects in 'claimed' state so it is never retried blindly.
                            tool_step.status = StepStatus.FAILED.value
                            tool_step.output = {
                                "error": str(exc),
                                "error_type": AmbiguousSideEffectError.__name__,
                                "side_effecting": True,
                            }
                            tool_step.last_error = str(exc)
                            tool_step.finished_at = self._clock()
                            step_span.set_attribute("durableagent.step.status", tool_step.status)
                            seq += 1
                            return self._fail_run(
                                run_id,
                                f"Ambiguous timeout for side-effecting tool '{tool_name}': {exc}",
                                lease_owner=lease_owner,
                                steps=seq,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            )
                        if is_transient_tool_error(exc, side_effecting=False):
                            if tool_step.attempt < self.tool_retry_policy.max_attempts:
                                step_span.set_attribute("durableagent.step.status", StepStatus.PENDING.value)
                                return self._schedule_retry(
                                    run_id,
                                    tool_step,
                                    exc,
                                    policy=self.tool_retry_policy,
                                    lease_owner=lease_owner,
                                    steps=seq,
                                    tokens=total_tokens,
                                    cost_usd=total_cost_usd,
                                    started_at=started_at,
                                )
                            step_span.set_attribute("durableagent.step.status", StepStatus.DEAD_LETTER.value)
                            return self._dead_letter_step_and_run(
                                run_id,
                                tool_step,
                                exc,
                                lease_owner=lease_owner,
                                steps=seq + 1,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            )
                        self._assert_lease_held(run_id, lease_owner)
                        tool_step.status = StepStatus.FAILED.value
                        tool_step.last_error = str(exc)
                        tool_step.output = {
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "side_effecting": side_effecting,
                        }
                        tool_content = json.dumps(
                            {"error": str(exc), "error_type": type(exc).__name__}
                        )
                    except ToolError as exc:
                        step_span.set_status(Status(StatusCode.ERROR, str(exc)))
                        if is_transient_tool_error(exc, side_effecting=bool(side_effecting)):
                            if tool_step.attempt < self.tool_retry_policy.max_attempts:
                                step_span.set_attribute("durableagent.step.status", StepStatus.PENDING.value)
                                return self._schedule_retry(
                                    run_id,
                                    tool_step,
                                    exc,
                                    policy=self.tool_retry_policy,
                                    lease_owner=lease_owner,
                                    steps=seq,
                                    tokens=total_tokens,
                                    cost_usd=total_cost_usd,
                                    started_at=started_at,
                                )
                            step_span.set_attribute("durableagent.step.status", StepStatus.DEAD_LETTER.value)
                            return self._dead_letter_step_and_run(
                                run_id,
                                tool_step,
                                exc,
                                lease_owner=lease_owner,
                                steps=seq + 1,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            )
                        self._assert_lease_held(run_id, lease_owner)
                        error_payload = {
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        }
                        if tool_effect is not None:
                            tool_effect.status = ToolEffectStatus.FAILED.value
                            tool_effect.result = error_payload
                        tool_step.status = StepStatus.FAILED.value
                        tool_step.last_error = str(exc)
                        tool_step.output = {
                            **error_payload,
                            "side_effecting": side_effecting,
                        }
                        tool_content = json.dumps(error_payload)
                    else:
                        self._assert_lease_held(run_id, lease_owner)
                        if tool_effect is not None:
                            tool_effect.status = ToolEffectStatus.COMPLETED.value
                            tool_effect.result = result
                        tool_step.status = StepStatus.COMPLETED.value
                        tool_step.output = {
                            "result": result,
                            "side_effecting": side_effecting,
                        }
                        tool_content = json.dumps(result, default=str)

                    step_span.set_attribute("durableagent.step.status", tool_step.status)
                    tool_step.finished_at = self._clock()
                seq += 1
                self._update_budget_used(
                    run_id,
                    lease_owner=lease_owner,
                    steps=seq,
                    tokens=total_tokens,
                    cost_usd=total_cost_usd,
                    started_at=started_at,
                )
                self.db.commit()

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": tool_content,
                    }
                )

    def _execute_llm_step(
        self,
        *,
        run_id: uuid.UUID,
        llm_step: Step,
        agent_budget: dict[str, Any],
        messages: list[dict[str, Any]],
        model: str,
        openai_tools: list[dict[str, Any]],
        lease_owner: str | None,
        seq: int,
        total_tokens: int,
        total_cost_usd: float,
        started_at: datetime,
    ) -> tuple[str | None, list[dict[str, Any]], tuple[int, int, float] | Run]:
        with self._tracer.start_as_current_span(
            "durableagent.step.llm",
            attributes={
                "durableagent.run_id": str(run_id),
                "durableagent.step_id": str(llm_step.id),
                "durableagent.step.seq": seq,
                "durableagent.step.type": StepType.LLM.value,
                "durableagent.step.attempt": llm_step.attempt,
                "durableagent.step.idempotency_key": llm_step.idempotency_key,
                "gen_ai.request.model": model,
            },
        ) as step_span:
            llm_step.span_id = format_span_id(step_span.get_span_context().span_id)
            try:
                response = self.llm_client.chat_completion(
                    messages,
                    model=model,
                    tools=openai_tools or None,
                )
            except Exception as exc:
                step_span.set_status(Status(StatusCode.ERROR, str(exc)))
                if is_transient_llm_error(exc):
                    if llm_step.attempt < self.llm_retry_policy.max_attempts:
                        step_span.set_attribute("durableagent.step.status", StepStatus.PENDING.value)
                        return (
                            None,
                            [],
                            self._schedule_retry(
                                run_id,
                                llm_step,
                                exc,
                                policy=self.llm_retry_policy,
                                lease_owner=lease_owner,
                                steps=seq,
                                tokens=total_tokens,
                                cost_usd=total_cost_usd,
                                started_at=started_at,
                            ),
                        )
                    step_span.set_attribute("durableagent.step.status", StepStatus.DEAD_LETTER.value)
                    return (
                        None,
                        [],
                        self._dead_letter_step_and_run(
                            run_id,
                            llm_step,
                            exc,
                            lease_owner=lease_owner,
                            steps=seq + 1,
                            tokens=total_tokens,
                            cost_usd=total_cost_usd,
                            started_at=started_at,
                        ),
                    )

                self._assert_lease_held(run_id, lease_owner)
                llm_step.status = StepStatus.FAILED.value
                llm_step.last_error = str(exc)
                llm_step.output = {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
                llm_step.finished_at = self._clock()
                step_span.set_attribute("durableagent.step.status", llm_step.status)
                seq += 1
                return (
                    None,
                    [],
                    self._fail_run(
                        run_id,
                        f"LLM call failed: {exc}",
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    ),
                )

            if not response.choices:
                self._assert_lease_held(run_id, lease_owner)
                llm_step.status = StepStatus.FAILED.value
                llm_step.last_error = "LLM returned no choices"
                llm_step.output = {"error": "LLM returned no choices"}
                llm_step.finished_at = self._clock()
                step_span.set_status(Status(StatusCode.ERROR, "LLM returned no choices"))
                step_span.set_attribute("durableagent.step.status", llm_step.status)
                seq += 1
                return (
                    None,
                    [],
                    self._fail_run(
                        run_id,
                        "LLM returned no choices",
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                        cost_usd=total_cost_usd,
                        started_at=started_at,
                    ),
                )

            choice = response.choices[0]
            assistant_message = choice.message
            content = assistant_message.content
            serialized_tool_calls = _serialize_tool_calls(
                list(assistant_message.tool_calls or [])
            )
            usage = response.usage
            turn_tokens = (
                int(usage.total_tokens)
                if usage is not None and usage.total_tokens is not None
                else 0
            )
            turn_cost_usd = self._compute_turn_cost_usd(usage, turn_tokens)

            step_span.set_attribute("gen_ai.usage.total_tokens", turn_tokens)
            step_span.set_attribute("durableagent.step.cost_usd", round(turn_cost_usd, 10))
            step_span.set_attribute("durableagent.step.status", StepStatus.COMPLETED.value)

            cancel_requested = self._assert_lease_and_read_cancel(run_id, lease_owner)
            llm_step.status = StepStatus.COMPLETED.value
            llm_step.output = {
                "content": content,
                "tool_calls": serialized_tool_calls,
                "finish_reason": choice.finish_reason,
                "usage": {
                    "total_tokens": turn_tokens,
                    "cost_usd": round(turn_cost_usd, 10),
                },
            }
            llm_step.finished_at = self._clock()
            seq += 1
            total_tokens += turn_tokens
            total_cost_usd = round(total_cost_usd + turn_cost_usd, 10)
            self._update_budget_used(
                run_id,
                lease_owner=lease_owner,
                steps=seq,
                tokens=total_tokens,
                cost_usd=total_cost_usd,
                started_at=started_at,
            )
            self.db.commit()

        if cancel_requested:
            return (
                None,
                [],
                self._cancel_run(
                    run_id,
                    lease_owner=lease_owner,
                    steps=seq,
                    tokens=total_tokens,
                    cost_usd=total_cost_usd,
                    started_at=started_at,
                ),
            )

        budget_reason = self._check_budget_exceeded(
            agent_budget,
            steps=seq,
            tokens=total_tokens,
            cost_usd=total_cost_usd,
            started_at=started_at,
            before_new_step=False,
        )
        if budget_reason is not None:
            return (
                None,
                [],
                self._budget_exceeded_run(
                    run_id,
                    budget_reason,
                    lease_owner=lease_owner,
                    steps=seq,
                    tokens=total_tokens,
                    cost_usd=total_cost_usd,
                    started_at=started_at,
                ),
            )

        return content, serialized_tool_calls, (seq, total_tokens, total_cost_usd)

    def _handle_existing_effect(
        self,
        *,
        recorded: ToolEffect,
        run_id: uuid.UUID,
        tool_step: Step,
        tool_name: str,
        lease_owner: str | None,
        seq: int,
        tokens: int,
        cost_usd: float,
        started_at: datetime,
    ) -> tuple[str, int] | Run:
        self._assert_lease_held(run_id, lease_owner)
        if recorded.status == ToolEffectStatus.COMPLETED.value:
            result = recorded.result
            tool_step.status = StepStatus.COMPLETED.value
            tool_step.output = {
                "result": result,
                "side_effecting": True,
                "replayed_from_effect_log": True,
            }
            tool_step.finished_at = self._clock()
            seq += 1
            self._update_budget_used(
                run_id,
                lease_owner=lease_owner,
                steps=seq,
                tokens=tokens,
                cost_usd=cost_usd,
                started_at=started_at,
            )
            self.db.commit()
            return json.dumps(result, default=str), seq

        if recorded.status == ToolEffectStatus.FAILED.value:
            error_payload = recorded.result or {
                "error": f"Tool '{tool_name}' failed",
                "error_type": "ToolExecutionError",
            }
            tool_step.status = StepStatus.FAILED.value
            tool_step.output = {
                **error_payload,
                "side_effecting": True,
                "replayed_from_effect_log": True,
            }
            tool_step.finished_at = self._clock()
            seq += 1
            self._update_budget_used(
                run_id,
                lease_owner=lease_owner,
                steps=seq,
                tokens=tokens,
                cost_usd=cost_usd,
                started_at=started_at,
            )
            self.db.commit()
            return json.dumps(error_payload), seq

        # status == 'claimed': previous worker may have executed the side effect before crashing.
        msg = (
            f"Side-effecting tool '{tool_name}' has an unresolved idempotency claim "
            f"('{recorded.idempotency_key}'); refusing to re-execute"
        )
        tool_step.status = StepStatus.FAILED.value
        tool_step.last_error = msg
        tool_step.output = {
            "error": msg,
            "error_type": AmbiguousSideEffectError.__name__,
            "side_effecting": True,
        }
        tool_step.finished_at = self._clock()
        seq += 1
        return self._fail_run(
            run_id,
            msg,
            lease_owner=lease_owner,
            steps=seq,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

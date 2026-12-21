"""Durable agent execution loop with write-ahead steps, replay, and idempotency."""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, selectinload

from durableagent.llm import LLMGatewayClient
from durableagent.models import (
    AgentDefinition,
    Run,
    RunStatus,
    Step,
    StepStatus,
    StepType,
    ToolEffect,
    ToolEffectStatus,
)
from durableagent.tools.registry import (
    ToolError,
    ToolNotAllowedError,
    ToolNotFoundError,
    ToolRegistry,
    ToolTimeoutError,
    ToolValidationError,
)


class RunNotFoundError(Exception):
    """Raised when a requested Run does not exist."""


class RunStateError(Exception):
    """Raised when a Run cannot be executed in its current state."""


class LeaseLostError(Exception):
    """Raised when another worker takes over the run lease mid-execution."""


class AmbiguousSideEffectError(ToolError):
    """Raised when a side-effecting tool may have executed before a crash or timeout."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _budget_used(steps: int, tokens: int, cost_usd: float = 0.0) -> dict[str, Any]:
    return {
        "steps": steps,
        "tokens": tokens,
        "cost_usd": cost_usd,
    }


def _format_initial_user_message(run_input: dict[str, Any]) -> str:
    if isinstance(run_input.get("prompt"), str):
        return run_input["prompt"]
    return json.dumps(run_input, default=str)


def _serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls:
        serialized.append(
            {
                "id": tc.id,
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
        )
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
    """Executes or resumes a Run with replayable steps and tool idempotency."""

    def __init__(
        self,
        db: Session,
        llm_client: LLMGatewayClient,
        registry: ToolRegistry,
    ) -> None:
        self.db = db
        self.llm_client = llm_client
        self.registry = registry

    def _reload_run(self, run_id: uuid.UUID) -> Run:
        self.db.expire_all()
        stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
        return self.db.scalars(stmt).one()

    def _assert_lease_held(self, run_id: uuid.UUID, lease_owner: str | None) -> None:
        if lease_owner is None:
            return
        stmt = (
            select(Run.status, Run.lease_owner)
            .where(Run.id == run_id)
            .with_for_update()
        )
        row = self.db.execute(stmt).first()
        if (
            row is None
            or row.status != RunStatus.RUNNING.value
            or row.lease_owner != lease_owner
        ):
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} (expected owner '{lease_owner}')"
            )

    def _update_budget_used(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
    ) -> None:
        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        result = self.db.execute(
            stmt.values(
                budget_used=_budget_used(steps, tokens),
                updated_at=_utcnow(),
            )
        )
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while updating budget_used"
            )

    def _complete_run(
        self,
        run_id: uuid.UUID,
        *,
        lease_owner: str | None,
        output: dict[str, Any],
        steps: int,
        tokens: int,
    ) -> Run:
        now = _utcnow()
        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        result = self.db.execute(
            stmt.values(
                status=RunStatus.COMPLETED.value,
                output=output,
                budget_used=_budget_used(steps, tokens),
                finished_at=now,
                lease_owner=None,
                lease_expires_at=None,
                updated_at=now,
            )
        )
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while completing run"
            )
        self.db.commit()
        return self._reload_run(run_id)

    def _fail_run(
        self,
        run_id: uuid.UUID,
        error: str,
        *,
        lease_owner: str | None,
        steps: int,
        tokens: int,
    ) -> Run:
        now = _utcnow()
        stmt = update(Run).where(Run.id == run_id, Run.status == RunStatus.RUNNING.value)
        if lease_owner is not None:
            stmt = stmt.where(Run.lease_owner == lease_owner)
        result = self.db.execute(
            stmt.values(
                status=RunStatus.FAILED.value,
                error=error,
                budget_used=_budget_used(steps, tokens),
                finished_at=now,
                lease_owner=None,
                lease_expires_at=None,
                updated_at=now,
            )
        )
        if result.rowcount != 1:
            self.db.rollback()
            raise LeaseLostError(
                f"Lease lost for run {run_id} while failing run"
            )
        self.db.commit()
        return self._reload_run(run_id)

    def _commit_with_lease_check(
        self,
        run_id: uuid.UUID,
        lease_owner: str | None,
    ) -> None:
        self._assert_lease_held(run_id, lease_owner)
        self.db.commit()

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
    ) -> Run:
        """Execute a pending run or resume a leased running run from persisted steps."""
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
                run.started_at = _utcnow()
            self.db.commit()
        else:
            if run.status != RunStatus.RUNNING.value or run.lease_owner != lease_owner:
                raise LeaseLostError(
                    f"Run {run_id} is not leased by worker '{lease_owner}'"
                )

        agent = self.db.get(AgentDefinition, run.agent_definition_id)
        if agent is None:
            raise RunStateError(
                f"AgentDefinition {run.agent_definition_id} for run {run_id} not found"
            )

        existing_steps = self._load_existing_steps(run_id)
        seq = 0
        total_tokens = 0
        max_steps = int(agent.budget.get("max_steps", 20))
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
                    seq += 1
                    total_tokens += turn_tokens

                    if not serialized_tool_calls:
                        return self._complete_run(
                            run_id,
                            lease_owner=lease_owner,
                            output={"content": content},
                            steps=seq,
                            tokens=total_tokens,
                        )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": serialized_tool_calls,
                        }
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
                    )
                else:
                    # Previous worker crashed mid-LLM-call; safe to retry.
                    self._assert_lease_held(run_id, lease_owner)
                    existing_llm.attempt += 1
                    existing_llm.status = StepStatus.RUNNING.value
                    existing_llm.input = {
                        "model": model,
                        "messages": copy.deepcopy(messages),
                        "tools": openai_tools,
                    }
                    existing_llm.started_at = _utcnow()
                    existing_llm.finished_at = None
                    self.db.commit()
                    content, serialized_tool_calls, done = self._execute_llm_step(
                        run_id=run_id,
                        llm_step=existing_llm,
                        messages=messages,
                        model=model,
                        openai_tools=openai_tools,
                        lease_owner=lease_owner,
                        seq=seq,
                        total_tokens=total_tokens,
                    )
                    if isinstance(done, Run):
                        return done
                    seq, total_tokens = done
                    if not serialized_tool_calls:
                        return self._complete_run(
                            run_id,
                            lease_owner=lease_owner,
                            output={"content": content},
                            steps=seq,
                            tokens=total_tokens,
                        )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": serialized_tool_calls,
                        }
                    )
            else:
                if seq >= max_steps:
                    return self._fail_run(
                        run_id,
                        f"Exceeded max_steps ({max_steps})",
                        lease_owner=lease_owner,
                        steps=seq,
                        tokens=total_tokens,
                    )

                self._assert_lease_held(run_id, lease_owner)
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
                    started_at=_utcnow(),
                )
                self.db.add(llm_step)
                self.db.commit()
                existing_steps[seq] = llm_step

                content, serialized_tool_calls, done = self._execute_llm_step(
                    run_id=run_id,
                    llm_step=llm_step,
                    messages=messages,
                    model=model,
                    openai_tools=openai_tools,
                    lease_owner=lease_owner,
                    seq=seq,
                    total_tokens=total_tokens,
                )
                if isinstance(done, Run):
                    return done
                seq, total_tokens = done
                if not serialized_tool_calls:
                    return self._complete_run(
                        run_id,
                        lease_owner=lease_owner,
                        output={"content": content},
                        steps=seq,
                        tokens=total_tokens,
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
                    if existing_tool.status == StepStatus.FAILED.value:
                        output = existing_tool.output or {}
                        tool_content = json.dumps(
                            {
                                "error": output.get("error"),
                                "error_type": output.get("error_type"),
                            }
                        )
                        seq += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": tool_content,
                            }
                        )
                        continue

                parsed_args, parse_error = _parse_tool_arguments(raw_arguments)
                side_effecting: bool | None = None
                try:
                    side_effecting = self.registry.get(tool_name).side_effecting
                except ToolNotFoundError:
                    side_effecting = None

                if existing_tool is None:
                    if seq >= max_steps:
                        return self._fail_run(
                            run_id,
                            f"Exceeded max_steps ({max_steps})",
                            lease_owner=lease_owner,
                            steps=seq,
                            tokens=total_tokens,
                        )
                    self._assert_lease_held(run_id, lease_owner)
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
                        started_at=_utcnow(),
                    )
                    self.db.add(tool_step)
                    self.db.commit()
                    existing_steps[seq] = tool_step
                    resuming_in_flight = False
                else:
                    tool_step = existing_tool
                    resuming_in_flight = True

                # First check if a side-effecting tool already recorded an effect ledger entry.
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
                            total_tokens=total_tokens,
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

                if resuming_in_flight:
                    self._assert_lease_held(run_id, lease_owner)
                    tool_step.attempt += 1
                    tool_step.status = StepStatus.RUNNING.value
                    tool_step.started_at = _utcnow()
                    tool_step.finished_at = None
                    self.db.commit()

                tool_effect: ToolEffect | None = None
                try:
                    if tool_name not in allowed_tools_set:
                        raise ToolNotAllowedError(
                            f"Tool '{tool_name}' is not allowed for this agent"
                        )
                    if parse_error is not None or parsed_args is None:
                        raise ToolValidationError(parse_error or "Invalid tool arguments")
                    spec = self.registry.get(tool_name)
                    self.registry.validate_arguments(spec, parsed_args)

                    if spec.side_effecting:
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
                                total_tokens=total_tokens,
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
                        tool_effect = self.db.get(ToolEffect, tool_step.idempotency_key)

                    result = self.registry.execute(tool_name, parsed_args)
                except ToolTimeoutError as exc:
                    self._assert_lease_held(run_id, lease_owner)
                    if side_effecting:
                        # Keep tool_effects in 'claimed' state so it is never retried blindly.
                        tool_step.status = StepStatus.FAILED.value
                        tool_step.output = {
                            "error": str(exc),
                            "error_type": AmbiguousSideEffectError.__name__,
                            "side_effecting": True,
                        }
                        tool_step.finished_at = _utcnow()
                        seq += 1
                        return self._fail_run(
                            run_id,
                            f"Ambiguous timeout for side-effecting tool '{tool_name}': {exc}",
                            lease_owner=lease_owner,
                            steps=seq,
                            tokens=total_tokens,
                        )
                    tool_step.status = StepStatus.FAILED.value
                    tool_step.output = {
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                        "side_effecting": side_effecting,
                    }
                    tool_content = json.dumps(
                        {
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        }
                    )
                except ToolError as exc:
                    self._assert_lease_held(run_id, lease_owner)
                    error_payload = {
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    }
                    if tool_effect is not None:
                        tool_effect.status = ToolEffectStatus.FAILED.value
                        tool_effect.result = error_payload
                    tool_step.status = StepStatus.FAILED.value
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

                tool_step.finished_at = _utcnow()
                seq += 1
                self._update_budget_used(
                    run_id,
                    lease_owner=lease_owner,
                    steps=seq,
                    tokens=total_tokens,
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
        messages: list[dict[str, Any]],
        model: str,
        openai_tools: list[dict[str, Any]],
        lease_owner: str | None,
        seq: int,
        total_tokens: int,
    ) -> tuple[str | None, list[dict[str, Any]], tuple[int, int] | Run]:
        try:
            response = self.llm_client.chat_completion(
                messages,
                model=model,
                tools=openai_tools or None,
            )
        except Exception as exc:
            self._assert_lease_held(run_id, lease_owner)
            llm_step.status = StepStatus.FAILED.value
            llm_step.output = {
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
            llm_step.finished_at = _utcnow()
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
                ),
            )

        if not response.choices:
            self._assert_lease_held(run_id, lease_owner)
            llm_step.status = StepStatus.FAILED.value
            llm_step.output = {"error": "LLM returned no choices"}
            llm_step.finished_at = _utcnow()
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

        self._assert_lease_held(run_id, lease_owner)
        llm_step.status = StepStatus.COMPLETED.value
        llm_step.output = {
            "content": content,
            "tool_calls": serialized_tool_calls,
            "finish_reason": choice.finish_reason,
            "usage": {"total_tokens": turn_tokens},
        }
        llm_step.finished_at = _utcnow()
        seq += 1
        total_tokens += turn_tokens
        self._update_budget_used(
            run_id,
            lease_owner=lease_owner,
            steps=seq,
            tokens=total_tokens,
        )
        self.db.commit()
        return content, serialized_tool_calls, (seq, total_tokens)

    def _handle_existing_effect(
        self,
        *,
        recorded: ToolEffect,
        run_id: uuid.UUID,
        tool_step: Step,
        tool_name: str,
        lease_owner: str | None,
        seq: int,
        total_tokens: int,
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
            tool_step.finished_at = _utcnow()
            seq += 1
            self._update_budget_used(
                run_id,
                lease_owner=lease_owner,
                steps=seq,
                tokens=total_tokens,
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
            tool_step.finished_at = _utcnow()
            seq += 1
            self._update_budget_used(
                run_id,
                lease_owner=lease_owner,
                steps=seq,
                tokens=total_tokens,
            )
            self.db.commit()
            return json.dumps(error_payload), seq

        # status == 'claimed': previous worker may have executed the side effect before crashing.
        msg = (
            f"Side-effecting tool '{tool_name}' has an unresolved idempotency claim "
            f"('{recorded.idempotency_key}'); refusing to re-execute"
        )
        tool_step.status = StepStatus.FAILED.value
        tool_step.output = {
            "error": msg,
            "error_type": AmbiguousSideEffectError.__name__,
            "side_effecting": True,
        }
        tool_step.finished_at = _utcnow()
        seq += 1
        return self._fail_run(
            run_id,
            msg,
            lease_owner=lease_owner,
            steps=seq,
            tokens=total_tokens,
        )

"""Deterministic replay of past runs using recorded LLM outputs."""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass
from typing import Any

from openai.types.chat import ChatCompletion
from opentelemetry.trace import Tracer
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from durableagent.models import (
    TERMINAL_RUN_STATUSES,
    Run,
    RunStatus,
    Step,
    StepStatus,
    StepType,
    default_budget_used,
)
from durableagent.retry import RetryPolicy
from durableagent.runner import AgentRunner, RunNotFoundError, RunStateError
from durableagent.tools.registry import ToolExecutionError, ToolRegistry, ToolSpec
from durableagent.tracing import make_trace_link


@dataclass(frozen=True)
class StepDiff:
    """Difference between a source step and its replayed counterpart."""

    seq: int
    field: str
    source_value: Any
    replay_value: Any


@dataclass(frozen=True)
class ReplayOutcome:
    """Result of deterministically replaying a past run."""

    source_run: Run
    replay_run: Run
    matched_status: bool
    matched_output: bool
    step_diffs: list[StepDiff]


class ReplayLLMClient:
    """Replays recorded LLM step outputs deterministically without calling the gateway."""

    def __init__(self, llm_steps: list[Step], *, default_model: str = "replay") -> None:
        self._steps = list(llm_steps)
        self._index = 0
        self.default_model = default_model

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        if self._index >= len(self._steps):
            raise RuntimeError("Replay ran out of recorded LLM outputs")

        step = self._steps[self._index]
        self._index += 1
        output = step.output or {}

        if step.status in {StepStatus.FAILED.value, StepStatus.DEAD_LETTER.value}:
            raise RuntimeError(output.get("error", "Recorded LLM failure"))

        usage = output.get("usage") or {}
        total_tokens = int(usage.get("total_tokens", 0))
        cost_usd = float(usage.get("cost_usd", 0.0))
        message: dict[str, Any] = {
            "role": "assistant",
            "content": output.get("content"),
        }
        tool_calls = output.get("tool_calls") or []
        if tool_calls:
            message["tool_calls"] = copy.deepcopy(tool_calls)

        return ChatCompletion.model_validate(
            {
                "id": f"replay-{step.id.hex}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": (step.input or {}).get("model") or model or self.default_model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": output.get("finish_reason")
                        or ("tool_calls" if tool_calls else "stop"),
                    }
                ],
                "usage": {
                    "prompt_tokens": total_tokens,
                    "completion_tokens": 0,
                    "total_tokens": total_tokens,
                    "cost_usd": cost_usd,
                },
            }
        )


class ReplayToolRegistry:
    """Replays recorded tool outputs safely without re-triggering side effects."""

    def __init__(
        self,
        base_registry: ToolRegistry,
        source_tool_steps: list[Step],
        *,
        execute_readonly_tools: bool = False,
    ) -> None:
        self._base = base_registry
        self._execute_readonly_tools = execute_readonly_tools
        self._by_call_id: dict[str, Step] = {}
        self._queue: list[Step] = list(source_tool_steps)
        for step in source_tool_steps:
            call_id = (step.input or {}).get("tool_call_id")
            if isinstance(call_id, str):
                self._by_call_id[call_id] = step
        self._current_index = 0

    def _next_recorded_step(self, name: str) -> Step | None:
        if self._current_index < len(self._queue):
            step = self._queue[self._current_index]
            if (step.input or {}).get("name") == name:
                self._current_index += 1
                return step
        for step in self._queue:
            if (step.input or {}).get("name") == name:
                return step
        return None

    def get(self, name: str) -> ToolSpec:
        spec = self._base.get(name)
        # Never pause on human approval or claim production effects during debug replay.
        return ToolSpec(
            name=spec.name,
            description=spec.description,
            parameters=spec.parameters,
            func=spec.func,
            timeout_seconds=spec.timeout_seconds,
            side_effecting=False,
            requires_approval=False,
        )

    def list_tools(self, allowed=None) -> list[ToolSpec]:
        return [self.get(spec.name) for spec in self._base.list_tools(allowed)]

    def to_openai_tools(self, allowed=None) -> list[dict[str, Any]]:
        return self._base.to_openai_tools(allowed)

    def validate_arguments(self, spec: ToolSpec, arguments: Any) -> dict[str, Any]:
        return self._base.validate_arguments(spec, arguments)

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        real_spec = self._base.get(name)
        if self._execute_readonly_tools and not real_spec.side_effecting:
            return self._base.execute(name, arguments)

        recorded = self._next_recorded_step(name)
        if recorded is None:
            raise ToolExecutionError(f"No recorded tool output found for '{name}'")
        output = recorded.output or {}
        if recorded.status in {
            StepStatus.FAILED.value,
            StepStatus.REJECTED.value,
            StepStatus.DEAD_LETTER.value,
        }:
            raise ToolExecutionError(output.get("error", f"Recorded failure for '{name}'"))
        return copy.deepcopy(output.get("result"))


def _compute_step_diffs(source_steps: list[Step], replay_steps: list[Step]) -> list[StepDiff]:
    diffs: list[StepDiff] = []
    source_by_seq = {s.seq: s for s in source_steps}
    replay_by_seq = {s.seq: s for s in replay_steps}
    all_seqs = sorted(set(source_by_seq) | set(replay_by_seq))

    for seq in all_seqs:
        src = source_by_seq.get(seq)
        rep = replay_by_seq.get(seq)
        if src is None or rep is None:
            diffs.append(
                StepDiff(
                    seq=seq,
                    field="presence",
                    source_value=src.status if src else None,
                    replay_value=rep.status if rep else None,
                )
            )
            continue
        if src.type != rep.type:
            diffs.append(StepDiff(seq=seq, field="type", source_value=src.type, replay_value=rep.type))
        if src.status != rep.status:
            diffs.append(
                StepDiff(seq=seq, field="status", source_value=src.status, replay_value=rep.status)
            )
        src_out = _comparable_output(src)
        rep_out = _comparable_output(rep)
        if src_out != rep_out:
            diffs.append(
                StepDiff(seq=seq, field="output", source_value=src_out, replay_value=rep_out)
            )
    return diffs


def _comparable_output(step: Step) -> Any:
    output = copy.deepcopy(step.output)
    if isinstance(output, dict) and step.type == StepType.TOOL.value:
        output.pop("replayed_from_effect_log", None)
        output.pop("side_effecting", None)
    return output


def replay_run(
    db: Session,
    source_run_id: uuid.UUID,
    *,
    registry: ToolRegistry,
    execute_readonly_tools: bool = False,
    tracer: Tracer | None = None,
) -> ReplayOutcome:
    """Create and execute a deterministic debug replay of a terminal past run."""
    stmt = (
        select(Run)
        .options(selectinload(Run.steps))
        .where(Run.id == source_run_id)
    )
    source_run = db.scalars(stmt).first()
    if source_run is None:
        raise RunNotFoundError(f"Run {source_run_id} not found")
    if source_run.status not in TERMINAL_RUN_STATUSES:
        raise RunStateError(
            f"Run {source_run_id} is in status '{source_run.status}'; only terminal runs can be replayed"
        )

    source_steps = list(source_run.steps)
    llm_steps = [s for s in source_steps if s.type == StepType.LLM.value]
    tool_steps = [s for s in source_steps if s.type == StepType.TOOL.value]
    if not llm_steps:
        raise RunStateError(f"Run {source_run_id} has no recorded LLM steps to replay")

    new_run = Run(
        agent_definition_id=source_run.agent_definition_id,
        status=RunStatus.PENDING.value,
        input=copy.deepcopy(source_run.input),
        budget_used=default_budget_used(),
        replayed_from_run_id=source_run.id,
    )
    db.add(new_run)
    db.commit()
    db.refresh(new_run)

    replay_llm = ReplayLLMClient(llm_steps)
    replay_registry = ReplayToolRegistry(
        registry,
        tool_steps,
        execute_readonly_tools=execute_readonly_tools,
    )
    single_attempt = RetryPolicy(max_attempts=1, base_delay_seconds=0.0, max_delay_seconds=0.0)
    runner = AgentRunner(
        db=db,
        llm_client=replay_llm,  # type: ignore[arg-type]
        registry=replay_registry,  # type: ignore[arg-type]
        llm_retry_policy=single_attempt,
        tool_retry_policy=single_attempt,
        tracer=tracer,
    )
    completed = runner.execute_run(
        new_run.id,
        span_links=make_trace_link(source_run.trace_id),
    )

    diffs = _compute_step_diffs(source_steps, list(completed.steps))
    return ReplayOutcome(
        source_run=source_run,
        replay_run=completed,
        matched_status=completed.status == source_run.status,
        matched_output=completed.output == source_run.output,
        step_diffs=diffs,
    )

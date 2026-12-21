"""Durable agent execution loop writing steps before and after each call."""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from durableagent.llm import LLMGatewayClient
from durableagent.models import (
    AgentDefinition,
    Run,
    RunStatus,
    Step,
    StepStatus,
    StepType,
)
from durableagent.tools.registry import (
    ToolError,
    ToolNotAllowedError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
)


class RunNotFoundError(Exception):
    """Raised when a requested Run does not exist."""


class RunStateError(Exception):
    """Raised when a Run cannot be executed in its current state."""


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
    """Executes a Run by alternating LLM calls and validated tool invocations."""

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
        stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
        return self.db.scalars(stmt).one()

    def _fail_run(
        self,
        run: Run,
        error: str,
        *,
        steps: int,
        tokens: int,
    ) -> Run:
        run.status = RunStatus.FAILED.value
        run.error = error
        run.budget_used = _budget_used(steps, tokens)
        run.finished_at = _utcnow()
        self.db.commit()
        return self._reload_run(run.id)

    def execute_run(self, run_id: uuid.UUID) -> Run:
        """Execute a pending run until a final answer is produced or max_steps is reached."""
        run = self.db.get(Run, run_id)
        if run is None:
            raise RunNotFoundError(f"Run {run_id} not found")
        if run.status != RunStatus.PENDING.value:
            raise RunStateError(
                f"Run {run_id} is in status '{run.status}' and cannot be executed"
            )

        agent = self.db.get(AgentDefinition, run.agent_definition_id)
        if agent is None:
            raise RunStateError(
                f"AgentDefinition {run.agent_definition_id} for run {run_id} not found"
            )

        run.status = RunStatus.RUNNING.value
        run.started_at = _utcnow()
        self.db.commit()

        seq = 0
        total_tokens = 0
        max_steps = int(agent.budget.get("max_steps", 20))
        model = agent.model or self.llm_client.default_model
        allowed_tools = list(agent.allowed_tools)
        allowed_tools_set = set(allowed_tools)

        try:
            openai_tools = self.registry.to_openai_tools(allowed_tools)
        except ToolNotFoundError as exc:
            return self._fail_run(run, str(exc), steps=seq, tokens=total_tokens)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": agent.system_prompt},
            {"role": "user", "content": _format_initial_user_message(run.input)},
        ]

        while True:
            if seq >= max_steps:
                return self._fail_run(
                    run,
                    f"Exceeded max_steps ({max_steps})",
                    steps=seq,
                    tokens=total_tokens,
                )

            llm_step = Step(
                run_id=run.id,
                seq=seq,
                type=StepType.LLM.value,
                input={
                    "model": model,
                    "messages": copy.deepcopy(messages),
                    "tools": openai_tools,
                },
                status=StepStatus.RUNNING.value,
                attempt=1,
                idempotency_key=f"{run.id}:{seq}:llm",
                started_at=_utcnow(),
            )
            self.db.add(llm_step)
            self.db.commit()

            try:
                response = self.llm_client.chat_completion(
                    messages,
                    model=model,
                    tools=openai_tools or None,
                )
            except Exception as exc:
                llm_step.status = StepStatus.FAILED.value
                llm_step.output = {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
                llm_step.finished_at = _utcnow()
                seq += 1
                return self._fail_run(
                    run,
                    f"LLM call failed: {exc}",
                    steps=seq,
                    tokens=total_tokens,
                )

            if not response.choices:
                llm_step.status = StepStatus.FAILED.value
                llm_step.output = {"error": "LLM returned no choices"}
                llm_step.finished_at = _utcnow()
                seq += 1
                return self._fail_run(
                    run,
                    "LLM returned no choices",
                    steps=seq,
                    tokens=total_tokens,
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
            run.budget_used = _budget_used(seq, total_tokens)
            self.db.commit()

            if not serialized_tool_calls:
                run.status = RunStatus.COMPLETED.value
                run.output = {"content": content}
                run.budget_used = _budget_used(seq, total_tokens)
                run.finished_at = _utcnow()
                self.db.commit()
                return self._reload_run(run.id)

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": serialized_tool_calls,
                }
            )

            for tool_call in serialized_tool_calls:
                if seq >= max_steps:
                    return self._fail_run(
                        run,
                        f"Exceeded max_steps ({max_steps})",
                        steps=seq,
                        tokens=total_tokens,
                    )

                tool_call_id = tool_call["id"]
                tool_name = tool_call["function"]["name"]
                raw_arguments = tool_call["function"]["arguments"]
                parsed_args, parse_error = _parse_tool_arguments(raw_arguments)

                side_effecting: bool | None = None
                try:
                    side_effecting = self.registry.get(tool_name).side_effecting
                except ToolNotFoundError:
                    side_effecting = None

                tool_step = Step(
                    run_id=run.id,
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
                    idempotency_key=f"{run.id}:{seq}:tool:{tool_call_id}",
                    started_at=_utcnow(),
                )
                self.db.add(tool_step)
                self.db.commit()

                try:
                    if tool_name not in allowed_tools_set:
                        raise ToolNotAllowedError(
                            f"Tool '{tool_name}' is not allowed for this agent"
                        )
                    if parse_error is not None or parsed_args is None:
                        raise ToolValidationError(parse_error or "Invalid tool arguments")
                    result = self.registry.execute(tool_name, parsed_args)
                except ToolError as exc:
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
                else:
                    tool_step.status = StepStatus.COMPLETED.value
                    tool_step.output = {
                        "result": result,
                        "side_effecting": side_effecting,
                    }
                    tool_content = json.dumps(result, default=str)

                tool_step.finished_at = _utcnow()
                seq += 1
                run.budget_used = _budget_used(seq, total_tokens)
                self.db.commit()

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": tool_content,
                    }
                )

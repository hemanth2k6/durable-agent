"""Tests for AgentRunner loop and Phase 2 API endpoints using a scripted fake LLM."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion
from sqlalchemy import select
from sqlalchemy.orm import Session

from durableagent.db import get_db
from durableagent.llm import get_llm_client
from durableagent.main import create_app
from durableagent.models import AgentDefinition, Run, RunStatus, Step, StepStatus
from durableagent.runner import AgentRunner
from durableagent.tools import ToolRegistry, build_default_registry, get_tool_registry


def _make_completion(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    total_tokens: int = 10,
) -> ChatCompletion:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"

    return ChatCompletion.model_validate(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": total_tokens // 2,
                "completion_tokens": total_tokens - (total_tokens // 2),
                "total_tokens": total_tokens,
            },
        }
    )


def _tool_call(call_id: str, name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": raw},
    }


class ScriptedFakeLLM:
    """Fake LLMGatewayClient returning scripted ChatCompletion responses."""

    def __init__(
        self,
        responses: list[ChatCompletion | Exception],
        *,
        on_call: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], None]
        | None = None,
        default_model: str = "fake-model",
    ) -> None:
        self._responses = list(responses)
        self._on_call = on_call
        self.default_model = default_model
        self.calls: list[dict[str, Any]] = []

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        snapshot = json.loads(json.dumps(messages))
        self.calls.append({"messages": snapshot, "model": model, "tools": tools})
        if self._on_call is not None:
            self._on_call(snapshot, tools)
        if not self._responses:
            raise AssertionError("ScriptedFakeLLM ran out of responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _create_agent_and_run(
    db_session: Session,
    *,
    allowed_tools: list[str],
    max_steps: int = 10,
    prompt: str = "Help me",
) -> Run:
    agent = AgentDefinition(
        name="loop-agent",
        system_prompt="Use tools carefully.",
        allowed_tools=allowed_tools,
        budget={"max_steps": max_steps, "max_tokens": 50000, "max_cost_usd": 1.0},
    )
    db_session.add(agent)
    db_session.commit()

    run = Run(agent_definition_id=agent.id, input={"prompt": prompt})
    db_session.add(run)
    db_session.commit()
    db_session.refresh(run)
    return run


def test_direct_final_answer_completes_in_one_step(db_session: Session) -> None:
    run = _create_agent_and_run(db_session, allowed_tools=[])
    fake_llm = ScriptedFakeLLM([_make_completion(content="Done!", total_tokens=12)])
    registry = build_default_registry()

    completed = AgentRunner(db_session, fake_llm, registry).execute_run(run.id)  # type: ignore[arg-type]

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.output == {"content": "Done!"}
    assert completed.budget_used["steps"] == 1
    assert completed.budget_used["tokens"] == 12
    assert completed.budget_used["cost_usd"] == 0.0
    assert completed.budget_used["elapsed_seconds"] >= 0.0
    assert completed.started_at is not None
    assert completed.finished_at is not None
    assert len(completed.steps) == 1
    assert completed.steps[0].type == "llm"
    assert completed.steps[0].status == StepStatus.COMPLETED.value
    assert fake_llm.calls[0]["tools"] is None


def test_multi_turn_tool_loop_and_write_ahead_step_persistence(
    db_session: Session,
) -> None:
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )
    run = _create_agent_and_run(
        db_session,
        allowed_tools=["calculator", "send_email"],
        prompt="Compute (10 + 5) * 4 and email the result to bob@example.com.",
    )

    observed_in_flight_llm: list[tuple[int, str, bool]] = []
    observed_in_flight_tool: list[tuple[int, str, bool]] = []

    original_execute = registry.execute

    def spy_execute(name: str, arguments: dict[str, Any]) -> Any:
        step = db_session.scalars(
            select(Step).where(Step.run_id == run.id).order_by(Step.seq.desc())
        ).first()
        assert step is not None
        observed_in_flight_tool.append(
            (step.seq, step.status, step.finished_at is None and step.output is None)
        )
        return original_execute(name, arguments)

    registry.execute = spy_execute  # type: ignore[method-assign]

    def on_llm_call(_messages: list[dict[str, Any]], _tools: list[dict[str, Any]] | None) -> None:
        step = db_session.scalars(
            select(Step).where(Step.run_id == run.id).order_by(Step.seq.desc())
        ).first()
        assert step is not None
        observed_in_flight_llm.append(
            (step.seq, step.status, step.finished_at is None and step.output is None)
        )

    fake_llm = ScriptedFakeLLM(
        [
            _make_completion(
                tool_calls=[
                    _tool_call("call_1", "calculator", {"expression": "(10 + 5) * 4"}),
                    _tool_call(
                        "call_2",
                        "send_email",
                        {
                            "to": "bob@example.com",
                            "subject": "Calculation",
                            "body": "Result is 60",
                        },
                    ),
                ],
                total_tokens=20,
            ),
            _make_completion(content="Computed 60 and emailed Bob.", total_tokens=15),
        ],
        on_call=on_llm_call,
    )

    completed = AgentRunner(db_session, fake_llm, registry).execute_run(run.id)  # type: ignore[arg-type]

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.output == {"content": "Computed 60 and emailed Bob."}
    assert completed.budget_used["steps"] == 4
    assert completed.budget_used["tokens"] == 35
    assert completed.budget_used["cost_usd"] == 0.0
    assert completed.budget_used["elapsed_seconds"] >= 0.0
    assert [(s.seq, s.type, s.status) for s in completed.steps] == [
        (0, "llm", "completed"),
        (1, "tool", "completed"),
        (2, "tool", "completed"),
        (3, "llm", "completed"),
    ]
    assert completed.steps[1].output["result"] == {"expression": "(10 + 5) * 4", "value": 60}
    assert completed.steps[1].output["side_effecting"] is False
    assert completed.steps[2].output["side_effecting"] is True
    assert len(outbox) == 1
    assert outbox[0]["to"] == "bob@example.com"

    # Confirm steps were persisted as 'running' BEFORE execution started.
    assert observed_in_flight_llm == [
        (0, "running", True),
        (3, "running", True),
    ]
    assert observed_in_flight_tool == [
        (1, "running", True),
        (2, "running", True),
    ]

    # Confirm tool results were appended to subsequent LLM calls.
    turn_two_messages = fake_llm.calls[1]["messages"]
    tool_msgs = [msg for msg in turn_two_messages if msg["role"] == "tool"]
    assert [msg["tool_call_id"] for msg in tool_msgs] == ["call_1", "call_2"]
    assert json.loads(tool_msgs[0]["content"]) == {"expression": "(10 + 5) * 4", "value": 60}


def test_max_steps_stops_run_and_records_failure(db_session: Session) -> None:
    run = _create_agent_and_run(db_session, allowed_tools=["calculator"], max_steps=3)
    registry = build_default_registry()
    fake_llm = ScriptedFakeLLM(
        [
            _make_completion(
                tool_calls=[_tool_call("c1", "calculator", {"expression": "1 + 1"})]
            ),
            _make_completion(
                tool_calls=[_tool_call("c2", "calculator", {"expression": "2 + 2"})]
            ),
        ]
    )

    failed = AgentRunner(db_session, fake_llm, registry).execute_run(run.id)  # type: ignore[arg-type]

    assert failed.status == RunStatus.BUDGET_EXCEEDED.value
    assert failed.error == "Exceeded max_steps (3)"
    assert failed.budget_used["steps"] == 3
    assert len(failed.steps) == 3
    assert [(s.seq, s.type, s.status) for s in failed.steps] == [
        (0, "llm", "completed"),
        (1, "tool", "completed"),
        (2, "llm", "completed"),
    ]


def test_disallowed_tool_invalid_args_and_timeout_recover_via_llm(
    db_session: Session,
) -> None:
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )

    @registry.register(
        "failing_tool",
        description="Raises a non-transient error.",
        parameters={"type": "object", "properties": {}},
        timeout_seconds=1.0,
    )
    def failing_tool() -> str:
        raise RuntimeError("bad query")

    run = _create_agent_and_run(
        db_session,
        allowed_tools=["calculator", "failing_tool"],
        max_steps=10,
    )

    fake_llm = ScriptedFakeLLM(
        [
            _make_completion(
                tool_calls=[
                    _tool_call(
                        "disallowed",
                        "send_email",
                        {"to": "a@example.com", "subject": "hi", "body": "no"},
                    ),
                    _tool_call("bad_json", "calculator", "{not valid json"),
                    _tool_call("bad_schema", "calculator", {"wrong": 1}),
                    _tool_call("perm_fail", "failing_tool", {}),
                ]
            ),
            _make_completion(content="Recovered after tool errors."),
        ]
    )

    completed = AgentRunner(db_session, fake_llm, registry).execute_run(run.id)  # type: ignore[arg-type]

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.output == {"content": "Recovered after tool errors."}
    assert outbox == []

    tool_steps = [s for s in completed.steps if s.type == "tool"]
    assert [(s.status, s.output["error_type"]) for s in tool_steps] == [
        ("failed", "ToolNotAllowedError"),
        ("failed", "ToolValidationError"),
        ("failed", "ToolValidationError"),
        ("failed", "ToolExecutionError"),
    ]
    assert tool_steps[0].output["side_effecting"] is True


def test_llm_error_and_unknown_allowed_tool_fail_run(db_session: Session) -> None:
    registry = build_default_registry()

    run_llm_err = _create_agent_and_run(db_session, allowed_tools=[])
    failing_llm = ScriptedFakeLLM([RuntimeError("gateway 502")])
    failed_llm = AgentRunner(db_session, failing_llm, registry).execute_run(run_llm_err.id)  # type: ignore[arg-type]

    assert failed_llm.status == RunStatus.FAILED.value
    assert "gateway 502" in (failed_llm.error or "")
    assert len(failed_llm.steps) == 1
    assert failed_llm.steps[0].status == StepStatus.FAILED.value

    run_bad_tool = _create_agent_and_run(db_session, allowed_tools=["nonexistent_tool"])
    unused_llm = ScriptedFakeLLM([])
    failed_tool = AgentRunner(db_session, unused_llm, registry).execute_run(run_bad_tool.id)  # type: ignore[arg-type]

    assert failed_tool.status == RunStatus.FAILED.value
    assert "nonexistent_tool" in (failed_tool.error or "")
    assert failed_tool.steps == []
    assert unused_llm.calls == []


def test_tools_and_execute_api_endpoints(db_session: Session) -> None:
    outbox: list[dict[str, Any]] = []
    registry: ToolRegistry = build_default_registry(
        web_fetch_allowlist=["example.com"],
        email_outbox=outbox,
    )
    fake_llm = ScriptedFakeLLM(
        [
            _make_completion(
                tool_calls=[_tool_call("c1", "calculator", {"expression": "6 * 7"})]
            ),
            _make_completion(content="The answer is 42."),
        ]
    )

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_tool_registry] = lambda: registry
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    with TestClient(app) as client:
        tools_resp = client.get("/tools")
        assert tools_resp.status_code == 200
        tools = {item["name"]: item for item in tools_resp.json()}
        assert set(tools) == {"web_fetch", "calculator", "send_email"}
        assert tools["web_fetch"]["side_effecting"] is False
        assert tools["calculator"]["side_effecting"] is False
        assert tools["send_email"]["side_effecting"] is True

        agent = client.post(
            "/agents",
            json={
                "name": "math-agent",
                "system_prompt": "Solve math.",
                "allowed_tools": ["calculator"],
            },
        ).json()
        run = client.post(
            "/runs",
            json={
                "agent_definition_id": agent["id"],
                "input": {"prompt": "What is 6 * 7?"},
            },
        ).json()

        exec_resp = client.post(f"/runs/{run['id']}/execute")
        assert exec_resp.status_code == 200
        body = exec_resp.json()
        assert body["status"] == "completed"
        assert body["output"] == {"content": "The answer is 42."}
        assert [(s["seq"], s["type"], s["status"]) for s in body["steps"]] == [
            (0, "llm", "completed"),
            (1, "tool", "completed"),
            (2, "llm", "completed"),
        ]

        # Executing an already-completed run returns 409 Conflict.
        conflict_resp = client.post(f"/runs/{run['id']}/execute")
        assert conflict_resp.status_code == 409

        # Unknown run returns 404.
        missing_resp = client.post(f"/runs/{uuid.uuid4()}/execute")
        assert missing_resp.status_code == 404

    app.dependency_overrides.clear()


def test_preserves_vendor_extra_content_on_tool_calls(db_session: Session) -> None:
    """Ensure provider fields like Gemini thought_signature survive serialization and next turn."""
    tool_call_with_sig = {
        **_tool_call("c_sig", "calculator", {"expression": "17 * 29"}),
        "extra_content": {"google": {"thought_signature": "sig-abc123"}},
    }
    fake_llm = ScriptedFakeLLM(
        [
            _make_completion(tool_calls=[tool_call_with_sig]),
            _make_completion(content="17 * 29 = 493."),
        ]
    )
    run = _create_agent_and_run(
        db_session,
        allowed_tools=["calculator"],
        prompt="What is 17 * 29?",
    )
    completed = AgentRunner(db_session, fake_llm, build_default_registry()).execute_run(run.id)

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.output == {"content": "17 * 29 = 493."}
    assert completed.steps[0].output["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-abc123"}
    }
    second_turn_messages = fake_llm.calls[1]["messages"]
    assistant_msg = next(m for m in second_turn_messages if m["role"] == "assistant")
    assert assistant_msg["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-abc123"}
    }

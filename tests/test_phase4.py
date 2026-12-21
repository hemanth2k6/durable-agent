"""Tests for Phase 4: budgets, retries/dead-letter, approvals, and cancellation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APITimeoutError, BadRequestError, RateLimitError
from openai.types.chat import ChatCompletion
from sqlalchemy.orm import Session

from durableagent.db import get_db
from durableagent.llm import get_llm_client
from durableagent.main import create_app
from durableagent.models import (
    AgentDefinition,
    ApprovalStatus,
    Run,
    RunStatus,
    StepStatus,
)
from durableagent.retry import RetryPolicy
from durableagent.runner import AgentRunner
from durableagent.tools import ToolRegistry, build_default_registry, get_tool_registry
from durableagent.worker import claim_next_run


def _make_completion(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 5,
    completion_tokens: int = 5,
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
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class ScriptedLLM:
    def __init__(self, responses: list[ChatCompletion | Exception]) -> None:
        self._responses = list(responses)
        self.default_model = "fake-model"
        self.calls: list[list[dict[str, Any]]] = []

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        self.calls.append(json.loads(json.dumps(messages)))
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _seed_run(
    session: Session,
    *,
    allowed_tools: list[str],
    budget: dict[str, Any] | None = None,
    status: str = RunStatus.PENDING.value,
) -> Run:
    agent = AgentDefinition(
        name="phase4-agent",
        system_prompt="Follow instructions carefully.",
        allowed_tools=allowed_tools,
        budget=budget
        or {
            "max_steps": 10,
            "max_tokens": 10000,
            "max_cost_usd": 1.0,
            "max_wall_clock_seconds": 300.0,
        },
    )
    session.add(agent)
    session.commit()

    run = Run(
        agent_definition_id=agent.id,
        status=status,
        input={"prompt": "Run phase 4 test"},
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def test_retry_policy_exponential_backoff_and_jitter() -> None:
    policy = RetryPolicy(
        max_attempts=4,
        base_delay_seconds=1.0,
        max_delay_seconds=5.0,
        jitter_ratio=0.2,
    )
    assert policy.compute_delay(1, rng=lambda: 0.5) == 1.0
    assert policy.compute_delay(2, rng=lambda: 0.5) == 2.0
    assert policy.compute_delay(3, rng=lambda: 0.5) == 4.0
    assert policy.compute_delay(4, rng=lambda: 0.5) == 5.0

    assert policy.compute_delay(2, rng=lambda: 0.0) == pytest.approx(1.6)
    assert policy.compute_delay(2, rng=lambda: 1.0) == pytest.approx(2.4)
    assert policy.compute_delay(4, rng=lambda: 1.0) == 5.0

    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(jitter_ratio=1.5)


def test_token_cost_and_wall_clock_budget_exceeded(db_session: Session) -> None:
    registry = build_default_registry()

    # 1. Token budget exceeded
    run_tokens = _seed_run(
        db_session,
        allowed_tools=[],
        budget={
            "max_steps": 10,
            "max_tokens": 50,
            "max_cost_usd": 10.0,
            "max_wall_clock_seconds": 300.0,
        },
    )
    llm_tokens = ScriptedLLM([_make_completion(content="too big", prompt_tokens=30, completion_tokens=30)])
    res_tokens = AgentRunner(db_session, llm_tokens, registry).execute_run(run_tokens.id)  # type: ignore[arg-type]
    assert res_tokens.status == RunStatus.BUDGET_EXCEEDED.value
    assert "max_tokens" in (res_tokens.error or "")
    assert res_tokens.budget_used["tokens"] == 60
    assert res_tokens.lease_owner is None

    # 2. Cost budget exceeded (input $1/1k, output $2/1k -> 100 in + 50 out = $0.20)
    run_cost = _seed_run(
        db_session,
        allowed_tools=[],
        budget={
            "max_steps": 10,
            "max_tokens": 10000,
            "max_cost_usd": 0.15,
            "max_wall_clock_seconds": 300.0,
        },
    )
    llm_cost = ScriptedLLM([_make_completion(content="expensive", prompt_tokens=100, completion_tokens=50)])
    res_cost = AgentRunner(
        db_session,
        llm_cost,
        registry,
        input_cost_per_1k_usd=1.0,
        output_cost_per_1k_usd=2.0,
    ).execute_run(run_cost.id)  # type: ignore[arg-type]
    assert res_cost.status == RunStatus.BUDGET_EXCEEDED.value
    assert "max_cost_usd" in (res_cost.error or "")
    assert res_cost.budget_used["cost_usd"] == pytest.approx(0.20)

    # 3. Wall-clock limit exceeded before starting step 0
    base = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    ticks = iter([base, base + timedelta(seconds=11), base + timedelta(seconds=11)])

    def fake_clock() -> datetime:
        return next(ticks, base + timedelta(seconds=11))

    run_clock = _seed_run(
        db_session,
        allowed_tools=[],
        budget={
            "max_steps": 10,
            "max_tokens": 10000,
            "max_cost_usd": 10.0,
            "max_wall_clock_seconds": 10.0,
        },
    )
    unused_llm = ScriptedLLM([])
    res_clock = AgentRunner(
        db_session,
        unused_llm,
        registry,
        clock=fake_clock,
    ).execute_run(run_clock.id)  # type: ignore[arg-type]
    assert res_clock.status == RunStatus.BUDGET_EXCEEDED.value
    assert "max_wall_clock_seconds" in (res_clock.error or "")
    assert res_clock.budget_used["elapsed_seconds"] >= 10.0
    assert unused_llm.calls == []


def test_transient_llm_retry_backoff_and_eventual_success(db_session: Session) -> None:
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    run = _seed_run(db_session, allowed_tools=[])
    policy = RetryPolicy(
        max_attempts=3,
        base_delay_seconds=2.0,
        max_delay_seconds=10.0,
        jitter_ratio=0.0,
    )
    req = httpx.Request("POST", "http://gateway.test/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req)
    fake_llm = ScriptedLLM(
        [
            RateLimitError("rate limited", response=resp_429, body=None),
            _make_completion(content="Recovered after 429!"),
        ]
    )

    runner = AgentRunner(
        db_session,
        fake_llm,  # type: ignore[arg-type]
        build_default_registry(),
        llm_retry_policy=policy,
        clock=lambda: now,
        rng=lambda: 0.5,
    )
    first = runner.execute_run(run.id)
    assert first.status == RunStatus.PENDING.value
    assert first.next_attempt_at is not None
    assert first.steps[0].status == StepStatus.PENDING.value
    assert first.steps[0].attempt == 1
    assert "rate limited" in (first.steps[0].last_error or "")

    # Worker must not claim before next_attempt_at.
    assert claim_next_run(db_session, "w1", lease_seconds=30.0, now=now + timedelta(seconds=1)) is None

    # After backoff expires, worker claims and succeeds on attempt 2.
    claimed = claim_next_run(db_session, "w1", lease_seconds=30.0, now=now + timedelta(seconds=3))
    assert claimed is not None
    assert claimed.id == run.id

    second = runner.execute_run(run.id, lease_owner="w1")
    assert second.status == RunStatus.COMPLETED.value
    assert second.output == {"content": "Recovered after 429!"}
    assert second.steps[0].attempt == 2


def test_transient_llm_and_tool_retries_exhaust_to_dead_letter(db_session: Session) -> None:
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    policy = RetryPolicy(
        max_attempts=2,
        base_delay_seconds=1.0,
        max_delay_seconds=5.0,
        jitter_ratio=0.0,
    )

    # 1. Transient LLM failures -> dead_letter
    run_llm = _seed_run(db_session, allowed_tools=[])
    req = httpx.Request("POST", "http://gateway.test/v1/chat/completions")
    llm_fail = ScriptedLLM([APITimeoutError(req), APITimeoutError(req)])
    runner_llm = AgentRunner(
        db_session,
        llm_fail,  # type: ignore[arg-type]
        build_default_registry(),
        llm_retry_policy=policy,
        clock=lambda: now,
    )
    mid = runner_llm.execute_run(run_llm.id)
    assert mid.status == RunStatus.PENDING.value
    claimed = claim_next_run(db_session, "w1", lease_seconds=30.0, now=now + timedelta(seconds=2))
    assert claimed is not None
    dead_llm = runner_llm.execute_run(run_llm.id, lease_owner="w1")
    assert dead_llm.status == RunStatus.DEAD_LETTER.value
    assert dead_llm.dead_letter_reason is not None
    assert dead_llm.steps[0].status == StepStatus.DEAD_LETTER.value
    assert dead_llm.steps[0].attempt == 2

    # 2. Permanent LLM failure (400 BadRequest) -> failed immediately (no retry)
    run_perm = _seed_run(db_session, allowed_tools=[])
    bad_resp = httpx.Response(400, request=req)
    llm_perm = ScriptedLLM([BadRequestError("invalid request", response=bad_resp, body=None)])
    failed_perm = AgentRunner(
        db_session,
        llm_perm,  # type: ignore[arg-type]
        build_default_registry(),
        llm_retry_policy=policy,
    ).execute_run(run_perm.id)
    assert failed_perm.status == RunStatus.FAILED.value
    assert failed_perm.steps[0].attempt == 1

    # 3. Transient read-only tool timeout -> retry -> dead_letter
    registry = ToolRegistry()

    @registry.register(
        "flaky_read",
        description="Always times out.",
        parameters={"type": "object", "properties": {}},
        timeout_seconds=0.05,
        side_effecting=False,
    )
    def flaky_read() -> str:
        import time

        time.sleep(0.25)
        return "never"

    run_tool = _seed_run(db_session, allowed_tools=["flaky_read"])
    llm_tool = ScriptedLLM([_make_completion(tool_calls=[_tool_call("t1", "flaky_read", {})])])
    runner_tool = AgentRunner(
        db_session,
        llm_tool,  # type: ignore[arg-type]
        registry,
        tool_retry_policy=policy,
        clock=lambda: now,
    )
    first_tool = runner_tool.execute_run(run_tool.id)
    assert first_tool.status == RunStatus.PENDING.value
    claimed_tool = claim_next_run(
        db_session,
        "w2",
        lease_seconds=30.0,
        now=now + timedelta(seconds=2),
    )
    assert claimed_tool is not None
    dead_tool = runner_tool.execute_run(run_tool.id, lease_owner="w2")
    assert dead_tool.status == RunStatus.DEAD_LETTER.value
    steps = {s.seq: s for s in dead_tool.steps}
    assert steps[1].status == StepStatus.DEAD_LETTER.value
    assert steps[1].attempt == 2


def test_human_in_the_loop_approve_and_reject_flows(db_session: Session) -> None:
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(email_outbox=outbox)  # send_email requires_approval=True

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_tool_registry] = lambda: registry

    # --- Approve path ---
    fake_llm_approve = ScriptedLLM(
        [
            _make_completion(
                tool_calls=[
                    _tool_call(
                        "email_1",
                        "send_email",
                        {"to": "alice@example.com", "subject": "Hi", "body": "Approved!"},
                    )
                ]
            ),
            _make_completion(content="Email sent after approval."),
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm_approve

    with TestClient(app) as client:
        tools = {t["name"]: t for t in client.get("/tools").json()}
        assert tools["send_email"]["requires_approval"] is True
        assert tools["calculator"]["requires_approval"] is False

        agent = client.post(
            "/agents",
            json={
                "name": "approval-agent",
                "system_prompt": "Send email with approval.",
                "allowed_tools": ["send_email"],
            },
        ).json()
        run = client.post(
            "/runs",
            json={"agent_definition_id": agent["id"], "input": {"prompt": "Email Alice"}},
        ).json()

        paused = client.post(f"/runs/{run['id']}/execute").json()
        assert paused["status"] == RunStatus.WAITING_APPROVAL.value
        assert paused["lease_owner"] is None
        assert paused["steps"][1]["status"] == StepStatus.WAITING_APPROVAL.value
        assert paused["steps"][1]["approval_status"] == ApprovalStatus.PENDING.value
        assert outbox == []

        # Worker must skip waiting_approval runs.
        assert claim_next_run(db_session, "w1", lease_seconds=30.0) is None

        approved = client.post(
            f"/runs/{run['id']}/approve",
            json={"actor": "admin@company.test", "note": "Looks good"},
        )
        assert approved.status_code == 200
        approved_body = approved.json()
        assert approved_body["status"] == RunStatus.PENDING.value
        assert approved_body["steps"][1]["approval_status"] == ApprovalStatus.APPROVED.value
        assert approved_body["steps"][1]["approved_by"] == "admin@company.test"

        resumed = client.post(f"/runs/{run['id']}/execute").json()
        assert resumed["status"] == RunStatus.COMPLETED.value
        assert resumed["output"] == {"content": "Email sent after approval."}
        assert len(outbox) == 1
        assert resumed["steps"][1]["attempt"] == 1

        # Approving a completed run returns 409; missing run returns 404.
        assert client.post(f"/runs/{run['id']}/approve").status_code == 409
        assert client.post(f"/runs/{uuid.uuid4()}/approve").status_code == 404

        # --- Reject path ---
        outbox.clear()
        fake_llm_reject = ScriptedLLM(
            [
                _make_completion(
                    tool_calls=[
                        _tool_call(
                            "email_2",
                            "send_email",
                            {"to": "bob@example.com", "subject": "Hi", "body": "Stop!"},
                        )
                    ]
                ),
                _make_completion(content="Understood, did not send email."),
            ]
        )
        app.dependency_overrides[get_llm_client] = lambda: fake_llm_reject

        run2 = client.post(
            "/runs",
            json={"agent_definition_id": agent["id"], "input": {"prompt": "Email Bob"}},
        ).json()
        paused2 = client.post(f"/runs/{run2['id']}/execute").json()
        assert paused2["status"] == RunStatus.WAITING_APPROVAL.value

        rejected = client.post(
            f"/runs/{run2['id']}/reject",
            json={"actor": "reviewer", "note": "Wrong recipient"},
        )
        assert rejected.status_code == 200
        rej_body = rejected.json()
        assert rej_body["status"] == RunStatus.PENDING.value
        assert rej_body["steps"][1]["status"] == StepStatus.REJECTED.value
        assert rej_body["steps"][1]["approval_status"] == ApprovalStatus.REJECTED.value

        resumed2 = client.post(f"/runs/{run2['id']}/execute").json()
        assert resumed2["status"] == RunStatus.COMPLETED.value
        assert resumed2["output"] == {"content": "Understood, did not send email."}
        assert outbox == []
        tool_msgs = [m for m in fake_llm_reject.calls[1] if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert json.loads(tool_msgs[0]["content"])["rejected"] is True

    app.dependency_overrides.clear()


def test_cancellation_pending_waiting_running_and_terminal(db_session: Session) -> None:
    registry = build_default_registry()
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_tool_registry] = lambda: registry

    with TestClient(app) as client:
        agent = client.post(
            "/agents",
            json={
                "name": "cancel-agent",
                "system_prompt": "Cancelable.",
                "allowed_tools": ["send_email", "calculator"],
            },
        ).json()

        # 1. Cancel pending run -> immediate cancelled
        pending_run = client.post(
            "/runs",
            json={"agent_definition_id": agent["id"], "input": {"prompt": "wait"}},
        ).json()
        cancel_pending = client.post(f"/runs/{pending_run['id']}/cancel")
        assert cancel_pending.status_code == 200
        assert cancel_pending.json()["status"] == RunStatus.CANCELLED.value
        assert cancel_pending.json()["cancel_requested"] is True
        assert claim_next_run(db_session, "w1", lease_seconds=30.0) is None

        # Cancelling terminal run returns 409; missing run returns 404.
        assert client.post(f"/runs/{pending_run['id']}/cancel").status_code == 409
        assert client.post(f"/runs/{uuid.uuid4()}/cancel").status_code == 404

        # 2. Cancel waiting_approval run -> immediate cancelled + waiting step skipped
        app.dependency_overrides[get_llm_client] = lambda: ScriptedLLM(
            [
                _make_completion(
                    tool_calls=[
                        _tool_call(
                            "e1",
                            "send_email",
                            {"to": "a@example.com", "subject": "S", "body": "B"},
                        )
                    ]
                )
            ]
        )
        wait_run = client.post(
            "/runs",
            json={"agent_definition_id": agent["id"], "input": {"prompt": "email"}},
        ).json()
        assert client.post(f"/runs/{wait_run['id']}/execute").json()["status"] == "waiting_approval"
        cancel_wait = client.post(f"/runs/{wait_run['id']}/cancel")
        assert cancel_wait.status_code == 200
        assert cancel_wait.json()["status"] == RunStatus.CANCELLED.value
        assert cancel_wait.json()["steps"][1]["status"] == StepStatus.SKIPPED.value

        # 3. Cancel active running run cooperatively mid-LLM-call
        active_run = client.post(
            "/runs",
            json={"agent_definition_id": agent["id"], "input": {"prompt": "calc"}},
        ).json()
        active_id = uuid.UUID(active_run["id"])
        claimed = claim_next_run(db_session, "w-coop", lease_seconds=60.0)
        assert claimed is not None and claimed.id == active_id

        cancel_mid = client.post(f"/runs/{active_id}/cancel")
        assert cancel_mid.status_code == 200
        assert cancel_mid.json()["status"] == RunStatus.RUNNING.value
        assert cancel_mid.json()["cancel_requested"] is True

        unused_llm = ScriptedLLM([])
        stopped = AgentRunner(db_session, unused_llm, registry).execute_run(  # type: ignore[arg-type]
            active_id,
            lease_owner="w-coop",
        )
        assert stopped.status == RunStatus.CANCELLED.value
        assert stopped.lease_owner is None
        assert unused_llm.calls == []

        # 4. Cancel running run whose lease already expired -> immediate cancelled
        expired_run = client.post(
            "/runs",
            json={"agent_definition_id": agent["id"], "input": {"prompt": "stale"}},
        ).json()
        expired_id = uuid.UUID(expired_run["id"])
        row = db_session.get(Run, expired_id)
        assert row is not None
        row.status = RunStatus.RUNNING.value
        row.lease_owner = "dead-worker"
        row.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        db_session.commit()

        cancel_expired = client.post(f"/runs/{expired_id}/cancel")
        assert cancel_expired.status_code == 200
        assert cancel_expired.json()["status"] == RunStatus.CANCELLED.value
        assert cancel_expired.json()["lease_owner"] is None

    app.dependency_overrides.clear()

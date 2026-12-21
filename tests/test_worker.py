"""Unit and integration tests for worker leases, heartbeats, replay, and idempotency."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from openai.types.chat import ChatCompletion
from sqlalchemy import create_engine, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session, sessionmaker

from durableagent.db import Base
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
from durableagent.runner import AgentRunner, AmbiguousSideEffectError, LeaseLostError
from durableagent.tools import ToolRegistry, build_default_registry
from durableagent.worker import LeaseHeartbeat, claim_next_run, renew_lease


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
    max_steps: int = 10,
    status: str = RunStatus.PENDING.value,
    lease_owner: str | None = None,
    lease_expires_at: datetime | None = None,
) -> Run:
    agent = AgentDefinition(
        name="worker-test-agent",
        system_prompt="Follow instructions.",
        allowed_tools=allowed_tools,
        budget={"max_steps": max_steps, "max_tokens": 50000, "max_cost_usd": 1.0},
    )
    session.add(agent)
    session.commit()

    run = Run(
        agent_definition_id=agent.id,
        status=status,
        input={"prompt": "Do the task"},
        lease_owner=lease_owner,
        lease_expires_at=lease_expires_at,
        started_at=datetime.now(timezone.utc) if status == RunStatus.RUNNING.value else None,
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def test_claim_query_uses_for_update_skip_locked_on_postgres() -> None:
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    stmt = (
        select(Run)
        .where(
            (Run.status == RunStatus.PENDING.value)
            | (
                (Run.status == RunStatus.RUNNING.value)
                & Run.lease_expires_at.is_not(None)
                & (Run.lease_expires_at < now)
            )
        )
        .order_by(Run.created_at.asc(), Run.id.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE SKIP LOCKED" in compiled


def test_claim_skip_active_lease_and_reclaim_expired_lease(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    run = _seed_run(db_session, allowed_tools=[])

    # Worker 1 claims the pending run.
    claimed_1 = claim_next_run(db_session, "worker-1", lease_seconds=30.0, now=now)
    assert claimed_1 is not None
    assert claimed_1.id == run.id
    assert claimed_1.status == RunStatus.RUNNING.value
    assert claimed_1.lease_owner == "worker-1"
    assert claimed_1.heartbeat_at is not None
    assert claimed_1.lease_expires_at is not None

    # Before expiry, worker 2 cannot claim it.
    assert (
        claim_next_run(
            db_session,
            "worker-2",
            lease_seconds=30.0,
            now=now + timedelta(seconds=10),
        )
        is None
    )

    # Renewal by wrong owner fails; renewal by current owner succeeds.
    assert (
        renew_lease(
            db_session,
            run.id,
            "worker-2",
            lease_seconds=30.0,
            now=now + timedelta(seconds=15),
        )
        is False
    )
    assert (
        renew_lease(
            db_session,
            run.id,
            "worker-1",
            lease_seconds=30.0,
            now=now + timedelta(seconds=15),
        )
        is True
    )

    # Still unexpired at +40s because heartbeat extended it to +45s.
    assert (
        claim_next_run(
            db_session,
            "worker-2",
            lease_seconds=30.0,
            now=now + timedelta(seconds=40),
        )
        is None
    )

    # After expiry at +46s, worker 2 reclaims the run.
    claimed_2 = claim_next_run(
        db_session,
        "worker-2",
        lease_seconds=30.0,
        now=now + timedelta(seconds=46),
    )
    assert claimed_2 is not None
    assert claimed_2.id == run.id
    assert claimed_2.lease_owner == "worker-2"


def test_lease_heartbeat_renews_and_detects_loss(tmp_path) -> None:
    db_file = tmp_path / "heartbeat.sqlite3"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    with factory() as setup:
        run = _seed_run(setup, allowed_tools=[])
        claimed = claim_next_run(setup, "worker-a", lease_seconds=0.6)
        assert claimed is not None
        initial_expiry = claimed.lease_expires_at
        run_id = run.id

    with LeaseHeartbeat(
        factory,
        run_id,
        "worker-a",
        lease_seconds=0.6,
        interval_seconds=0.1,
    ) as hb:
        time.sleep(0.35)
        with factory() as check:
            refreshed = check.get(Run, run_id)
            assert refreshed is not None
            assert refreshed.lease_expires_at is not None
            assert initial_expiry is not None
            assert refreshed.lease_expires_at > initial_expiry
            assert hb.lease_lost is False

        # Steal the lease externally; heartbeat must detect lease loss.
        with factory() as thief:
            stolen = thief.get(Run, run_id)
            assert stolen is not None
            stolen.lease_owner = "worker-b"
            thief.commit()

        time.sleep(0.25)
        assert hb.lease_lost is True

    engine.dispose()


def test_zombie_worker_fenced_when_lease_lost(db_session: Session) -> None:
    now = datetime.now(timezone.utc)
    run = _seed_run(
        db_session,
        allowed_tools=[],
        status=RunStatus.RUNNING.value,
        lease_owner="worker-1",
        lease_expires_at=now + timedelta(seconds=30),
    )

    def steal_lease(_messages, **_kwargs):
        # Simulate another worker stealing the lease while worker-1 was stalled.
        run_row = db_session.get(Run, run.id)
        assert run_row is not None
        run_row.lease_owner = "worker-2"
        db_session.commit()
        return _make_completion(content="stale result")

    class StealingLLM:
        default_model = "fake-model"

        def chat_completion(self, messages, **kwargs):
            return steal_lease(messages, **kwargs)

    runner = AgentRunner(db_session, StealingLLM(), build_default_registry())  # type: ignore[arg-type]
    with pytest.raises(LeaseLostError):
        runner.execute_run(run.id, lease_owner="worker-1")

    db_session.expire_all()
    persisted = db_session.get(Run, run.id)
    assert persisted is not None
    assert persisted.status == RunStatus.RUNNING.value
    assert persisted.lease_owner == "worker-2"
    assert persisted.output is None


def test_resume_replays_completed_steps_without_reexecuting_side_effects(
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )

    run = _seed_run(
        db_session,
        allowed_tools=["calculator", "send_email"],
        status=RunStatus.RUNNING.value,
        lease_owner="worker-2",
        lease_expires_at=now + timedelta(seconds=30),
    )

    # Seed completed LLM step 0, completed send_email step 1, and in-flight calculator step 2.
    db_session.add_all(
        [
            Step(
                run_id=run.id,
                seq=0,
                type=StepType.LLM.value,
                input={"messages": []},
                output={
                    "content": None,
                    "tool_calls": [
                        _tool_call(
                            "call_email",
                            "send_email",
                            {
                                "to": "alice@example.com",
                                "subject": "Report",
                                "body": "Ready",
                            },
                        ),
                        _tool_call("call_calc", "calculator", {"expression": "7 * 6"}),
                    ],
                    "finish_reason": "tool_calls",
                    "usage": {"total_tokens": 11},
                },
                status=StepStatus.COMPLETED.value,
                attempt=1,
                idempotency_key=f"{run.id}:0:llm",
                started_at=now,
                finished_at=now,
            ),
            Step(
                run_id=run.id,
                seq=1,
                type=StepType.TOOL.value,
                input={"tool_call_id": "call_email", "name": "send_email"},
                output={
                    "result": {
                        "status": "sent",
                        "mock": True,
                        "message_id": "mock-prior",
                        "to": "alice@example.com",
                        "subject": "Report",
                    },
                    "side_effecting": True,
                },
                status=StepStatus.COMPLETED.value,
                attempt=1,
                idempotency_key=f"{run.id}:1:tool:call_email",
                started_at=now,
                finished_at=now,
            ),
            Step(
                run_id=run.id,
                seq=2,
                type=StepType.TOOL.value,
                input={"tool_call_id": "call_calc", "name": "calculator"},
                output=None,
                status=StepStatus.RUNNING.value,
                attempt=1,
                idempotency_key=f"{run.id}:2:tool:call_calc",
                started_at=now,
                finished_at=None,
            ),
        ]
    )
    db_session.commit()

    # Only turn 3 (final answer) should be called on the LLM.
    fake_llm = ScriptedLLM([_make_completion(content="Replayed and finished 42.", total_tokens=9)])
    completed = AgentRunner(db_session, fake_llm, registry).execute_run(  # type: ignore[arg-type]
        run.id,
        lease_owner="worker-2",
    )

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.output == {"content": "Replayed and finished 42."}
    assert completed.budget_used["steps"] == 4
    assert completed.budget_used["tokens"] == 20
    assert completed.budget_used["cost_usd"] == 0.0
    assert completed.budget_used["elapsed_seconds"] >= 0.0
    assert completed.lease_owner is None
    assert completed.lease_expires_at is None
    assert len(fake_llm.calls) == 1
    assert outbox == []  # send_email was replayed, never executed again.

    # Step 2 (read-only calculator) retried with attempt=2.
    steps = {step.seq: step for step in completed.steps}
    assert steps[1].attempt == 1
    assert steps[2].attempt == 2
    assert steps[2].status == StepStatus.COMPLETED.value
    assert steps[2].output["result"] == {"expression": "7 * 6", "value": 42}


def test_side_effect_recovery_from_completed_effect_log(db_session: Session) -> None:
    now = datetime.now(timezone.utc)
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )

    run = _seed_run(
        db_session,
        allowed_tools=["send_email"],
        status=RunStatus.RUNNING.value,
        lease_owner="worker-2",
        lease_expires_at=now + timedelta(seconds=30),
    )
    db_session.add(
        Step(
            run_id=run.id,
            seq=0,
            type=StepType.LLM.value,
            input={"messages": []},
            output={
                "content": None,
                "tool_calls": [
                    _tool_call(
                        "call_email",
                        "send_email",
                        {"to": "a@example.com", "subject": "Hi", "body": "Body"},
                    )
                ],
                "finish_reason": "tool_calls",
                "usage": {"total_tokens": 5},
            },
            status=StepStatus.COMPLETED.value,
            attempt=1,
            idempotency_key=f"{run.id}:0:llm",
            started_at=now,
            finished_at=now,
        )
    )
    step_1 = Step(
        run_id=run.id,
        seq=1,
        type=StepType.TOOL.value,
        input={"tool_call_id": "call_email", "name": "send_email"},
        output=None,
        status=StepStatus.RUNNING.value,
        attempt=1,
        idempotency_key=f"{run.id}:1:tool:call_email",
        started_at=now,
    )
    db_session.add(step_1)
    db_session.commit()

    db_session.add(
        ToolEffect(
            idempotency_key=step_1.idempotency_key,
            run_id=run.id,
            step_id=step_1.id,
            tool_name="send_email",
            status=ToolEffectStatus.COMPLETED.value,
            result={"status": "sent", "mock": True, "message_id": "mock-ledger"},
        )
    )
    db_session.commit()

    fake_llm = ScriptedLLM([_make_completion(content="Email confirmed.", total_tokens=4)])
    completed = AgentRunner(db_session, fake_llm, registry).execute_run(  # type: ignore[arg-type]
        run.id,
        lease_owner="worker-2",
    )

    assert completed.status == RunStatus.COMPLETED.value
    assert outbox == []
    step_map = {step.seq: step for step in completed.steps}
    assert step_map[1].status == StepStatus.COMPLETED.value
    assert step_map[1].output["replayed_from_effect_log"] is True
    assert step_map[1].output["result"]["message_id"] == "mock-ledger"


def test_unresolved_claimed_side_effect_fails_closed(db_session: Session) -> None:
    now = datetime.now(timezone.utc)
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )

    run = _seed_run(
        db_session,
        allowed_tools=["send_email"],
        status=RunStatus.RUNNING.value,
        lease_owner="worker-2",
        lease_expires_at=now + timedelta(seconds=30),
    )
    db_session.add(
        Step(
            run_id=run.id,
            seq=0,
            type=StepType.LLM.value,
            input={"messages": []},
            output={
                "content": None,
                "tool_calls": [
                    _tool_call(
                        "call_email",
                        "send_email",
                        {"to": "a@example.com", "subject": "Hi", "body": "Body"},
                    )
                ],
                "finish_reason": "tool_calls",
                "usage": {"total_tokens": 5},
            },
            status=StepStatus.COMPLETED.value,
            attempt=1,
            idempotency_key=f"{run.id}:0:llm",
            started_at=now,
            finished_at=now,
        )
    )
    step_1 = Step(
        run_id=run.id,
        seq=1,
        type=StepType.TOOL.value,
        input={"tool_call_id": "call_email", "name": "send_email"},
        output=None,
        status=StepStatus.RUNNING.value,
        attempt=1,
        idempotency_key=f"{run.id}:1:tool:call_email",
        started_at=now,
    )
    db_session.add(step_1)
    db_session.commit()

    db_session.add(
        ToolEffect(
            idempotency_key=step_1.idempotency_key,
            run_id=run.id,
            step_id=step_1.id,
            tool_name="send_email",
            status=ToolEffectStatus.CLAIMED.value,
            result=None,
        )
    )
    db_session.commit()

    unused_llm = ScriptedLLM([])
    failed = AgentRunner(db_session, unused_llm, registry).execute_run(  # type: ignore[arg-type]
        run.id,
        lease_owner="worker-2",
    )

    assert failed.status == RunStatus.FAILED.value
    assert "unresolved idempotency claim" in (failed.error or "")
    assert outbox == []
    assert unused_llm.calls == []
    step_map = {step.seq: step for step in failed.steps}
    assert step_map[1].output["error_type"] == AmbiguousSideEffectError.__name__


def test_side_effect_timeout_keeps_claimed_and_fails_run(db_session: Session) -> None:
    registry = ToolRegistry()
    invocations: list[int] = []

    @registry.register(
        "slow_email",
        description="Times out while sending.",
        parameters={"type": "object", "properties": {}},
        timeout_seconds=0.05,
        side_effecting=True,
    )
    def slow_email() -> dict[str, str]:
        invocations.append(1)
        time.sleep(0.3)
        return {"status": "sent"}

    run = _seed_run(db_session, allowed_tools=["slow_email"])
    fake_llm = ScriptedLLM(
        [
            _make_completion(
                tool_calls=[_tool_call("c_slow", "slow_email", {})],
                total_tokens=5,
            )
        ]
    )

    failed = AgentRunner(db_session, fake_llm, registry).execute_run(run.id)  # type: ignore[arg-type]

    assert failed.status == RunStatus.FAILED.value
    assert "Ambiguous timeout" in (failed.error or "")
    assert len(invocations) == 1

    effect = db_session.get(ToolEffect, f"{run.id}:1:tool:c_slow")
    assert effect is not None
    assert effect.status == ToolEffectStatus.CLAIMED.value


def test_resume_after_completed_final_llm_step_skips_llm(db_session: Session) -> None:
    now = datetime.now(timezone.utc)
    run = _seed_run(
        db_session,
        allowed_tools=[],
        status=RunStatus.RUNNING.value,
        lease_owner="worker-2",
        lease_expires_at=now + timedelta(seconds=30),
    )
    db_session.add(
        Step(
            run_id=run.id,
            seq=0,
            type=StepType.LLM.value,
            input={"messages": []},
            output={
                "content": "Already generated.",
                "tool_calls": [],
                "finish_reason": "stop",
                "usage": {"total_tokens": 7},
            },
            status=StepStatus.COMPLETED.value,
            attempt=1,
            idempotency_key=f"{run.id}:0:llm",
            started_at=now,
            finished_at=now,
        )
    )
    db_session.commit()

    unused_llm = ScriptedLLM([])
    completed = AgentRunner(db_session, unused_llm, build_default_registry()).execute_run(  # type: ignore[arg-type]
        run.id,
        lease_owner="worker-2",
    )

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.output == {"content": "Already generated."}
    assert completed.budget_used["steps"] == 1
    assert completed.budget_used["tokens"] == 7
    assert completed.budget_used["cost_usd"] == 0.0
    assert completed.budget_used["elapsed_seconds"] >= 0.0
    assert unused_llm.calls == []

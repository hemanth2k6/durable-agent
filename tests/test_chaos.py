"""Chaos tests killing real worker OS processes mid-run against PostgreSQL."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from durableagent.db import create_db_engine
from durableagent.models import (
    AgentDefinition,
    Run,
    RunStatus,
    Step,
    StepStatus,
    ToolEffect,
    ToolEffectStatus,
)

POSTGRES_URL = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not POSTGRES_URL.startswith("postgresql"),
    reason="Chaos tests require PostgreSQL via TEST_DATABASE_URL",
)

_CHILD_WORKER_SCRIPT = r"""
import json
import os
import signal
import sys
import threading
import time
import uuid
from pathlib import Path

from openai.types.chat import ChatCompletion
from sqlalchemy.orm import sessionmaker

from durableagent.db import create_db_engine
from durableagent.runner import AgentRunner
from durableagent.tools import ToolRegistry
from durableagent.worker import Worker

db_url = os.environ["CHAOS_DB_URL"]
worker_id = os.environ["CHAOS_WORKER_ID"]
mode = os.environ["CHAOS_MODE"]
event_log = Path(os.environ["CHAOS_EVENT_LOG"])
ready_file = Path(os.environ["CHAOS_READY_FILE"])
lease_seconds = float(os.environ.get("CHAOS_LEASE_SECONDS", "1.2"))
heartbeat_seconds = float(os.environ.get("CHAOS_HEARTBEAT_SECONDS", "0.25"))
expected_runs = int(os.environ.get("CHAOS_EXPECTED_RUNS", "1"))


def log_event(event: str, **extra) -> None:
    payload = json.dumps({"worker": worker_id, "event": event, **extra}) + "\n"
    fd = os.open(str(event_log), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)


def make_completion(*, content=None, tool_calls=None, total_tokens=10) -> ChatCompletion:
    message = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return ChatCompletion.model_validate(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "chaos-model",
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


class ChaosLLM:
    default_model = "chaos-model"

    def chat_completion(self, messages, **_kwargs):
        tool_results = [m for m in messages if m.get("role") == "tool"]
        if not tool_results:
            log_event("llm_turn_0")
            if mode == "single_email":
                calls = [
                    {
                        "id": "call_email",
                        "type": "function",
                        "function": {
                            "name": "send_email",
                            "arguments": json.dumps(
                                {
                                    "to": "ops@example.com",
                                    "subject": "Alert",
                                    "body": "Chaos check",
                                }
                            ),
                        },
                    }
                ]
            else:
                calls = [
                    {
                        "id": "call_email",
                        "type": "function",
                        "function": {
                            "name": "send_email",
                            "arguments": json.dumps(
                                {
                                    "to": "ops@example.com",
                                    "subject": "Alert",
                                    "body": "Chaos check",
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_read",
                        "type": "function",
                        "function": {
                            "name": "read_check",
                            "arguments": json.dumps({"label": "post-email"}),
                        },
                    },
                ]
            return make_completion(tool_calls=calls, total_tokens=12)

        log_event("llm_final")
        return make_completion(content="Chaos run completed safely.", total_tokens=8)


registry = ToolRegistry()


@registry.register(
    "send_email",
    description="Mock side-effecting email tool logging across OS processes.",
    parameters={
        "type": "object",
        "properties": {
            "to": {"type": "string"},
            "subject": {"type": "string"},
            "body": {"type": "string"},
        },
        "required": ["to", "subject", "body"],
        "additionalProperties": False,
    },
    timeout_seconds=10.0,
    side_effecting=True,
)
def send_email(to: str, subject: str, body: str):
    log_event("send_email", to=to, subject=subject)
    if mode == "hang_in_email" and worker_id == "worker-1":
        ready_file.write_text("hang_in_email", encoding="utf-8")
        time.sleep(30)
    return {"status": "sent", "mock": True, "to": to, "subject": subject}


@registry.register(
    "read_check",
    description="Read-only check step.",
    parameters={
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
        "additionalProperties": False,
    },
    timeout_seconds=10.0,
    side_effecting=False,
)
def read_check(label: str):
    log_event("read_check", label=label)
    if mode == "hang_in_readonly" and worker_id == "worker-1":
        ready_file.write_text("hang_in_readonly", encoding="utf-8")
        time.sleep(30)
    return {"ok": True, "label": label}


if mode == "kill_after_effect_commit" and worker_id == "worker-1":
    original_update_budget = AgentRunner._update_budget_used

    def patched_update_budget(self, run_id, *, lease_owner, steps, tokens, cost_usd=0.0, started_at=None):
        # Simulate SIGKILL right after tool_effects commits 'completed' but before
        # the Step row is updated from 'running' to 'completed'.
        for obj in list(self.db.dirty) + list(self.db.identity_map.values()):
            if (
                getattr(obj, "__tablename__", None) == "steps"
                and getattr(obj, "type", None) == "tool"
                and getattr(obj, "status", None) == "completed"
            ):
                from durableagent.models import ToolEffect
                side_effect_engine = create_db_engine(db_url)
                with sessionmaker(bind=side_effect_engine)() as side_session:
                    effect = side_session.get(ToolEffect, obj.idempotency_key)
                    if effect is not None:
                        effect.status = "completed"
                        effect.result = obj.output["result"]
                        side_session.commit()
                side_effect_engine.dispose()
                self.db.rollback()
                ready_file.write_text("killed_after_effect_commit", encoding="utf-8")
                os.kill(os.getpid(), signal.SIGKILL)
        return original_update_budget(
            self,
            run_id,
            lease_owner=lease_owner,
            steps=steps,
            tokens=tokens,
            cost_usd=cost_usd,
            started_at=started_at,
        )

    AgentRunner._update_budget_used = patched_update_budget


engine = create_db_engine(db_url)
factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
worker = Worker(
    session_factory=factory,
    llm_client=ChaosLLM(),
    registry=registry,
    worker_id=worker_id,
    poll_interval_seconds=0.05,
    lease_seconds=lease_seconds,
    heartbeat_interval_seconds=heartbeat_seconds,
)

processed = 0
deadline = time.monotonic() + 20.0
while processed < expected_runs and time.monotonic() < deadline:
    run = worker.run_once()
    if run is not None:
        log_event("run_finished", run_id=str(run.id), status=run.status)
        processed += 1
    else:
        time.sleep(0.05)

engine.dispose()
"""


def _read_events(event_log: Path) -> list[dict]:
    if not event_log.exists():
        return []
    return [
        json.loads(line)
        for line in event_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _wait_for_file(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for marker file {path}")


def _create_committed_run(
    factory: sessionmaker[Session],
    *,
    allowed_tools: list[str],
    prompt: str = "Execute chaos run",
) -> uuid.UUID:
    with factory() as session:
        agent = AgentDefinition(
            name=f"chaos-agent-{uuid.uuid4().hex[:6]}",
            system_prompt="Use tools reliably.",
            allowed_tools=allowed_tools,
            budget={"max_steps": 10, "max_tokens": 50000, "max_cost_usd": 1.0},
        )
        session.add(agent)
        session.commit()
        run = Run(agent_definition_id=agent.id, input={"prompt": prompt})
        session.add(run)
        session.commit()
        return run.id


def _cleanup_runs(factory: sessionmaker[Session], run_ids: list[uuid.UUID]) -> None:
    with factory() as session:
        runs = list(session.scalars(select(Run).where(Run.id.in_(run_ids))).all())
        agent_ids = [r.agent_definition_id for r in runs]
        for r in runs:
            session.delete(r)
        session.commit()
        for aid in agent_ids:
            agent = session.get(AgentDefinition, aid)
            if agent is not None:
                session.delete(agent)
        session.commit()


def _spawn_worker(
    *,
    worker_id: str,
    mode: str,
    event_log: Path,
    ready_file: Path,
    lease_seconds: float = 1.2,
    heartbeat_seconds: float = 0.25,
    expected_runs: int = 1,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env.update(
        {
            "CHAOS_DB_URL": POSTGRES_URL,
            "CHAOS_WORKER_ID": worker_id,
            "CHAOS_MODE": mode,
            "CHAOS_EVENT_LOG": str(event_log),
            "CHAOS_READY_FILE": str(ready_file),
            "CHAOS_LEASE_SECONDS": str(lease_seconds),
            "CHAOS_HEARTBEAT_SECONDS": str(heartbeat_seconds),
            "CHAOS_EXPECTED_RUNS": str(expected_runs),
        }
    )
    return subprocess.Popen(
        [sys.executable, "-c", _CHILD_WORKER_SCRIPT],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_sigkill_mid_run_replays_completed_steps_without_duplicate_email(
    test_engine,
    tmp_path: Path,
) -> None:
    factory = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    event_log = tmp_path / "events.jsonl"
    ready_file = tmp_path / "ready.flag"
    run_id = _create_committed_run(factory, allowed_tools=["send_email", "read_check"])

    w1 = _spawn_worker(
        worker_id="worker-1",
        mode="hang_in_readonly",
        event_log=event_log,
        ready_file=ready_file,
    )
    try:
        _wait_for_file(ready_file)
        # Hard-kill worker 1 mid-run while it holds the lease on step 2.
        w1.kill()
        w1.wait(timeout=5)

        with factory() as session:
            mid = session.get(Run, run_id)
            assert mid is not None
            assert mid.status == RunStatus.RUNNING.value
            assert mid.lease_owner == "worker-1"

        w2 = _spawn_worker(
            worker_id="worker-2",
            mode="normal",
            event_log=event_log,
            ready_file=ready_file,
        )
        stdout2, stderr2 = w2.communicate(timeout=15)
        assert w2.returncode == 0, f"worker-2 failed: {stdout2}\n{stderr2}"

        with factory() as session:
            final_run = session.get(Run, run_id)
            assert final_run is not None
            assert final_run.status == RunStatus.COMPLETED.value
            assert final_run.lease_owner is None
            assert final_run.lease_expires_at is None
            assert final_run.budget_used["steps"] == 4
            assert final_run.budget_used["tokens"] == 20
            assert final_run.budget_used["cost_usd"] == 0.0
            assert final_run.budget_used["elapsed_seconds"] >= 0.0

            steps = {
                s.seq: s
                for s in session.scalars(select(Step).where(Step.run_id == run_id)).all()
            }
            assert [(k, steps[k].type, steps[k].status) for k in sorted(steps)] == [
                (0, "llm", StepStatus.COMPLETED.value),
                (1, "tool", StepStatus.COMPLETED.value),
                (2, "tool", StepStatus.COMPLETED.value),
                (3, "llm", StepStatus.COMPLETED.value),
            ]
            assert steps[1].attempt == 1
            assert steps[2].attempt == 2

            effects = list(
                session.scalars(
                    select(ToolEffect).where(ToolEffect.run_id == run_id)
                ).all()
            )
            assert len(effects) == 1
            assert effects[0].status == ToolEffectStatus.COMPLETED.value

        events = _read_events(event_log)
        assert [e["worker"] for e in events if e["event"] == "llm_turn_0"] == ["worker-1"]
        assert [e["worker"] for e in events if e["event"] == "send_email"] == ["worker-1"]
        assert [e["worker"] for e in events if e["event"] == "read_check"] == [
            "worker-1",
            "worker-2",
        ]
        assert [e["worker"] for e in events if e["event"] == "llm_final"] == ["worker-2"]
    finally:
        if w1.poll() is None:
            w1.kill()
        _cleanup_runs(factory, [run_id])


def test_sigkill_after_effect_commit_before_step_update_recovers_without_duplicate(
    test_engine,
    tmp_path: Path,
) -> None:
    factory = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    event_log = tmp_path / "events.jsonl"
    ready_file = tmp_path / "ready.flag"
    run_id = _create_committed_run(factory, allowed_tools=["send_email"])

    w1 = _spawn_worker(
        worker_id="worker-1",
        mode="kill_after_effect_commit",
        event_log=event_log,
        ready_file=ready_file,
    )
    try:
        # Process kills itself via SIGKILL right after committing tool_effects.
        w1.wait(timeout=10)
        assert w1.returncode != 0

        with factory() as session:
            step_1 = session.scalars(
                select(Step).where(Step.run_id == run_id, Step.seq == 1)
            ).one()
            assert step_1.status == StepStatus.RUNNING.value

        w2 = _spawn_worker(
            worker_id="worker-2",
            mode="single_email",
            event_log=event_log,
            ready_file=ready_file,
        )
        stdout2, stderr2 = w2.communicate(timeout=15)
        assert w2.returncode == 0, f"worker-2 failed: {stdout2}\n{stderr2}"

        with factory() as session:
            final_run = session.get(Run, run_id)
            assert final_run is not None
            assert final_run.status == RunStatus.COMPLETED.value

            step_1 = session.scalars(
                select(Step).where(Step.run_id == run_id, Step.seq == 1)
            ).one()
            assert step_1.status == StepStatus.COMPLETED.value
            assert step_1.output["replayed_from_effect_log"] is True

        events = _read_events(event_log)
        assert [e["worker"] for e in events if e["event"] == "send_email"] == ["worker-1"]
        assert [e["worker"] for e in events if e["event"] == "llm_final"] == ["worker-2"]
    finally:
        if w1.poll() is None:
            w1.kill()
        _cleanup_runs(factory, [run_id])


def test_sigkill_mid_side_effect_fails_closed_without_duplicate(
    test_engine,
    tmp_path: Path,
) -> None:
    factory = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    event_log = tmp_path / "events.jsonl"
    ready_file = tmp_path / "ready.flag"
    run_id = _create_committed_run(factory, allowed_tools=["send_email"])

    w1 = _spawn_worker(
        worker_id="worker-1",
        mode="hang_in_email",
        event_log=event_log,
        ready_file=ready_file,
    )
    try:
        _wait_for_file(ready_file)
        w1.kill()
        w1.wait(timeout=5)

        w2 = _spawn_worker(
            worker_id="worker-2",
            mode="single_email",
            event_log=event_log,
            ready_file=ready_file,
        )
        stdout2, stderr2 = w2.communicate(timeout=15)
        assert w2.returncode == 0, f"worker-2 failed: {stdout2}\n{stderr2}"

        with factory() as session:
            final_run = session.get(Run, run_id)
            assert final_run is not None
            assert final_run.status == RunStatus.FAILED.value
            assert "unresolved idempotency claim" in (final_run.error or "")

        events = _read_events(event_log)
        assert [e["worker"] for e in events if e["event"] == "send_email"] == ["worker-1"]
    finally:
        if w1.poll() is None:
            w1.kill()
        _cleanup_runs(factory, [run_id])


def test_concurrent_workers_skip_locked_no_double_claims(
    test_engine,
    tmp_path: Path,
) -> None:
    factory = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    event_log = tmp_path / "events.jsonl"
    ready_file = tmp_path / "unused.flag"
    run_ids = [
        _create_committed_run(factory, allowed_tools=["send_email"])
        for _ in range(6)
    ]

    workers = [
        _spawn_worker(
            worker_id=f"race-worker-{idx}",
            mode="single_email",
            event_log=event_log,
            ready_file=ready_file,
            lease_seconds=5.0,
            heartbeat_seconds=1.0,
            expected_runs=6,
        )
        for idx in range(3)
    ]
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            with factory() as session:
                statuses = list(
                    session.scalars(select(Run.status).where(Run.id.in_(run_ids))).all()
                )
            if len(statuses) == 6 and all(s == RunStatus.COMPLETED.value for s in statuses):
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"Timed out waiting for runs to complete: {statuses}")

        events = _read_events(event_log)
        emails = [e for e in events if e["event"] == "send_email"]
        finished = [e["run_id"] for e in events if e["event"] == "run_finished"]
        assert len(emails) == 6
        assert sorted(finished) == sorted(str(rid) for rid in run_ids)
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        _cleanup_runs(factory, run_ids)

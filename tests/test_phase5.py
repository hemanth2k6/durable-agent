"""Tests for Phase 5: SSE events, OpenTelemetry tracing, replay, metrics, and UI."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.orm import Session, sessionmaker

from durableagent.db import get_db, get_session_factory
from durableagent.main import create_app
from durableagent.models import AgentDefinition, Run, RunStatus, Step, StepStatus, StepType
from durableagent.replay import replay_run
from durableagent.runner import AgentRunner
from durableagent.tools import build_default_registry, get_tool_registry
from durableagent.worker import claim_next_run


def _make_completion(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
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

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatCompletion:
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_raw = line[len("data: ") :]
        if event_name and data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


def _seed_run(session: Session, *, allowed_tools: list[str]) -> Run:
    agent = AgentDefinition(
        name="phase5-agent",
        system_prompt="Be observable.",
        allowed_tools=allowed_tools,
        budget={
            "max_steps": 10,
            "max_tokens": 50000,
            "max_cost_usd": 1.0,
            "max_wall_clock_seconds": 300.0,
        },
    )
    session.add(agent)
    session.commit()
    run = Run(agent_definition_id=agent.id, input={"prompt": "Compute 9 * 9 and email"})
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def test_opentelemetry_trace_per_run_and_resume_same_trace_id(
    db_session: Session,
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": "durableagent-test"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("durableagent-test")

    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )
    run = _seed_run(db_session, allowed_tools=["calculator", "send_email"])
    llm = ScriptedLLM(
        [
            _make_completion(
                tool_calls=[
                    _tool_call("c1", "calculator", {"expression": "9 * 9"}),
                    _tool_call(
                        "c2",
                        "send_email",
                        {"to": "ops@example.com", "subject": "Result", "body": "81"},
                    ),
                ],
                prompt_tokens=20,
                completion_tokens=10,
            ),
            _make_completion(content="81 computed and sent.", prompt_tokens=10, completion_tokens=5),
        ]
    )

    completed = AgentRunner(
        db_session,
        llm,  # type: ignore[arg-type]
        registry,
        input_cost_per_1k_usd=1.0,
        output_cost_per_1k_usd=2.0,
        tracer=tracer,
    ).execute_run(run.id)

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.trace_id is not None and len(completed.trace_id) == 32
    assert all(step.span_id is not None and len(step.span_id) == 16 for step in completed.steps)

    spans = exporter.get_finished_spans()
    assert len(spans) == 5  # 1 run span + 4 step spans
    trace_ids = {f"{s.context.trace_id:032x}" for s in spans}
    assert trace_ids == {completed.trace_id}
    assert sorted(s.name for s in spans) == [
        "durableagent.run",
        "durableagent.step.llm",
        "durableagent.step.llm",
        "durableagent.step.tool",
        "durableagent.step.tool",
    ]
    llm_spans = [s for s in spans if s.name == "durableagent.step.llm"]
    assert sum(s.attributes["gen_ai.usage.total_tokens"] for s in llm_spans) == 45
    tool_spans = {s.attributes["durableagent.tool.name"]: s for s in spans if s.name == "durableagent.step.tool"}
    assert tool_spans["send_email"].attributes["durableagent.tool.side_effecting"] is True

    # Resuming a paused/running run preserves the exact same trace_id.
    exporter.clear()
    resumed_run = _seed_run(db_session, allowed_tools=[])
    resumed_run.status = RunStatus.RUNNING.value
    resumed_run.lease_owner = "w-resume"
    resumed_run.lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=30)
    resumed_run.trace_id = "0123456789abcdef0123456789abcdef"
    db_session.commit()

    done_resume = AgentRunner(
        db_session,
        ScriptedLLM([_make_completion(content="resumed")]),  # type: ignore[arg-type]
        registry,
        tracer=tracer,
    ).execute_run(resumed_run.id, lease_owner="w-resume")

    assert done_resume.trace_id == "0123456789abcdef0123456789abcdef"
    resumed_trace_ids = {f"{s.context.trace_id:032x}" for s in exporter.get_finished_spans()}
    assert resumed_trace_ids == {"0123456789abcdef0123456789abcdef"}


def test_deterministic_replay_matches_without_live_llm_or_side_effects(
    db_session: Session,
) -> None:
    outbox: list[dict[str, Any]] = []
    registry = build_default_registry(
        email_outbox=outbox,
        send_email_requires_approval=False,
    )
    run = _seed_run(db_session, allowed_tools=["calculator", "send_email"])
    llm = ScriptedLLM(
        [
            _make_completion(
                tool_calls=[
                    _tool_call("c1", "calculator", {"expression": "6 * 7"}),
                    _tool_call(
                        "c2",
                        "send_email",
                        {"to": "dev@example.com", "subject": "Calc", "body": "42"},
                    ),
                ],
                prompt_tokens=10,
                completion_tokens=10,
            ),
            _make_completion(content="Result is 42.", prompt_tokens=10, completion_tokens=5),
        ]
    )

    source = AgentRunner(
        db_session,
        llm,  # type: ignore[arg-type]
        registry,
        input_cost_per_1k_usd=1.0,
        output_cost_per_1k_usd=2.0,
    ).execute_run(run.id)
    assert source.status == RunStatus.COMPLETED.value
    assert len(outbox) == 1

    # Replay via API endpoint must NOT trigger send_email a second time!
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_tool_registry] = lambda: registry
    with TestClient(app) as client:
        resp = client.post(
            f"/runs/{source.id}/replay",
            json={"execute_readonly_tools": False},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["source_run_id"] == str(source.id)
        assert body["matched_status"] is True
        assert body["matched_output"] is True
        assert body["step_diffs"] == []
        assert body["replay_run"]["replayed_from_run_id"] == str(source.id)
        assert body["replay_run"]["budget_used"]["cost_usd"] == source.budget_used["cost_usd"]
        assert len(outbox) == 1

        # Missing run -> 404; non-terminal run -> 409.
        assert client.post(f"/runs/{uuid.uuid4()}/replay").status_code == 404
        pending = _seed_run(db_session, allowed_tools=[])
        assert client.post(f"/runs/{pending.id}/replay").status_code == 409
    app.dependency_overrides.clear()

    # Replaying with execute_readonly_tools=True executes calculator live but still skips send_email.
    outcome = replay_run(
        db_session,
        source.id,
        registry=registry,
        execute_readonly_tools=True,
    )
    assert outcome.matched_status is True
    assert outcome.matched_output is True
    assert outcome.step_diffs == []
    assert len(outbox) == 1


def test_sse_stream_snapshot_and_live_updates(test_engine) -> None:
    factory = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    with factory() as setup:
        run = _seed_run(setup, allowed_tools=[])
        run_id = run.id
        agent_id = run.agent_definition_id

    app = create_app()
    app.dependency_overrides[get_session_factory] = lambda: factory

    try:
        with TestClient(app) as client:
            assert client.get(f"/runs/{uuid.uuid4()}/events").status_code == 404

            # Snapshot on pending run with follow=False
            snap = client.get(f"/runs/{run_id}/events", params={"follow": "false"})
            assert snap.status_code == 200
            assert "text/event-stream" in snap.headers["content-type"]
            events = _parse_sse(snap.text)
            assert [name for name, _ in events] == ["run.status"]
            assert events[0][1]["status"] == "pending"

            # Live stream completes when another thread executes the run.
            def finish_run() -> None:
                time.sleep(0.15)
                with factory() as session:
                    AgentRunner(
                        session,
                        ScriptedLLM([_make_completion(content="streamed!")]),  # type: ignore[arg-type]
                        build_default_registry(),
                    ).execute_run(run_id)

            worker_thread = threading.Thread(target=finish_run)
            worker_thread.start()
            live = client.get(
                f"/runs/{run_id}/events",
                params={"poll_interval_seconds": "0.05"},
            )
            worker_thread.join(timeout=5)
            live_events = _parse_sse(live.text)
            names = [name for name, _ in live_events]
            assert "run.status" in names
            assert "step.updated" in names
            assert names[-1] == "run.done"
            assert live_events[-1][1]["status"] == "completed"
    finally:
        app.dependency_overrides.clear()
        with factory() as cleanup:
            row = cleanup.get(Run, run_id)
            if row is not None:
                cleanup.delete(row)
                cleanup.commit()
            agent = cleanup.get(AgentDefinition, agent_id)
            if agent is not None:
                cleanup.delete(agent)
                cleanup.commit()


def test_prometheus_metrics_and_ui_endpoints(db_session: Session) -> None:
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    run_done = _seed_run(db_session, allowed_tools=[])
    run_done.status = RunStatus.COMPLETED.value
    run_done.lease_takeovers = 2
    db_session.add(
        Step(
            run_id=run_done.id,
            seq=0,
            type=StepType.LLM.value,
            input={"model": "fake-model"},
            output={"content": "ok", "usage": {"total_tokens": 10, "cost_usd": 0.01}},
            status=StepStatus.COMPLETED.value,
            attempt=3,  # 2 retries
            idempotency_key=f"{run_done.id}:0:llm",
            started_at=now,
            finished_at=now + timedelta(milliseconds=250),
        )
    )
    run_expired = _seed_run(db_session, allowed_tools=[])
    run_expired.status = RunStatus.RUNNING.value
    run_expired.lease_owner = "dead"
    run_expired.lease_expires_at = now - timedelta(seconds=10)
    db_session.commit()

    # Reclaiming expired lease increments lease_takeovers on that run (+1 -> total 3).
    claimed = claim_next_run(db_session, "alive", lease_seconds=30.0, now=now)
    assert claimed is not None
    assert claimed.lease_takeovers == 1

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        text = metrics_resp.text
        assert 'durableagent_runs_by_status{status="completed"} 1.0' in text
        assert 'durableagent_runs_by_status{status="running"} 1.0' in text
        assert 'durableagent_step_duration_seconds_count{status="completed",type="llm"} 1.0' in text
        assert 'durableagent_step_duration_seconds_sum{status="completed",type="llm"} 0.25' in text
        assert 'durableagent_retries_total{type="llm"} 2.0' in text
        assert "durableagent_lease_takeovers_total 3.0" in text

        root_resp = client.get("/", follow_redirects=False)
        assert root_resp.status_code in {302, 307}
        assert root_resp.headers["location"] == "/ui"

        ui_resp = client.get("/ui")
        assert ui_resp.status_code == 200
        assert "text/html" in ui_resp.headers["content-type"]
        assert "DurableAgent" in ui_resp.text
        assert "/events" in ui_resp.text
        assert "/replay" in ui_resp.text
    app.dependency_overrides.clear()

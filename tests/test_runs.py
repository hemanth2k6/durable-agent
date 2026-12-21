"""API tests for health and run endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from durableagent.models import Step, StepStatus, StepType


def _create_agent_via_api(client: TestClient, name: str = "runner-agent") -> dict:
    resp = client.post(
        "/agents",
        json={
            "name": name,
            "system_prompt": "Execute tasks reliably.",
            "allowed_tools": ["calculator"],
        },
    )
    assert resp.status_code == 201
    return resp.json()


def test_health_and_ready_endpoints(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ok", "database": "ok"}


def test_start_run_and_fetch_details_with_ordered_steps(
    client: TestClient,
    db_session: Session,
) -> None:
    agent = _create_agent_via_api(client)

    start_resp = client.post(
        "/runs",
        json={
            "agent_definition_id": agent["id"],
            "input": {"task": "Compute 2 + 2"},
        },
    )
    assert start_resp.status_code == 201
    run = start_resp.json()

    assert run["agent_definition_id"] == agent["id"]
    assert run["status"] == "pending"
    assert run["input"] == {"task": "Compute 2 + 2"}
    assert run["output"] is None
    assert run["budget_used"] == {
        "steps": 0,
        "tokens": 0,
        "cost_usd": 0.0,
        "elapsed_seconds": 0.0,
    }
    assert run["steps"] == []

    # Insert steps out of sequence order to verify GET /runs/{id} returns them sorted.
    run_uuid = uuid.UUID(run["id"])
    t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 20, 12, 0, 2, tzinfo=timezone.utc)
    db_session.add_all(
        [
            Step(
                run_id=run_uuid,
                seq=2,
                type=StepType.LLM.value,
                input={"messages": [{"role": "user", "content": "summarize"}]},
                output={"content": "4"},
                status=StepStatus.COMPLETED.value,
                attempt=1,
                idempotency_key=f"{run_uuid}:2",
                started_at=t0,
                finished_at=t1,
            ),
            Step(
                run_id=run_uuid,
                seq=1,
                type=StepType.TOOL.value,
                input={"tool": "calculator", "args": {"expr": "2+2"}},
                output={"result": 4},
                status=StepStatus.COMPLETED.value,
                attempt=1,
                idempotency_key=f"{run_uuid}:1",
                started_at=t0,
                finished_at=t1,
            ),
        ]
    )
    db_session.commit()

    detail_resp = client.get(f"/runs/{run['id']}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()

    assert [step["seq"] for step in detail["steps"]] == [1, 2]
    assert detail["steps"][0]["type"] == "tool"
    assert detail["steps"][0]["idempotency_key"] == f"{run_uuid}:1"
    assert detail["steps"][0]["output"] == {"result": 4}
    assert detail["steps"][1]["type"] == "llm"
    assert detail["steps"][1]["started_at"] is not None
    assert detail["steps"][1]["finished_at"] is not None


def test_list_runs_filtering(client: TestClient) -> None:
    agent_a = _create_agent_via_api(client, name="agent-a")
    agent_b = _create_agent_via_api(client, name="agent-b")

    run_a = client.post(
        "/runs",
        json={"agent_definition_id": agent_a["id"], "input": {"msg": "a"}},
    ).json()
    run_b = client.post(
        "/runs",
        json={"agent_definition_id": agent_b["id"], "input": {"msg": "b"}},
    ).json()

    filtered = client.get(
        "/runs",
        params={"agent_definition_id": agent_a["id"], "status": "pending"},
    )
    assert filtered.status_code == 200
    ids = [item["id"] for item in filtered.json()]
    assert ids == [run_a["id"]]
    assert run_b["id"] not in ids

    no_match = client.get("/runs", params={"status": "completed"})
    assert no_match.status_code == 200
    assert no_match.json() == []


def test_start_run_missing_agent_returns_404(client: TestClient) -> None:
    resp = client.post(
        "/runs",
        json={
            "agent_definition_id": str(uuid.uuid4()),
            "input": {"task": "noop"},
        },
    )
    assert resp.status_code == 404


def test_get_missing_run_returns_404(client: TestClient) -> None:
    resp = client.get(f"/runs/{uuid.uuid4()}")
    assert resp.status_code == 404

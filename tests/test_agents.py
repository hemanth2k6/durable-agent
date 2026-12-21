"""API tests for agent definition endpoints."""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient


def test_create_and_fetch_agent_definition(client: TestClient) -> None:
    payload = {
        "name": "  research-agent  ",
        "description": "Searches docs and summarizes findings.",
        "system_prompt": "Be concise and cite sources.",
        "allowed_tools": ["web_search", "read_url", "web_search"],
        "budget": {
            "max_steps": 10,
            "max_tokens": 25000,
            "max_cost_usd": 0.5,
            "max_wall_clock_seconds": 120.0,
        },
        "model": "gpt-4o",
    }

    create_resp = client.post("/agents", json=payload)
    assert create_resp.status_code == 201
    created = create_resp.json()

    assert uuid.UUID(created["id"])
    assert created["name"] == "research-agent"
    assert created["description"] == payload["description"]
    assert created["system_prompt"] == payload["system_prompt"]
    assert created["allowed_tools"] == ["web_search", "read_url"]
    assert created["budget"] == payload["budget"]
    assert created["model"] == "gpt-4o"
    assert created["created_at"] is not None
    assert created["updated_at"] is not None

    fetch_resp = client.get(f"/agents/{created['id']}")
    assert fetch_resp.status_code == 200
    assert fetch_resp.json() == created


def test_create_agent_definition_uses_defaults(client: TestClient) -> None:
    resp = client.post(
        "/agents",
        json={
            "name": "minimal-agent",
            "system_prompt": "Answer directly.",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["allowed_tools"] == []
    assert body["budget"] == {
        "max_steps": 20,
        "max_tokens": 100000,
        "max_cost_usd": 1.0,
        "max_wall_clock_seconds": 300.0,
    }
    assert body["model"] is None


def test_list_agents_and_pagination(client: TestClient) -> None:
    first = client.post(
        "/agents",
        json={"name": "agent-one", "system_prompt": "One"},
    ).json()
    second = client.post(
        "/agents",
        json={"name": "agent-two", "system_prompt": "Two"},
    ).json()

    all_resp = client.get("/agents")
    assert all_resp.status_code == 200
    ids = [item["id"] for item in all_resp.json()]
    assert first["id"] in ids
    assert second["id"] in ids

    page_resp = client.get("/agents", params={"limit": 1, "offset": 0})
    assert page_resp.status_code == 200
    assert len(page_resp.json()) == 1


def test_get_missing_agent_returns_404(client: TestClient) -> None:
    missing_id = uuid.uuid4()
    resp = client.get(f"/agents/{missing_id}")
    assert resp.status_code == 404


def test_create_agent_validation_errors(client: TestClient) -> None:
    blank_name = client.post(
        "/agents",
        json={"name": "   ", "system_prompt": "Valid prompt"},
    )
    assert blank_name.status_code == 422

    blank_prompt = client.post(
        "/agents",
        json={"name": "valid", "system_prompt": "   "},
    )
    assert blank_prompt.status_code == 422

    blank_tool = client.post(
        "/agents",
        json={
            "name": "valid",
            "system_prompt": "Valid prompt",
            "allowed_tools": ["ok", "  "],
        },
    )
    assert blank_tool.status_code == 422

    negative_budget = client.post(
        "/agents",
        json={
            "name": "valid",
            "system_prompt": "Valid prompt",
            "budget": {"max_steps": 0, "max_tokens": 100, "max_cost_usd": -1},
        },
    )
    assert negative_budget.status_code == 422

"""Tests for AgentDefinition, Run, and Step ORM models and constraints."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from durableagent.models import (
    AgentDefinition,
    Run,
    RunStatus,
    Step,
    StepStatus,
    StepType,
)


def _create_agent(db_session: Session, name: str = "test-agent") -> AgentDefinition:
    agent = AgentDefinition(
        name=name,
        system_prompt="You are a helpful agent.",
        allowed_tools=["search"],
    )
    db_session.add(agent)
    db_session.commit()
    db_session.refresh(agent)
    return agent


def _create_run(db_session: Session, agent: AgentDefinition) -> Run:
    run = Run(
        agent_definition_id=agent.id,
        input={"prompt": "Say hello"},
    )
    db_session.add(run)
    db_session.commit()
    db_session.refresh(run)
    return run


def test_model_defaults_and_step_ordering(db_session: Session) -> None:
    agent = _create_agent(db_session)
    assert agent.budget == {
        "max_steps": 20,
        "max_tokens": 100000,
        "max_cost_usd": 1.0,
        "max_wall_clock_seconds": 300.0,
    }
    assert agent.created_at is not None

    run = _create_run(db_session, agent)
    assert run.status == RunStatus.PENDING.value
    assert run.output is None
    assert run.budget_used == {
        "steps": 0,
        "tokens": 0,
        "cost_usd": 0.0,
        "elapsed_seconds": 0.0,
    }

    now = datetime.now(timezone.utc)
    step_late = Step(
        run_id=run.id,
        seq=1,
        type=StepType.TOOL.value,
        input={"tool": "search", "args": {"q": "durable agents"}},
        output={"results": []},
        status=StepStatus.COMPLETED.value,
        attempt=2,
        idempotency_key=f"{run.id}:1",
        started_at=now,
        finished_at=now,
    )
    step_early = Step(
        run_id=run.id,
        seq=0,
        type=StepType.LLM.value,
        input={"messages": [{"role": "user", "content": "hi"}]},
        output={"content": "calling search"},
        status=StepStatus.COMPLETED.value,
        attempt=1,
        idempotency_key=f"{run.id}:0",
        started_at=now,
        finished_at=now,
    )
    db_session.add_all([step_late, step_early])
    db_session.commit()

    db_session.refresh(run)
    assert [step.seq for step in run.steps] == [0, 1]
    assert run.steps[0].type == "llm"
    assert run.steps[1].type == "tool"
    assert run.steps[1].attempt == 2


def test_step_unique_seq_and_idempotency_key_per_run(db_session: Session) -> None:
    agent = _create_agent(db_session)
    run_a = _create_run(db_session, agent)
    run_b = _create_run(db_session, agent)

    db_session.add(
        Step(
            run_id=run_a.id,
            seq=0,
            type=StepType.LLM.value,
            idempotency_key="shared-key",
        )
    )
    db_session.commit()

    # Duplicate seq in the same run must fail.
    db_session.add(
        Step(
            run_id=run_a.id,
            seq=0,
            type=StepType.TOOL.value,
            idempotency_key="other-key",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Duplicate idempotency_key in the same run must fail.
    db_session.add(
        Step(
            run_id=run_a.id,
            seq=1,
            type=StepType.TOOL.value,
            idempotency_key="shared-key",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Same idempotency_key in a different run is allowed.
    db_session.add(
        Step(
            run_id=run_b.id,
            seq=0,
            type=StepType.LLM.value,
            idempotency_key="shared-key",
        )
    )
    db_session.commit()


@pytest.mark.parametrize(
    "step_kwargs",
    [
        {"seq": 0, "type": "invalid", "status": "pending", "attempt": 1},
        {"seq": 0, "type": "llm", "status": "invalid", "attempt": 1},
        {"seq": -1, "type": "llm", "status": "pending", "attempt": 1},
        {"seq": 0, "type": "llm", "status": "pending", "attempt": 0},
    ],
)
def test_step_check_constraints(
    db_session: Session,
    step_kwargs: dict[str, object],
) -> None:
    agent = _create_agent(db_session)
    run = _create_run(db_session, agent)

    db_session.add(
        Step(
            run_id=run.id,
            idempotency_key="check-key",
            **step_kwargs,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_run_status_check_constraint(db_session: Session) -> None:
    agent = _create_agent(db_session)
    db_session.add(
        Run(
            agent_definition_id=agent.id,
            status="bogus",
            input={"prompt": "test"},
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_foreign_key_restrict_and_cascade(db_session: Session) -> None:
    agent = _create_agent(db_session)
    run = _create_run(db_session, agent)
    step = Step(
        run_id=run.id,
        seq=0,
        type=StepType.LLM.value,
        idempotency_key="cascade-key",
    )
    db_session.add(step)
    db_session.commit()

    # AgentDefinition cannot be deleted while runs reference it.
    db_session.delete(agent)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Deleting a Run cascades to its Steps.
    persisted_run = db_session.get(Run, run.id)
    assert persisted_run is not None
    step_id = step.id
    db_session.delete(persisted_run)
    db_session.commit()

    assert db_session.get(Step, step_id) is None

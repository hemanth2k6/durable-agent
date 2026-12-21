"""Endpoints for starting and inspecting agent runs."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from durableagent.config import get_settings
from durableagent.db import get_db
from durableagent.llm import LLMGatewayClient, get_llm_client
from durableagent.models import (
    TERMINAL_RUN_STATUSES,
    AgentDefinition,
    ApprovalStatus,
    Run,
    RunStatus,
    Step,
    StepStatus,
    default_budget_used,
)
from durableagent.runner import AgentRunner, LeaseLostError, RunNotFoundError, RunStateError
from durableagent.schemas import ApprovalDecision, RunCreate, RunRead, RunSummaryRead
from durableagent.tools import ToolRegistry, get_tool_registry
from durableagent.worker import claim_run_by_id

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunRead, status_code=status.HTTP_201_CREATED)
def start_run(
    payload: RunCreate,
    db: Session = Depends(get_db),
) -> Run:
    """Create a pending run for an existing agent definition."""
    agent = db.get(AgentDefinition, payload.agent_definition_id)
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent definition {payload.agent_definition_id} not found",
        )

    run = Run(
        agent_definition_id=agent.id,
        status=RunStatus.PENDING.value,
        input=payload.input,
        budget_used=default_budget_used(),
    )
    db.add(run)
    db.commit()

    stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run.id)
    return db.scalars(stmt).one()


@router.get("", response_model=list[RunSummaryRead])
def list_runs(
    agent_definition_id: uuid.UUID | None = Query(default=None),
    run_status: RunStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[Run]:
    """List runs with optional filtering by agent definition or status."""
    stmt = select(Run)
    if agent_definition_id is not None:
        stmt = stmt.where(Run.agent_definition_id == agent_definition_id)
    if run_status is not None:
        stmt = stmt.where(Run.status == run_status.value)

    stmt = (
        stmt.order_by(Run.created_at.desc(), Run.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())


@router.get("/{run_id}", response_model=RunRead)
def get_run(
    run_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> Run:
    """Fetch a run and its ordered execution steps."""
    stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
    run = db.scalars(stmt).first()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run {run_id} not found",
        )
    return run


@router.post("/{run_id}/execute", response_model=RunRead)
def execute_run(
    run_id: uuid.UUID,
    db: Session = Depends(get_db),
    llm_client: LLMGatewayClient = Depends(get_llm_client),
    registry: ToolRegistry = Depends(get_tool_registry),
) -> Run:
    """Claim and execute a pending run synchronously using a row-level lease."""
    settings = get_settings()
    lease_owner = f"api-{uuid.uuid4().hex[:8]}"
    try:
        claimed = claim_run_by_id(
            db,
            run_id,
            lease_owner,
            lease_seconds=settings.worker_lease_seconds,
        )
        if claimed is None:
            raise RunNotFoundError(f"Run {run_id} not found")
        runner = AgentRunner(db=db, llm_client=llm_client, registry=registry)
        return runner.execute_run(run_id, lease_owner=lease_owner)
    except RunNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (RunStateError, LeaseLostError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _reload_run(db: Session, run_id: uuid.UUID) -> Run:
    stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
    return db.scalars(stmt).one()


def _get_waiting_step(db: Session, run_id: uuid.UUID) -> Step | None:
    stmt = (
        select(Step)
        .where(
            Step.run_id == run_id,
            Step.status == StepStatus.WAITING_APPROVAL.value,
            Step.approval_status == ApprovalStatus.PENDING.value,
        )
        .order_by(Step.seq.asc())
        .with_for_update()
    )
    return db.scalars(stmt).first()


@router.post("/{run_id}/approve", response_model=RunRead)
def approve_run(
    run_id: uuid.UUID,
    payload: ApprovalDecision | None = None,
    db: Session = Depends(get_db),
) -> Run:
    """Approve a paused tool call and enqueue the run for worker resumption."""
    decision = payload or ApprovalDecision()
    run = db.scalars(select(Run).where(Run.id == run_id).with_for_update()).first()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run {run_id} not found",
        )
    if run.status != RunStatus.WAITING_APPROVAL.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} is in status '{run.status}', not 'waiting_approval'",
        )
    if run.cancel_requested:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} has cancellation requested",
        )

    waiting_step = _get_waiting_step(db, run_id)
    if waiting_step is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} has no step awaiting approval",
        )

    now = _utcnow()
    waiting_step.approval_status = ApprovalStatus.APPROVED.value
    waiting_step.approved_by = decision.actor
    waiting_step.approval_note = decision.note
    waiting_step.approved_at = now
    waiting_step.status = StepStatus.PENDING.value

    run.status = RunStatus.PENDING.value
    run.next_attempt_at = None
    run.updated_at = now
    db.commit()
    return _reload_run(db, run_id)


@router.post("/{run_id}/reject", response_model=RunRead)
def reject_run(
    run_id: uuid.UUID,
    payload: ApprovalDecision | None = None,
    db: Session = Depends(get_db),
) -> Run:
    """Reject a paused tool call and enqueue the run to feed the rejection to the LLM."""
    decision = payload or ApprovalDecision()
    run = db.scalars(select(Run).where(Run.id == run_id).with_for_update()).first()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run {run_id} not found",
        )
    if run.status != RunStatus.WAITING_APPROVAL.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} is in status '{run.status}', not 'waiting_approval'",
        )

    waiting_step = _get_waiting_step(db, run_id)
    if waiting_step is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} has no step awaiting approval",
        )

    now = _utcnow()
    tool_name = (waiting_step.input or {}).get("name", "unknown")
    reason = f"Tool '{tool_name}' rejected by human"
    if decision.note:
        reason = f"{reason}: {decision.note}"

    waiting_step.approval_status = ApprovalStatus.REJECTED.value
    waiting_step.approved_by = decision.actor
    waiting_step.approval_note = decision.note
    waiting_step.approved_at = now
    waiting_step.status = StepStatus.REJECTED.value
    waiting_step.last_error = reason
    waiting_step.output = {
        "error": reason,
        "error_type": "ToolRejectedError",
        "rejected": True,
        "approved_by": decision.actor,
        "note": decision.note,
    }
    waiting_step.finished_at = now

    run.status = RunStatus.PENDING.value
    run.next_attempt_at = None
    run.updated_at = now
    db.commit()
    return _reload_run(db, run_id)


@router.post("/{run_id}/cancel", response_model=RunRead)
def cancel_run(
    run_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> Run:
    """Cancel a run immediately if idle/paused/expired, or flag it for cooperative stop."""
    run = db.scalars(select(Run).where(Run.id == run_id).with_for_update()).first()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run {run_id} not found",
        )
    if run.status in TERMINAL_RUN_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} is already in terminal status '{run.status}'",
        )

    now = _utcnow()
    run.cancel_requested = True
    run.updated_at = now

    lease_expires = _as_utc(run.lease_expires_at)
    can_cancel_immediately = run.status in {
        RunStatus.PENDING.value,
        RunStatus.WAITING_APPROVAL.value,
    } or (
        run.status == RunStatus.RUNNING.value
        and (lease_expires is None or lease_expires < now)
    )

    if can_cancel_immediately:
        waiting_step = _get_waiting_step(db, run_id)
        if waiting_step is not None:
            waiting_step.status = StepStatus.SKIPPED.value
            waiting_step.last_error = "Run cancelled"
            waiting_step.finished_at = now

        run.status = RunStatus.CANCELLED.value
        run.error = "Run cancelled"
        run.finished_at = now
        run.lease_owner = None
        run.lease_expires_at = None
        run.next_attempt_at = None

    db.commit()
    return _reload_run(db, run_id)

"""Endpoints for starting and inspecting agent runs."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from durableagent.config import get_settings
from durableagent.db import get_db
from durableagent.llm import LLMGatewayClient, get_llm_client
from durableagent.models import AgentDefinition, Run, RunStatus, default_budget_used
from durableagent.runner import AgentRunner, LeaseLostError, RunNotFoundError, RunStateError
from durableagent.schemas import RunCreate, RunRead, RunSummaryRead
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

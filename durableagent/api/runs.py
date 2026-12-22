"""Endpoints for starting, inspecting, streaming, approving, cancelling, and replaying runs."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from durableagent.config import get_settings
from durableagent.db import get_db, get_session_factory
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
from durableagent.replay import replay_run
from durableagent.runner import AgentRunner, LeaseLostError, RunNotFoundError, RunStateError
from durableagent.schemas import (
    ApprovalDecision,
    ReplayRead,
    ReplayRequest,
    RunCreate,
    RunRead,
    RunSummaryRead,
    StepDiffRead,
    StepRead,
)
from durableagent.tools import ToolRegistry, get_tool_registry
from durableagent.worker import claim_run_by_id

router = APIRouter(prefix="/runs", tags=["runs"])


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


@router.post(
    "",
    response_model=RunRead,
    status_code=status.HTTP_201_CREATED,
)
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
    return _reload_run(db, run.id)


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


@router.post(
    "/{run_id}/replay",
    response_model=ReplayRead,
    status_code=status.HTTP_201_CREATED,
)
def replay_run_endpoint(
    run_id: uuid.UUID,
    payload: ReplayRequest | None = None,
    db: Session = Depends(get_db),
    registry: ToolRegistry = Depends(get_tool_registry),
) -> ReplayRead:
    """Deterministically replay a terminal run from its recorded LLM outputs."""
    options = payload or ReplayRequest()
    try:
        outcome = replay_run(
            db,
            run_id,
            registry=registry,
            execute_readonly_tools=options.execute_readonly_tools,
        )
    except RunNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except RunStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return ReplayRead(
        source_run_id=outcome.source_run.id,
        replay_run=RunRead.model_validate(outcome.replay_run),
        matched_status=outcome.matched_status,
        matched_output=outcome.matched_output,
        step_diffs=[
            StepDiffRead(
                seq=d.seq,
                field=d.field,
                source_value=d.source_value,
                replay_value=d.replay_value,
            )
            for d in outcome.step_diffs
        ],
    )


def _format_sse(event_id: int, event_name: str, payload: dict) -> str:
    return f"id: {event_id}\nevent: {event_name}\ndata: {json.dumps(payload, default=str)}\n\n"


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: uuid.UUID,
    poll_interval_seconds: float = Query(default=0.25, gt=0.0, le=5.0),
    follow: bool = Query(default=True),
    max_events: int | None = Query(default=None, ge=1),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> StreamingResponse:
    """Stream run status and step updates over Server-Sent Events (SSE)."""
    with session_factory() as initial_session:
        exists = initial_session.get(Run, run_id)
        if exists is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run {run_id} not found",
            )

    async def event_stream():
        event_id = 0
        last_run_sig: tuple | None = None
        last_step_sigs: dict[str, tuple] = {}

        while True:
            with session_factory() as poll_session:
                poll_session.expire_all()
                stmt = select(Run).options(selectinload(Run.steps)).where(Run.id == run_id)
                run = poll_session.scalars(stmt).first()
                if run is None:
                    return
                run_sig = (
                    run.status,
                    run.cancel_requested,
                    run.error,
                    run.lease_owner,
                    run.trace_id,
                    json.dumps(run.budget_used, sort_keys=True, default=str),
                )
                run_payload = {
                    "run_id": str(run.id),
                    "status": run.status,
                    "budget_used": run.budget_used,
                    "error": run.error,
                    "dead_letter_reason": run.dead_letter_reason,
                    "cancel_requested": run.cancel_requested,
                    "lease_owner": run.lease_owner,
                    "trace_id": run.trace_id,
                    "output": run.output,
                    "timestamp": _utcnow().isoformat(),
                }
                step_payloads = []
                for step in run.steps:
                    serialized = StepRead.model_validate(step).model_dump(mode="json")
                    step_sig = (
                        step.status,
                        step.attempt,
                        step.approval_status,
                        step.finished_at.isoformat() if step.finished_at else None,
                        step.span_id,
                    )
                    step_payloads.append((str(step.id), step_sig, serialized))
                is_terminal = run.status in TERMINAL_RUN_STATUSES

            if run_sig != last_run_sig:
                event_id += 1
                last_run_sig = run_sig
                yield _format_sse(event_id, "run.status", run_payload)
                if max_events is not None and event_id >= max_events:
                    return

            for step_id, step_sig, serialized in step_payloads:
                if last_step_sigs.get(step_id) != step_sig:
                    event_id += 1
                    last_step_sigs[step_id] = step_sig
                    yield _format_sse(event_id, "step.updated", serialized)
                    if max_events is not None and event_id >= max_events:
                        return

            if is_terminal:
                event_id += 1
                yield _format_sse(event_id, "run.done", run_payload)
                return

            if not follow:
                return

            await asyncio.sleep(poll_interval_seconds)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

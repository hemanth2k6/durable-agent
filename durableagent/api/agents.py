"""Endpoints for managing agent definitions."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from durableagent.db import get_db
from durableagent.models import AgentDefinition
from durableagent.schemas import AgentDefinitionCreate, AgentDefinitionRead

router = APIRouter(prefix="/agents", tags=["agents"])


@router.post(
    "",
    response_model=AgentDefinitionRead,
    status_code=status.HTTP_201_CREATED,
)
def create_agent_definition(
    payload: AgentDefinitionCreate,
    db: Session = Depends(get_db),
) -> AgentDefinition:
    """Create and persist a new agent definition."""
    agent = AgentDefinition(
        name=payload.name,
        description=payload.description,
        system_prompt=payload.system_prompt,
        allowed_tools=payload.allowed_tools,
        budget=payload.budget.model_dump(),
        model=payload.model,
    )
    db.add(agent)
    db.commit()
    db.refresh(agent)
    return agent


@router.get("", response_model=list[AgentDefinitionRead])
def list_agent_definitions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[AgentDefinition]:
    """List agent definitions ordered newest first."""
    stmt = (
        select(AgentDefinition)
        .order_by(AgentDefinition.created_at.desc(), AgentDefinition.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())


@router.get("/{agent_id}", response_model=AgentDefinitionRead)
def get_agent_definition(
    agent_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> AgentDefinition:
    """Fetch a single agent definition by ID."""
    agent = db.get(AgentDefinition, agent_id)
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent definition {agent_id} not found",
        )
    return agent

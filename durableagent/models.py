"""ORM models for AgentDefinition, Run, and Step."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from durableagent.db import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")


class RunStatus(StrEnum):
    """Lifecycle states for an agent run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepType(StrEnum):
    """Execution step kinds recorded within a run."""

    LLM = "llm"
    TOOL = "tool"


class StepStatus(StrEnum):
    """Lifecycle states for an individual run step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ToolEffectStatus(StrEnum):
    """Lifecycle states for a recorded side-effecting tool idempotency entry."""

    CLAIMED = "claimed"
    COMPLETED = "completed"
    FAILED = "failed"


def default_budget() -> dict[str, Any]:
    """Return default budget limits for a new agent definition."""
    return {
        "max_steps": 20,
        "max_tokens": 100000,
        "max_cost_usd": 1.0,
    }


def default_budget_used() -> dict[str, Any]:
    """Return zeroed budget usage for a new run."""
    return {
        "steps": 0,
        "tokens": 0,
        "cost_usd": 0.0,
    }


class AgentDefinition(Base):
    """Reusable configuration defining an agent's behavior, tools, and budget."""

    __tablename__ = "agent_definitions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    allowed_tools: Mapped[list[str]] = mapped_column(
        JSONType, nullable=False, default=list
    )
    budget: Mapped[dict[str, Any]] = mapped_column(
        JSONType, nullable=False, default=default_budget
    )
    model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    runs: Mapped[list[Run]] = relationship(back_populates="agent_definition")


class Run(Base):
    """A single execution instance of an AgentDefinition."""

    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
            name="status",
        ),
        Index("ix_runs_status_lease_expires_at", "status", "lease_expires_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    agent_definition_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("agent_definitions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=RunStatus.PENDING.value, index=True
    )
    input: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    budget_used: Mapped[dict[str, Any]] = mapped_column(
        JSONType, nullable=False, default=default_budget_used
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    lease_owner: Mapped[str | None] = mapped_column(
        String(255), nullable=True, index=True
    )
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    agent_definition: Mapped[AgentDefinition] = relationship(back_populates="runs")
    steps: Mapped[list[Step]] = relationship(
        back_populates="run",
        order_by="Step.seq",
        cascade="all, delete-orphan",
    )


class Step(Base):
    """Durable log entry for an LLM call or tool invocation inside a Run."""

    __tablename__ = "steps"
    __table_args__ = (
        CheckConstraint("type IN ('llm', 'tool')", name="type"),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'skipped')",
            name="status",
        ),
        CheckConstraint("seq >= 0", name="seq_non_negative"),
        CheckConstraint("attempt >= 1", name="attempt_positive"),
        UniqueConstraint("run_id", "seq", name="uq_steps_run_seq"),
        UniqueConstraint(
            "run_id", "idempotency_key", name="uq_steps_run_idempotency_key"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    type: Mapped[str] = mapped_column(String(16), nullable=False)
    input: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=StepStatus.PENDING.value, index=True
    )
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    run: Mapped[Run] = relationship(back_populates="steps")


class ToolEffect(Base):
    """Idempotency ledger guaranteeing side-effecting tools never execute twice."""

    __tablename__ = "tool_effects"
    __table_args__ = (
        CheckConstraint(
            "status IN ('claimed', 'completed', 'failed')",
            name="status",
        ),
    )

    idempotency_key: Mapped[str] = mapped_column(String(255), primary_key=True)
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    step_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("steps.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ToolEffectStatus.CLAIMED.value
    )
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

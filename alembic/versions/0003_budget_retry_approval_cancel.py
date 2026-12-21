"""Add budget, retry/dead-letter, approval, and cancellation fields.

Revision ID: 0003_budget_retry_approval
Revises: 0002_leases_and_effects
Create Date: 2026-12-21 12:40:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_budget_retry_approval"
down_revision: str | None = "0002_leases_and_effects"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("dead_letter_reason", sa.Text(), nullable=True))
    op.add_column(
        "runs",
        sa.Column(
            "cancel_requested",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.add_column(
        "runs",
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        op.f("ix_runs_next_attempt_at"),
        "runs",
        ["next_attempt_at"],
        unique=False,
    )
    op.drop_constraint(op.f("ck_runs_status"), "runs", type_="check")
    op.create_check_constraint(
        op.f("ck_runs_status"),
        "runs",
        "status IN ('pending', 'running', 'waiting_approval', 'completed', "
        "'failed', 'cancelled', 'budget_exceeded', 'dead_letter')",
    )

    op.add_column("steps", sa.Column("approval_status", sa.String(length=32), nullable=True))
    op.add_column("steps", sa.Column("approved_by", sa.String(length=255), nullable=True))
    op.add_column("steps", sa.Column("approval_note", sa.Text(), nullable=True))
    op.add_column(
        "steps",
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "steps",
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column("steps", sa.Column("last_error", sa.Text(), nullable=True))
    op.drop_constraint(op.f("ck_steps_status"), "steps", type_="check")
    op.create_check_constraint(
        op.f("ck_steps_status"),
        "steps",
        "status IN ('pending', 'running', 'waiting_approval', 'completed', "
        "'failed', 'rejected', 'dead_letter', 'skipped')",
    )
    op.create_check_constraint(
        op.f("ck_steps_approval_status"),
        "steps",
        "approval_status IS NULL OR approval_status IN ('pending', 'approved', 'rejected')",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_steps_approval_status"), "steps", type_="check")
    op.drop_constraint(op.f("ck_steps_status"), "steps", type_="check")
    op.create_check_constraint(
        op.f("ck_steps_status"),
        "steps",
        "status IN ('pending', 'running', 'completed', 'failed', 'skipped')",
    )
    op.drop_column("steps", "last_error")
    op.drop_column("steps", "next_retry_at")
    op.drop_column("steps", "approved_at")
    op.drop_column("steps", "approval_note")
    op.drop_column("steps", "approved_by")
    op.drop_column("steps", "approval_status")

    op.drop_constraint(op.f("ck_runs_status"), "runs", type_="check")
    op.create_check_constraint(
        op.f("ck_runs_status"),
        "runs",
        "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
    )
    op.drop_index(op.f("ix_runs_next_attempt_at"), table_name="runs")
    op.drop_column("runs", "next_attempt_at")
    op.drop_column("runs", "cancel_requested")
    op.drop_column("runs", "dead_letter_reason")

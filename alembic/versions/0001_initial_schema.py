"""Create model_runs and inspections tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-27
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "model_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("backbone_name", sa.String(length=64), nullable=True),
        sa.Column("backbone_weights", sa.String(length=64), nullable=True),
        sa.Column("bank_sha256", sa.String(length=64), nullable=True),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("comparison_rule", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("model_version", "category", name="uq_model_runs_version_category"),
    )
    op.create_index("ix_model_runs_category", "model_runs", ["category"], unique=False)

    op.create_table(
        "inspections",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_run_id", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("flagged", sa.Boolean(), nullable=False),
        sa.Column("comparison_rule", sa.String(length=64), nullable=False),
        sa.Column("image_height", sa.Integer(), nullable=False),
        sa.Column("image_width", sa.Integer(), nullable=False),
        sa.Column("patch_grid_h", sa.Integer(), nullable=False),
        sa.Column("patch_grid_w", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["model_run_id"], ["model_runs.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_inspections_model_run_id", "inspections", ["model_run_id"], unique=False)
    op.create_index("ix_inspections_model_version", "inspections", ["model_version"], unique=False)
    op.create_index("ix_inspections_category", "inspections", ["category"], unique=False)
    op.create_index("ix_inspections_flagged", "inspections", ["flagged"], unique=False)
    op.create_index("ix_inspections_created_at", "inspections", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_inspections_created_at", table_name="inspections")
    op.drop_index("ix_inspections_flagged", table_name="inspections")
    op.drop_index("ix_inspections_category", table_name="inspections")
    op.drop_index("ix_inspections_model_version", table_name="inspections")
    op.drop_index("ix_inspections_model_run_id", table_name="inspections")
    op.drop_table("inspections")

    op.drop_index("ix_model_runs_category", table_name="model_runs")
    op.drop_table("model_runs")

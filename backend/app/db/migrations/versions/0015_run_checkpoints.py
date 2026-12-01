"""Persist resumable Harness state alongside ordered run events."""

from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE agent_runs
            ADD COLUMN state_snapshot jsonb,
            ADD COLUMN resume_count smallint NOT NULL DEFAULT 0,
            ADD COLUMN resumed_from_seq integer
    """)


def downgrade() -> None:
    op.execute("ALTER TABLE agent_runs DROP COLUMN resumed_from_seq, DROP COLUMN resume_count, DROP COLUMN state_snapshot")

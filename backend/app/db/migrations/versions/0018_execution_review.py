"""Support review of runtime signals without copying private questions."""

from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN comparison_input bytea, ADD COLUMN comparison_output bytea")
    op.execute("""
        CREATE INDEX messages_comparison_input ON messages (comparison_input, id DESC)
        WHERE comparison_input IS NOT NULL
    """)
    op.execute("CREATE INDEX agent_runs_tenant_recent ON agent_runs (tenant_id, id DESC)")
    op.execute("""
        CREATE TABLE execution_reviews (
            run_id bigint PRIMARY KEY REFERENCES agent_runs(id) ON DELETE CASCADE,
            reviewed_by bigint REFERENCES users(id) ON DELETE SET NULL,
            reviewed_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def downgrade() -> None:
    op.drop_table("execution_reviews")
    op.drop_index("agent_runs_tenant_recent")
    op.drop_index("messages_comparison_input")
    op.execute("ALTER TABLE messages DROP COLUMN comparison_output, DROP COLUMN comparison_input")

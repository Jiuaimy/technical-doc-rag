"""Accept reviewed execution incidents as evaluation case sources."""

from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE eval_cases ALTER COLUMN source_message_id DROP NOT NULL,
            ADD COLUMN source_run_id bigint UNIQUE REFERENCES execution_reviews(run_id) ON DELETE CASCADE,
            ADD CONSTRAINT eval_case_single_source CHECK ((source_message_id IS NULL) <> (source_run_id IS NULL))
    """)
    op.execute("""
        CREATE VIEW eval_case_validity AS
        SELECT c.id,
            CASE WHEN c.source_run_id IS NOT NULL THEN r.tenant_id IS NOT NULL
                 ELSE coalesce(f.revision = c.source_revision AND f.quality IS NOT NULL AND fr.tenant_id = c.tenant_id, false)
            END AS source_current
        FROM eval_cases AS c
        LEFT JOIN feedback AS f ON f.message_id = c.source_message_id
        LEFT JOIN messages AS m ON m.id = f.message_id
        LEFT JOIN agent_runs AS fr ON fr.id = m.run_id
        LEFT JOIN agent_runs AS r ON r.id = c.source_run_id AND r.tenant_id = c.tenant_id
    """)


def downgrade() -> None:
    op.execute("DROP VIEW eval_case_validity")
    op.execute("DELETE FROM eval_cases WHERE source_run_id IS NOT NULL")
    op.execute("""
        ALTER TABLE eval_cases DROP CONSTRAINT eval_case_single_source, DROP COLUMN source_run_id,
            ALTER COLUMN source_message_id SET NOT NULL
    """)

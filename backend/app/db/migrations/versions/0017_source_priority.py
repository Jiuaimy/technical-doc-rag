"""Store document authority and retain changes and resolved conflicts."""

from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE documents ADD COLUMN source_priority smallint NOT NULL DEFAULT 0 CHECK (source_priority BETWEEN 0 AND 2)
    """)
    op.execute("""
        CREATE TABLE source_priority_changes (
            document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            lifecycle_version integer NOT NULL,
            previous_priority smallint NOT NULL,
            source_priority smallint NOT NULL,
            changed_by bigint REFERENCES users(id) ON DELETE SET NULL,
            changed_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (document_id, lifecycle_version)
        )
    """)
    op.execute("ALTER TABLE messages ADD COLUMN source_resolution jsonb")


def downgrade() -> None:
    op.drop_column("messages", "source_resolution")
    op.drop_table("source_priority_changes")
    op.drop_column("documents", "source_priority")

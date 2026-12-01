"""Group revisions explicitly and require distinct effective dates within a series."""

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE documents ADD COLUMN series_key text,
            ADD CONSTRAINT document_series_metadata CHECK (series_key IS NULL OR (
                series_key ~ '^[a-z0-9][a-z0-9-]{0,49}$' AND version IS NOT NULL AND effective_at IS NOT NULL
            )),
            ADD CONSTRAINT document_series_effective_date UNIQUE (tenant_id, dedupe_scope, series_key, effective_at)
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE documents DROP CONSTRAINT document_series_effective_date,
            DROP CONSTRAINT document_series_metadata, DROP COLUMN series_key
    """)

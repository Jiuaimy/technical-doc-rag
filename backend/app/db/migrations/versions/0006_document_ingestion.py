"""Add document lifecycle metadata and durable ingestion jobs."""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE documents
            ADD COLUMN source_name text,
            ADD COLUMN dedupe_scope text NOT NULL DEFAULT 'legacy',
            ADD COLUMN source_type text NOT NULL DEFAULT 'upload',
            ADD COLUMN version text,
            ADD COLUMN initial_classification text NOT NULL DEFAULT 'internal'
                CHECK (initial_classification IN ('public', 'internal', 'confidential', 'restricted')),
            ADD COLUMN effective_at date,
            ADD COLUMN expire_at date,
            ADD COLUMN status text NOT NULL DEFAULT 'active' CHECK (status IN ('draft', 'active', 'archived', 'abolished')),
            ADD COLUMN lifecycle_version integer NOT NULL DEFAULT 1,
            ADD COLUMN created_by bigint REFERENCES users(id),
            ADD CONSTRAINT document_dates_order CHECK (expire_at IS NULL OR effective_at IS NULL OR expire_at > effective_at)
    """)
    op.execute("""
        ALTER TABLE documents DROP CONSTRAINT documents_tenant_id_content_hash_key,
            ADD CONSTRAINT document_fingerprint_scope UNIQUE (tenant_id, dedupe_scope, content_hash)
    """)
    op.execute("""
        CREATE TABLE ingest_jobs (
            id uuid PRIMARY KEY,
            document_id bigint UNIQUE NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            source_bytes bytea NOT NULL CHECK (octet_length(source_bytes) BETWEEN 1 AND 2097152),
            status text NOT NULL CHECK (status IN ('queued','processing','ready','failed')),
            attempts integer NOT NULL DEFAULT 0,
            lease_token uuid,
            lease_until timestamptz,
            available_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            error_code text
        )
    """)
    op.execute("CREATE INDEX ON ingest_jobs (status, available_at) WHERE status IN ('queued', 'processing')")


def downgrade() -> None:
    op.drop_table("ingest_jobs")
    op.execute("""
        ALTER TABLE documents DROP CONSTRAINT document_fingerprint_scope,
            ADD CONSTRAINT documents_tenant_id_content_hash_key UNIQUE (tenant_id, content_hash)
    """)
    op.execute("""
        ALTER TABLE documents DROP CONSTRAINT document_dates_order,
            DROP COLUMN created_by, DROP COLUMN lifecycle_version, DROP COLUMN status,
            DROP COLUMN expire_at, DROP COLUMN effective_at, DROP COLUMN initial_classification,
            DROP COLUMN version, DROP COLUMN source_type, DROP COLUMN dedupe_scope, DROP COLUMN source_name
    """)

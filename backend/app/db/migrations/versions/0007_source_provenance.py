"""Attach publication URLs to documents and page numbers to chunks."""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE documents ADD COLUMN source_uri text")
    op.execute("ALTER TABLE chunks ADD COLUMN page integer CHECK (page > 0)")


def downgrade() -> None:
    op.drop_column("chunks", "page")
    op.drop_column("documents", "source_uri")

"""Store 512-dimensional BGE embeddings on chunks."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("ALTER TABLE chunks ADD COLUMN embedding vector(512)")


def downgrade() -> None:
    op.drop_column("chunks", "embedding")

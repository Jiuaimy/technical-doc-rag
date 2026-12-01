from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query

MIN_VECTOR_SIMILARITY = 0.42
VECTOR_SCORED = """
    vector_scored AS (
        SELECT c.id AS chunk_id, c.document_id, c.ordinal, c.heading_path, c.content, c.page, c.source_uri, c.classification,
            1 - (c.embedding <=> CAST(:embedding AS vector)) AS score
        FROM visible_chunks AS c
        WHERE c.embedding IS NOT NULL
            AND (CAST(:classification AS text) IS NULL OR c.classification = :classification)
    )
"""
VECTOR_ORDER = "score DESC, chunk_id"
VECTOR_TOP = f"SELECT * FROM vector_scored WHERE score >= :minimum_similarity ORDER BY {VECTOR_ORDER} LIMIT :limit"


async def search_vectors(
    connection: AsyncConnection, embedding: str, tenant_id: int, limit: int = 3, *, user_id: int | None = None,
    classification: str | None = None,
) -> Sequence[RowMapping]:
    result = await connection.execute(
        visible_query(f"WITH {VISIBLE_CHUNKS}, {VECTOR_SCORED} {VECTOR_TOP}"),
        {"embedding": embedding, "tenant_id": tenant_id, "minimum_similarity": MIN_VECTOR_SIMILARITY, "limit": limit,
         "user_id": user_id, "classification": classification},
    )
    return result.mappings().all()

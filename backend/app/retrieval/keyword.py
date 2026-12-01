from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query

# shortcut: score all tenant chunks until corpus size warrants an indexed candidate filter.
KEYWORD_MATCHES = """
    keyword_matches AS (
        SELECT c.id AS chunk_id, c.document_id, c.ordinal, c.heading_path, c.content, c.page, c.source_uri, c.classification,
            word_similarity(:query, array_to_string(c.heading_path, ' ')) AS heading_score,
            word_similarity(:query, c.content) AS body_score
        FROM visible_chunks AS c
        WHERE CAST(:classification AS text) IS NULL OR c.classification = :classification
    ), keyword_scored AS (
        SELECT *, greatest(heading_score, body_score) AS score FROM keyword_matches
    )
"""
KEYWORD_ORDER = "score DESC, body_score DESC, document_id, ordinal"
KEYWORD_TOP = f"SELECT * FROM keyword_scored WHERE score >= 0.3 ORDER BY {KEYWORD_ORDER} LIMIT :limit"


async def search_chunks(
    connection: AsyncConnection, query: str, tenant_id: int, limit: int = 3, *, user_id: int | None = None,
    classification: str | None = None,
) -> Sequence[RowMapping]:
    result = await connection.execute(
        visible_query(f"WITH {VISIBLE_CHUNKS}, {KEYWORD_MATCHES} {KEYWORD_TOP}"),
        {"query": query, "tenant_id": tenant_id, "limit": limit, "user_id": user_id, "classification": classification},
    )
    return result.mappings().all()

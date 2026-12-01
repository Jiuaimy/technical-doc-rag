from typing import Any, Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from .bm25 import BM25_SCORING, BM25_TOP
from .keyword import KEYWORD_MATCHES, KEYWORD_ORDER, KEYWORD_TOP
from .vector import MIN_VECTOR_SIMILARITY, VECTOR_ORDER, VECTOR_SCORED, VECTOR_TOP

HIT_FIELDS = "chunk_id, document_id, ordinal, heading_path, content, page, source_uri, classification, score"
LexicalMode = Literal["trigram", "bm25"]


async def search_channels(
    connection: AsyncConnection, query: str, embedding: str, tenant_id: int, limit: int, *,
    user_id: int, classification: str | None = None, lexical: LexicalMode = "trigram",
    minimum_similarity: float = MIN_VECTOR_SIMILARITY,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lexical_scoring, lexical_top, lexical_order = (
        (BM25_SCORING, BM25_TOP, "score DESC, chunk_id") if lexical == "bm25" else (KEYWORD_MATCHES, KEYWORD_TOP, KEYWORD_ORDER)
    )
    result = await connection.execute(visible_query(f"""
        WITH {VISIBLE_CHUNKS}, {lexical_scoring}, {VECTOR_SCORED},
            keyword_top AS ({lexical_top}), vector_top AS ({VECTOR_TOP})
        SELECT {HIT_FIELDS}, 'keyword' AS channel, row_number() OVER (ORDER BY {lexical_order}) AS channel_rank
        FROM keyword_top
        UNION ALL
        SELECT {HIT_FIELDS}, 'vector' AS channel, row_number() OVER (ORDER BY {VECTOR_ORDER}) AS channel_rank
        FROM vector_top
        ORDER BY channel, channel_rank
    """), {"query": query, "embedding": embedding, "tenant_id": tenant_id, "limit": limit,
           "user_id": user_id, "classification": classification, "minimum_similarity": minimum_similarity})
    keyword_hits, vector_hits = [], []
    for row in result.mappings():
        hit = {key: value for key, value in row.items() if key not in {"channel", "channel_rank"}}
        (keyword_hits if row["channel"] == "keyword" else vector_hits).append(hit)
    return keyword_hits, vector_hits

import re
from collections.abc import Iterator, Sequence
from unicodedata import normalize

from sqlalchemy import text
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query

K1 = 1.2
B = 0.75
TERMS = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]+")


def tokens(value: str) -> Iterator[str]:
    for term in TERMS.findall(normalize("NFKC", value).casefold()):
        if term.isascii() or len(term) == 1:
            yield term
        else:
            yield from (term[index:index + 2] for index in range(len(term) - 1))


BM25_SCORING = f"""
    query_terms AS MATERIALIZED (
        SELECT knowforge_lexemes(:query) AS terms
    ), scope AS MATERIALIZED (
        SELECT id, cardinality(lexical_terms) AS token_count FROM visible_chunks
        WHERE CAST(:classification AS text) IS NULL OR classification = :classification
    ), corpus AS MATERIALIZED (
        SELECT count(*) AS n, coalesce(nullif(avg(token_count), 0), 1)::double precision AS average FROM scope
    ), term_frequency AS (
        SELECT c.id, s.token_count, word.term, count(*) AS tf
        FROM chunks AS c JOIN scope AS s ON s.id = c.id CROSS JOIN query_terms AS q
        CROSS JOIN LATERAL unnest(c.lexical_terms) AS word(term)
        WHERE c.lexical_terms && q.terms AND word.term = ANY(q.terms)
        GROUP BY c.id, s.token_count, word.term
    ), document_frequency AS MATERIALIZED (
        SELECT term, count(*) AS df FROM term_frequency GROUP BY term
    ), ranked AS (
        SELECT f.id, sum(
            ln(1 + (corpus.n - d.df + 0.5) / (d.df + 0.5)) *
            f.tf * ({K1} + 1) / (f.tf + {K1} * (1 - {B} + {B} * f.token_count / corpus.average))
        ) AS score
        FROM term_frequency AS f JOIN document_frequency AS d USING (term)
        CROSS JOIN corpus
        GROUP BY f.id ORDER BY score DESC, f.id LIMIT :limit
    )
"""
BM25_TOP = """
    SELECT c.id AS chunk_id, c.document_id, c.ordinal, c.heading_path, c.content, c.page,
           c.source_uri, c.classification, r.score
    FROM ranked AS r JOIN visible_chunks AS c ON c.id = r.id ORDER BY r.score DESC, c.id
"""
BM25_QUERY = visible_query(f"WITH {VISIBLE_CHUNKS}, {BM25_SCORING} {BM25_TOP}")


async def search_bm25(
    connection: AsyncConnection, query: str, tenant_id: int, limit: int, *, user_id: int,
    classification: str | None = None,
) -> Sequence[RowMapping]:
    result = await connection.execute(BM25_QUERY, {
        "query": query, "tenant_id": tenant_id, "user_id": user_id, "limit": limit, "classification": classification,
    })
    return result.mappings().all()

import asyncio

from sqlalchemy import text

from ..db.session import create_database_engine
from .embedder import MODEL_NAME, embed_passages


async def index_missing_embeddings() -> int:
    engine = create_database_engine()
    updated = 0
    try:
        while True:
            async with engine.connect() as connection:
                candidates = await connection.execute(text("""
                    SELECT c.id, c.heading_path, c.content
                    FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
                    WHERE d.tenant_id = 1 AND c.embedding IS NULL
                    ORDER BY c.id LIMIT 32
                """))
                rows = candidates.all()
            if not rows:
                return updated

            passages = [" / ".join([*row.heading_path, row.content]) for row in rows]
            embeddings = await asyncio.to_thread(embed_passages, passages)
            async with engine.begin() as connection:
                result = await connection.execute(
                    text("""
                        UPDATE chunks AS c SET embedding = CAST(batch.embedding AS vector)
                        FROM unnest(CAST(:chunk_ids AS bigint[]), CAST(:embeddings AS text[]))
                            AS batch(id, embedding)
                        WHERE c.id = batch.id AND c.embedding IS NULL
                        RETURNING c.id
                    """),
                    {"chunk_ids": [row.id for row in rows], "embeddings": embeddings},
                )
                updated += len(result.all())
    finally:
        await engine.dispose()


if __name__ == "__main__":
    count = asyncio.run(index_missing_embeddings())
    print(f"{MODEL_NAME} | 本次补齐 {count} 个块的向量")

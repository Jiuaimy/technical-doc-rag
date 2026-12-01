import asyncio
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from statistics import mean
from typing import Any

from sqlalchemy import text

from ..db.session import create_database_engine
from ..ingestion.embedder import MODEL_NAME, embed_query
from ..retrieval.fusion import reciprocal_rank_fusion
from ..retrieval.keyword import search_chunks
from ..retrieval.service import DEMO_TENANT_ID
from ..retrieval.vector import MIN_VECTOR_SIMILARITY, search_vectors

DEMO_DIR = Path(__file__).resolve().parents[3] / "examples"
TOP_K = 5


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    recall = []
    reciprocal_ranks = []
    false_positives = []
    for row in rows:
        gold = set(row["gold_chunk_ids"])
        ranked = row["retrieved_chunk_ids"]
        if gold:
            recall.append(len(gold.intersection(ranked)) / len(gold))
            reciprocal_ranks.append(next((1 / rank for rank, hit in enumerate(ranked, 1) if hit in gold), 0))
        else:
            false_positives.append(bool(ranked))
    return {
        "recall_at_5": mean(recall),
        "hit_rate_at_5": mean(rank > 0 for rank in reciprocal_ranks),
        "mrr_at_5": mean(reciprocal_ranks),
        "unanswerable_candidate_rate": mean(false_positives),
    }


async def run_baseline() -> dict:
    cases = loads((DEMO_DIR / "ax100-retrieval-cases.json").read_text(encoding="utf-8"))
    content_hash = sha256((DEMO_DIR / "ax100-troubleshooting.md").read_bytes()).hexdigest()
    modes: dict[str, list[dict[str, Any]]] = {"keyword": [], "vector": [], "hybrid": []}
    engine = create_database_engine()
    try:
        async with engine.connect() as connection:
            rows = await connection.execute(
                text("""
                    SELECT c.ordinal, c.id, c.embedding IS NOT NULL AS has_vector
                    FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
                    WHERE d.tenant_id = :tenant_id AND d.content_hash = :content_hash AND d.dedupe_scope = 'legacy'
                """),
                {"tenant_id": DEMO_TENANT_ID, "content_hash": content_hash},
            )
            chunks = rows.all()
            gold_ids = {row.ordinal: row.id for row in chunks}
            expected = {ordinal for case in cases for ordinal in case["gold_ordinals"]}
            if not expected <= gold_ids.keys() or not all(row.has_vector for row in chunks):
                raise SystemExit("请先导入并向量化 AX-100 示例手册。")

            for case in cases:
                query = case["question"]
                gold = [gold_ids[ordinal] for ordinal in case["gold_ordinals"]]
                embedding = await asyncio.to_thread(embed_query, query)
                keyword = await search_chunks(connection, query, DEMO_TENANT_ID, TOP_K)
                vector = await search_vectors(connection, embedding, DEMO_TENANT_ID, TOP_K)
                for mode, hits in (("keyword", keyword), ("vector", vector), ("hybrid", reciprocal_rank_fusion(keyword, vector, TOP_K))):
                    modes[mode].append({
                        "question": query,
                        "question_type": case["question_type"],
                        "gold_chunk_ids": gold,
                        "retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
                    })
    finally:
        await engine.dispose()

    return {
        "dataset": "ax100-retrieval-cases.json",
        "case_count": len(cases),
        "top_k": TOP_K,
        "embedding_model": MODEL_NAME,
        "vector_threshold": MIN_VECTOR_SIMILARITY,
        "summary": {name: summarize(rows) for name, rows in modes.items()},
        "cases": modes,
    }


if __name__ == "__main__":
    print(dumps(asyncio.run(run_baseline()), ensure_ascii=False, indent=2))

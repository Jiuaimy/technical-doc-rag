import asyncio
from collections import defaultdict
from json import dumps

from sqlalchemy import text

from ..db.session import create_database_engine
from ..ingestion.embedder import MODEL_NAME, embed_query
from ..ingestion.kubernetes_corpus import REVISION
from ..retrieval.fusion import reciprocal_rank_fusion
from ..retrieval.hybrid import search_channels
from ..retrieval.reranker import MODEL_SHA256, render_passage, score_pairs
from ..retrieval.service import RERANK_DEPTH, SOURCE_CANDIDATES
from .bm25 import BM25
from .fixture import ROOT
from .public_gold import load_cases, read_snapshot, resolve_reference

TOP_K = 5
BM25_RESERVED = 4


def reserve_candidates(primary: list[int], alternate: list[int], limit: int, reserve: int) -> list[int]:
    prefix = primary[:limit - reserve]
    supplement = [key for key in alternate if key not in prefix][:reserve]
    return list(dict.fromkeys([*prefix, *supplement, *primary]))[:limit]


def summarize(rows):
    answerable = [row for row in rows if row["gold_chunk_ids"]]
    unanswerable = [row for row in rows if not row["gold_chunk_ids"]]
    summary = {}
    for mode in rows[0]["rankings"]:
        covered = [(row, bool(set(row["gold_chunk_ids"]) & set(row["rankings"][mode]["top5"]))) for row in answerable]
        summary[mode] = {
            "gold_in_reranker_pool": sum(bool(set(row["gold_chunk_ids"]) & set(row["rankings"][mode]["pool"])) for row in answerable),
            "gold_in_top5": sum(hit for _, hit in covered),
            "missing_at_top5": [row["id"] for row, hit in covered if not hit],
            "no_answer_with_candidates": sum(bool(row["rankings"][mode]["top5"]) for row in unanswerable),
        }
    return summary


async def benchmark():
    cases, digest = load_cases()
    cases = [case for case in cases if case.question_type != "cross_document"]
    rows = []
    engine = create_database_engine()
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            fixture, corpus = await read_snapshot(connection)
            sources = defaultdict(list)
            for row in fixture.chunks.values():
                sources[row["source_uri"]].append(row)
            index = BM25(fixture.chunks.values(), [case.question for case in cases])
            for case in cases:
                gold = {chunk for reference in case.gold for chunk in resolve_reference(reference, sources)["chunk_ids"]}
                vector = await asyncio.to_thread(embed_query, case.question)
                keyword, semantic = await search_channels(connection, case.question, vector, fixture.tenant_id, SOURCE_CANDIDATES,
                                                          user_id=fixture.user_ids["corpus-reader"], classification="public")
                lexical = index.search(case.question, SOURCE_CANDIDATES)
                current = [hit["chunk_id"] for hit in reciprocal_rank_fusion(keyword, semantic, RERANK_DEPTH)]
                bm25 = [hit["chunk_id"] for hit in lexical[:RERANK_DEPTH]]
                pools = {
                    "current": current, "bm25": bm25,
                    "bm25_rrf": [hit["chunk_id"] for hit in reciprocal_rank_fusion(lexical, semantic, RERANK_DEPTH)],
                    "current_plus_bm25": reserve_candidates(current, bm25, RERANK_DEPTH, BM25_RESERVED),
                }
                union = list(dict.fromkeys(key for pool in pools.values() for key in pool))
                passages = [render_passage(fixture.chunks[key]["heading_path"], fixture.chunks[key]["content"]) for key in union]
                scores = dict(zip(union, await asyncio.to_thread(score_pairs, case.question, passages), strict=True))
                rankings = {name: {"pool": pool, "top5": sorted(pool, key=lambda key: -scores[key])[:TOP_K]}
                            for name, pool in pools.items()}
                rows.append({"id": case.id, "question_type": case.question_type, "gold_chunk_ids": sorted(gold),
                             "keyword_channel": [item["chunk_id"] for item in keyword],
                             "vector_channel": [item["chunk_id"] for item in semantic],
                             "bm25_channel": [item["chunk_id"] for item in lexical], "rankings": rankings})
                print(f"{case.id} · {len(union)} reranked", flush=True)
    finally:
        await engine.dispose()
    report = {
        "dataset_sha256": digest, "corpus_sha256": fixture.digest, "corpus_revision": REVISION, "corpus": corpus,
        "embedding_model": MODEL_NAME, "reranker_sha256": MODEL_SHA256, "top_k": TOP_K, "reranker_pool_size": RERANK_DEPTH,
        "bm25_reserved": BM25_RESERVED, "answerable_cases": sum(bool(row["gold_chunk_ids"]) for row in rows),
        "unanswerable_cases": sum(not row["gold_chunk_ids"] for row in rows), "metrics": summarize(rows), "cases": rows,
    }
    output = ROOT / ".corpus" / "public-gold-retrieval.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps(report["metrics"], ensure_ascii=False))
    print(output)


if __name__ == "__main__":
    asyncio.run(benchmark())

import argparse
import asyncio
from json import dumps, loads
from math import ceil, log2
from os import environ
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from urllib.parse import quote

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ..db.session import create_database_engine
from ..ingestion.embedder import MODEL_NAME, embed_query
from ..ingestion.kubernetes_corpus import REVISION
from ..retrieval.fusion import reciprocal_rank_fusion
from ..retrieval.hybrid import search_channels
from ..retrieval.keyword import search_chunks
from ..retrieval.reranker import REVISION as RERANK_REVISION, RERANK_MODEL, apply_ranking, render_passage, score_pairs
from ..retrieval.service import retrieve_hits
from ..retrieval.vector import search_vectors

ROOT = Path(__file__).resolve().parents[3]
MAX_RANK = 10
RERANK_DEPTHS = (12, 24, 40)


async def resolve_gold(connection: AsyncConnection, tenant: int, case: dict) -> list[int]:
    gold = []
    for reference in case["gold"]:
        source = f"https://github.com/kubernetes/website/blob/{REVISION}/{quote(reference['path'])}"
        ids = (await connection.execute(text("""
            SELECT c.id FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
            WHERE d.tenant_id = :tenant AND d.source_uri = :source AND d.status = 'active'
                AND c.classification = 'public' AND strpos(c.content, :anchor) > 0
            ORDER BY c.ordinal
        """), {"tenant": tenant, "source": source, "anchor": reference["anchor"]})).scalars().all()
        if not ids:
            raise SystemExit(f"黄金片段未找到：{case['question']} · {reference['path']}")
        gold.append(ids[0])
    return gold


def metrics(rows: list[dict]) -> dict[str, float]:
    answerable = [row for row in rows if row["gold_chunk_ids"]]
    unanswerable = [row for row in rows if not row["gold_chunk_ids"]]
    result = {f"recall_at_{k}": mean(
        len(set(row["gold_chunk_ids"]).intersection(row["ranks"][:k])) / len(row["gold_chunk_ids"])
        for row in answerable
    ) for k in (3, 5, 10)}
    result["hit_at_5"] = mean(bool(set(row["gold_chunk_ids"]).intersection(row["ranks"][:5])) for row in answerable)
    result["mrr_at_10"] = mean(next((1 / index for index, hit in enumerate(row["ranks"], 1) if hit in row["gold_chunk_ids"]), 0) for row in answerable)
    result["ndcg_at_10"] = mean(
        sum(1 / log2(index + 1) for index, hit in enumerate(row["ranks"], 1) if hit in row["gold_chunk_ids"])
        / sum(1 / log2(index + 1) for index in range(1, min(MAX_RANK, len(row["gold_chunk_ids"])) + 1))
        for row in answerable
    )
    result["unanswerable_candidate_rate"] = mean(bool(row["ranks"]) for row in unanswerable)
    return result


async def benchmark(compare_rerank: bool = False) -> None:
    dataset = loads((ROOT / "examples" / "kubernetes-retrieval-cases.json").read_text(encoding="utf-8"))
    runs: dict[str, list[dict]] = {"keyword": [], "vector": [], "hybrid": []}
    candidate_limit = max(RERANK_DEPTHS) if compare_rerank else MAX_RANK
    rerank_times = {depth: [] for depth in RERANK_DEPTHS}
    if compare_rerank:
        runs.update({"hybrid40": [], **{f"rerank{depth}": [] for depth in RERANK_DEPTHS}})
        await asyncio.to_thread(score_pairs, "预热模型", ["用于预热的片段。"])
    engine = create_database_engine()
    try:
        async with engine.connect() as connection:
            tenant = await connection.scalar(text("SELECT id FROM tenants WHERE code = 'corpus'"))
            current = (await connection.execute(text("""
                SELECT count(DISTINCT d.id) AS documents, count(c.id) AS chunks, count(c.embedding) AS vectors
                FROM documents AS d JOIN chunks AS c ON c.document_id = d.id
                WHERE d.tenant_id = :tenant AND d.status = 'active' AND c.classification = 'public'
            """), {"tenant": tenant})).one()
            if current.documents != 200 or current.chunks != current.vectors:
                raise SystemExit(f"评测要求完整的 200 篇已发布语料，当前为 {current.documents} 篇。")

            for case in dataset:
                gold = await resolve_gold(connection, tenant, case)
                question = case["question"]
                embedding = await asyncio.to_thread(embed_query, question)
                keyword = await search_chunks(connection, question, tenant, candidate_limit)
                vector = await search_vectors(connection, embedding, tenant, candidate_limit)
                rankings = {"keyword": keyword[:MAX_RANK], "vector": vector[:MAX_RANK],
                            "hybrid": reciprocal_rank_fusion(keyword[:MAX_RANK], vector[:MAX_RANK], MAX_RANK)}
                if compare_rerank:
                    candidates = reciprocal_rank_fusion(keyword, vector, candidate_limit)
                    rankings["hybrid40"] = candidates[:MAX_RANK]
                    for depth in RERANK_DEPTHS:
                        sample = candidates[:depth]
                        passages = [render_passage(hit["heading_path"], hit["content"]) for hit in sample]
                        started = perf_counter()
                        scores = await asyncio.to_thread(score_pairs, question, passages)
                        rerank_times[depth].append(round((perf_counter() - started) * 1000))
                        rankings[f"rerank{depth}"] = apply_ranking(sample, scores)[:MAX_RANK]
                for mode, hits in rankings.items():
                    runs[mode].append({"question": question, "gold_chunk_ids": gold, "ranks": [hit["chunk_id"] for hit in hits]})
    finally:
        await engine.dispose()

    report = {"revision": REVISION, "embedding_model": MODEL_NAME, "corpus": dict(current._mapping), "cases": len(dataset),
              "metrics": {name: metrics(rows) for name, rows in runs.items()}, "runs": runs}
    if compare_rerank:
        report["rerank_model"] = f"{RERANK_MODEL}@{RERANK_REVISION} (INT8)"
        report["rerank_median_ms"] = {str(depth): median(values) for depth, values in rerank_times.items()}
    output = ROOT / ".corpus" / ("kubernetes-rerank-evaluation.json" if compare_rerank else "kubernetes-evaluation.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps({key: value for key, value in report.items() if key != "runs"}, ensure_ascii=False, indent=2))


async def public_corpus_scope(connection: AsyncConnection):
    identity = (await connection.execute(text("""
                SELECT u.id, t.id AS tenant_id FROM tenants t JOIN users u ON u.tenant_id = t.id
                WHERE t.code = 'corpus' AND u.role = 'staff' AND u.status = 'active' ORDER BY u.id LIMIT 1
    """))).one()
    corpus = (await connection.execute(text("""
                SELECT count(DISTINCT d.id) AS documents, count(c.id) AS chunks, count(c.embedding) AS vectors
                FROM documents d JOIN chunks c ON c.document_id = d.id
                WHERE d.tenant_id = :tenant AND d.status = 'active' AND c.classification = 'public'
    """), {"tenant": identity.tenant_id})).one()
    if corpus.documents != 200 or corpus.chunks != corpus.vectors:
        raise SystemExit("检索对照需要已发布且向量化的 200 篇语料。")
    return identity, corpus


def timing_summary(measurements: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {name: {
        "median": round(median(values), 2), "p95": round(sorted(values)[ceil(.95 * len(values)) - 1], 2),
    } for name, values in measurements.items()}


async def compare_channels() -> None:
    cases = loads((ROOT / "examples" / "kubernetes-retrieval-cases.json").read_text(encoding="utf-8"))
    measurements = {"separate": [], "shared": []}
    limit = max(RERANK_DEPTHS)
    engine = create_database_engine()
    try:
        async with engine.connect() as connection:
            identity, corpus = await public_corpus_scope(connection)

            async def collect(question, embedding, shared):
                if shared:
                    return await search_channels(connection, question, embedding, identity.tenant_id, limit, user_id=identity.id)
                return (
                    await search_chunks(connection, question, identity.tenant_id, limit, user_id=identity.id),
                    await search_vectors(connection, embedding, identity.tenant_id, limit, user_id=identity.id),
                )

            for index, case in enumerate(cases):
                question = case["question"]
                embedding = await asyncio.to_thread(embed_query, question)
                results = {}
                for shared in (bool(index % 2), not bool(index % 2)):
                    started = perf_counter()
                    rows = await collect(question, embedding, shared)
                    elapsed = (perf_counter() - started) * 1000
                    measurements["shared" if shared else "separate"].append(elapsed)
                    results[shared] = [[(hit["chunk_id"], hit["score"]) for hit in group] for group in rows]
                if results[True] != results[False]:
                    raise ValueError(f"第 {index + 1} 条问题的候选顺序或分数不一致。")
    finally:
        await engine.dispose()
    report = {"cases": len(cases), "revision": REVISION, "corpus": dict(corpus._mapping), "candidate_limit": limit,
              "matching_cases": len(cases), "query_ms": timing_summary(measurements)}
    output = ROOT / ".corpus" / "kubernetes-query-comparison.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps({**report, "samples_ms": measurements}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps(report, ensure_ascii=False, indent=2))


async def compare_cache() -> None:
    cases = loads((ROOT / "examples" / "kubernetes-retrieval-cases.json").read_text(encoding="utf-8"))
    durations = {"disabled": [], "miss": [], "hit": []}
    engine = create_database_engine()
    previous = environ.get("KNOWFORGE_RECALL_CACHE")
    try:
        async with engine.connect() as connection:
            identity, corpus = await public_corpus_scope(connection)
        await asyncio.to_thread(embed_query, "预热检索模型")
        for index, case in enumerate(cases):
            paths = ("disabled", "miss", "hit") if index % 2 == 0 else ("miss", "hit", "disabled")
            results = {}
            for path in paths:
                environ["KNOWFORGE_RECALL_CACHE"] = "off" if path == "disabled" else "on"
                started = perf_counter()
                result = await retrieve_hits(engine, case["question"], identity.tenant_id, "hybrid", MAX_RANK,
                                             user_id=identity.id, rerank=False)
                durations[path].append((perf_counter() - started) * 1000)
                if result.recall_cache != path:
                    raise ValueError(f"第 {index + 1} 条问题期望缓存状态 {path}，实际为 {result.recall_cache}。")
                results[path] = result.hits
            if results["disabled"] != results["miss"] or results["disabled"] != results["hit"]:
                raise ValueError(f"第 {index + 1} 条问题的缓存候选或分数不一致。")
    finally:
        if previous is None:
            environ.pop("KNOWFORGE_RECALL_CACHE", None)
        else:
            environ["KNOWFORGE_RECALL_CACHE"] = previous
        await engine.dispose()
    report = {"cases": len(cases), "revision": REVISION, "corpus": dict(corpus._mapping), "matching_cases": len(cases),
              "result_limit": MAX_RANK, "rerank": False, "retrieval_ms": timing_summary(durations)}
    output = ROOT / ".corpus" / "kubernetes-recall-cache-comparison.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps({**report, "samples_ms": durations}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps(report, ensure_ascii=False, indent=2))


async def compare_rag() -> None:
    dataset = loads((ROOT / "examples" / "kubernetes-retrieval-cases.json").read_text(encoding="utf-8"))
    variants = {"bm25": ("bm25", False), "vector": ("vector", False),
                "hybrid": ("hybrid", False), "hybrid_rerank": ("hybrid", True)}
    runs = {name: [] for name in variants}
    engine = create_database_engine()
    try:
        async with engine.connect() as connection:
            identity, corpus = await public_corpus_scope(connection)
            questions = [(case["question"], await resolve_gold(connection, identity.tenant_id, case)) for case in dataset]
        for question, gold in questions:
            for name, (mode, rerank) in variants.items():
                result = await retrieve_hits(engine, question, identity.tenant_id, mode, MAX_RANK,
                                             user_id=identity.id, rerank=rerank, wait_for_rerank=True)
                if mode == "hybrid" and (result.lexical != "bm25" or rerank and result.rerank not in {"applied", "no_candidates"}):
                    raise RuntimeError(f"评测需要 BM25 混合通道和成功执行的重排，当前状态：{result.lexical}/{result.rerank}")
                runs[name].append({"question": question, "gold_chunk_ids": gold,
                                   "ranks": [hit["chunk_id"] for hit in result.hits]})
    finally:
        await engine.dispose()
    report = {"revision": REVISION, "corpus": dict(corpus._mapping), "cases": len(dataset),
              "metrics": {name: metrics(rows) for name, rows in runs.items()}, "runs": runs}
    output = ROOT / ".corpus" / "rag-retrieval-comparison.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估 Kubernetes 语料的检索与重排")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rerank", action="store_true", help="比较 40 候选融合及不同深度的 BGE 重排")
    modes.add_argument("--compare-channels", action="store_true", help="对照分两次及合并执行的召回耗时")
    modes.add_argument("--compare-cache", action="store_true", help="对照冷、热缓存召回的结果与耗时")
    modes.add_argument("--compare-rag", action="store_true", help="对照 BM25、向量、混合召回与重排")
    args = parser.parse_args()
    if args.compare_rag:
        asyncio.run(compare_rag())
    elif args.compare_cache:
        asyncio.run(compare_cache())
    elif args.compare_channels:
        asyncio.run(compare_channels())
    else:
        asyncio.run(benchmark(args.rerank))

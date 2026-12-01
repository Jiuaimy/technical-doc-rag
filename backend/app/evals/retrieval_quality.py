"""Paired retrieval experiments on one frozen corpus and permission snapshot."""

import argparse
import asyncio
from hashlib import sha256
from json import loads
from math import ceil, log2
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from sqlalchemy import text

from ..db.session import create_database_engine
from ..ingestion.embedder import MODEL_NAME, embed_passages, embed_query
from ..retrieval.fusion import RRF_K, reciprocal_rank_fusion
from ..retrieval.bm25 import search_bm25
from ..retrieval.hybrid import search_channels
from ..retrieval.reranker import MODEL_SHA256, render_passage, score_pairs
from ..retrieval.vector import MIN_VECTOR_SIMILARITY, search_vectors
from ..retrieval.service import BM25_RRF_WEIGHT
from .dataset import write_report
from .fixture import ROOT
from .kubernetes_retrieval import resolve_gold
from .public_gold import read_snapshot

METHODS = ("bm25", "vector", "union", "rrf", "rrf_rerank")


def scores_at(ranks: list[int], gold: list[int], k: int) -> dict:
    selected = list(dict.fromkeys(ranks))[:k]
    relevant = set(gold)
    hits = len(relevant.intersection(selected))
    dcg = sum(1 / log2(index + 1) for index, item in enumerate(selected, 1) if item in relevant)
    ideal = sum(1 / log2(index + 1) for index in range(1, min(k, len(relevant)) + 1))
    return {"hit": float(hits > 0), "recall": hits / len(relevant) if relevant else 0,
            "precision": hits / k, "mrr": next((1 / i for i, item in enumerate(selected, 1) if item in relevant), 0),
            "ndcg": dcg / ideal if ideal else 0}


def interleaved_union(keyword, vector, limit):
    merged = {}
    for index in range(max(len(keyword), len(vector))):
        for channel in (keyword, vector):
            if index < len(channel):
                item = channel[index]
                merged.setdefault(item["chunk_id"], item)
    return list(merged.values())[:limit]


def summarize(cases):
    answerable = [case for case in cases if case["gold_chunk_ids"]]
    result = {}
    for method in METHODS:
        cutoffs = {}
        for k in (1, 3, 5, 10):
            metrics = [scores_at(case["methods"][method]["ranks"], case["gold_chunk_ids"], k) for case in answerable]
            cutoffs[str(k)] = {key: mean(row[key] for row in metrics) for key in metrics[0]}
        durations = sorted(ms for case in cases for ms in case["methods"][method]["latencies_ms"])
        result[method] = {"at_k": cutoffs, "p50_ms": median(durations), "p95_ms": durations[ceil(len(durations) * .95) - 1]}
    return result


async def benchmark(output: Path, repeats: int, threshold: float, keyword_weight: float):
    dataset_path = ROOT / "examples/kubernetes-retrieval-cases.json"
    raw = dataset_path.read_bytes()
    cases = loads(raw)
    report = {"status": "incomplete", "started_at": datetime.now(timezone.utc).isoformat(),
              "dataset_sha256": sha256(raw).hexdigest(), "cases": [],
              "config": {"source_candidates": 40, "rerank_pool": 24, "top_k": [1, 3, 5, 10], "rrf_k": RRF_K,
                         "keyword_weight": keyword_weight, "vector_threshold": threshold, "repeats": repeats,
                         "embedding_model": MODEL_NAME, "reranker_sha256": MODEL_SHA256, "cache": "disabled"}}
    write_report(output, report)
    engine = create_database_engine()
    try:
        await asyncio.to_thread(embed_query, "预热查询")
        await asyncio.to_thread(score_pairs, "预热查询", ["预热片段"])
        async with engine.begin() as db:
            await db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            fixture, corpus = await read_snapshot(db)
            report.update(corpus=corpus, corpus_sha256=fixture.digest, user_id=fixture.user_ids["corpus-reader"])
            norms = (await db.execute(text("""
                SELECT min(vector_norm(c.embedding)),max(vector_norm(c.embedding)),min(vector_dims(c.embedding)),max(vector_dims(c.embedding))
                FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.tenant_id=:tenant AND c.embedding IS NOT NULL
            """), {"tenant": fixture.tenant_id})).one()
            report["vector_audit"] = {"norm_min": norms[0], "norm_max": norms[1], "dimension_min": norms[2], "dimension_max": norms[3]}
            for case in cases:
                question = case["question"]
                gold = await resolve_gold(db, fixture.tenant_id, case)
                entry = {"question": question, "gold_chunk_ids": gold, "methods": {}}
                for repeat in range(repeats):
                    for method in METHODS:
                        started = perf_counter()
                        if method == "bm25":
                            hits = await search_bm25(db, question, fixture.tenant_id, 40, user_id=report["user_id"])
                        else:
                            embedding = await asyncio.to_thread(embed_query, question)
                            if method == "vector" and threshold == MIN_VECTOR_SIMILARITY:
                                hits = await search_vectors(db, embedding, fixture.tenant_id, 40, user_id=report["user_id"])
                            else:
                                keyword, vector = await search_channels(db, question, embedding, fixture.tenant_id, 40,
                                    user_id=report["user_id"], lexical="bm25", minimum_similarity=threshold)
                                if method == "vector":
                                    hits = vector
                                elif method == "union":
                                    hits = interleaved_union(keyword, vector, 40)
                                else:
                                    hits = reciprocal_rank_fusion(keyword, vector, 24, keyword_weight=keyword_weight)
                                    if method == "rrf_rerank" and hits:
                                        passages = [render_passage(hit["heading_path"], hit["content"]) for hit in hits]
                                        scores = await asyncio.to_thread(score_pairs, question, passages)
                                        hits = [hit for _, hit in sorted(zip(scores, hits, strict=True), key=lambda pair: -pair[0])]
                        elapsed = round((perf_counter() - started) * 1000, 3)
                        ranks = [hit["chunk_id"] for hit in hits[:10]]
                        arm = entry["methods"].setdefault(method, {"ranks": ranks, "latencies_ms": []})
                        if ranks != arm["ranks"]:
                            raise RuntimeError("Fixed snapshot produced different rankings between repeats")
                        arm["latencies_ms"].append(elapsed)
                for arm in entry["methods"].values():
                    arm["at_k"] = {str(k): scores_at(arm["ranks"], gold, k) for k in (1, 3, 5, 10)} if gold else None
                if gold:
                    embedding = await asyncio.to_thread(embed_query, question)
                    details = (await db.execute(text("""
                        SELECT c.id, 1-(c.embedding <=> CAST(:embedding AS vector)) AS score,
                            (SELECT count(*)+1 FROM chunks other JOIN documents od ON od.id=other.document_id
                             WHERE od.tenant_id=:tenant AND other.embedding IS NOT NULL
                               AND (other.embedding <=> CAST(:embedding AS vector)) < (c.embedding <=> CAST(:embedding AS vector))) AS rank
                        FROM chunks c WHERE c.id=ANY(:gold)
                    """), {"embedding": embedding, "tenant": fixture.tenant_id, "gold": gold})).mappings().all()
                    entry["gold_vector_diagnostics"] = [dict(row) for row in details]
                report["cases"].append(entry)
                write_report(output, report)
                print(f"{len(report['cases'])}/{len(cases)} · {question}", flush=True)
            # Compare one stored passage with this run's actual embedding model.
            sample = next(iter(fixture.chunks.values()))
            passage = " / ".join(sample["heading_path"])[:120] + "\n" + sample["content"]
            fresh = np.array(loads((await asyncio.to_thread(embed_passages, [passage]))[0]))
            stored = np.array(loads(await db.scalar(text("SELECT CAST(embedding AS text) FROM chunks WHERE id=:id"), {"id": sample["chunk_id"]})))
            report["vector_audit"]["sample_reembed_cosine"] = float(np.dot(fresh, stored) / (np.linalg.norm(fresh) * np.linalg.norm(stored)))
        report.update(status="complete", metrics=summarize(report["cases"]))
        write_report(output, report)
        print(report["metrics"], flush=True)
    except Exception as error:
        report.update(status="incomplete", error=type(error).__name__)
        write_report(output, report)
        raise
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="冻结语料的检索质量、逐题排名和时延对照")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--vector-threshold", type=float, default=MIN_VECTOR_SIMILARITY)
    parser.add_argument("--keyword-weight", type=float, default=BM25_RRF_WEIGHT)
    args = parser.parse_args()
    asyncio.run(benchmark(args.output, args.repeats, args.vector_threshold, args.keyword_weight))

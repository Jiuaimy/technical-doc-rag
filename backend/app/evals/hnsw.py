import asyncio
from hashlib import sha256
from json import dumps, loads
from statistics import mean
from time import perf_counter

from sqlalchemy import text

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from ..db.session import create_database_engine
from ..ingestion.embedder import MODEL_NAME, embed_query
from ..ingestion.kubernetes_corpus import REVISION
from .kubernetes_retrieval import MAX_RANK, ROOT, public_corpus_scope, timing_summary

BUILD_OPTIONS = ((8, 64), (16, 64), (24, 64), (16, 32), (16, 128))
SEARCH_OPTIONS = (10, 20, 40, 80, 160)
ROUNDS = 5
NEIGHBORS = text("""
    SELECT chunk_id FROM pg_temp.hnsw_corpus
    ORDER BY embedding <=> CAST(:embedding AS vector) LIMIT :limit
""")
EXPLAIN = text(f"EXPLAIN (FORMAT JSON) {NEIGHBORS.text}")


async def verify_plan(connection, embedding, expected_scan):
    explanation = await connection.scalar(EXPLAIN, {"embedding": embedding, "limit": MAX_RANK})
    if isinstance(explanation, str):
        explanation = loads(explanation)
    nodes = [explanation[0]["Plan"]]
    for node in nodes:
        if node["Node Type"] == expected_scan and (
            expected_scan == "Seq Scan" or node.get("Index Name") == "hnsw_corpus_embedding"
        ):
            return
        nodes.extend(node.get("Plans", ()))
    raise RuntimeError(f"查询计划没有使用预期的扫描方式 {expected_scan}。")


async def sample(connection, embeddings, search_options):
    samples = {ef: [[] for _ in embeddings] for ef in search_options}
    ranks = {ef: [[] for _ in embeddings] for ef in search_options}
    for run in range(ROUNDS + 1):
        # Each setting runs one untimed warmup and sees the same rotated question order.
        for offset in range(len(embeddings)):
            index = (offset + run) % len(embeddings)
            for ef in search_options:
                if ef is not None:
                    await connection.scalar(text("SELECT set_config('hnsw.ef_search', :ef, true)"), {"ef": str(ef)})
                started = perf_counter()
                ids = (await connection.scalars(NEIGHBORS, {"embedding": embeddings[index], "limit": MAX_RANK})).all()
                elapsed = (perf_counter() - started) * 1000
                if len(ids) != MAX_RANK or (run and ids != ranks[ef][index]):
                    raise RuntimeError(f"检索排名缺失或重复执行不一致，问题 {index + 1}，ef_search={ef}。")
                ranks[ef][index] = list(ids)
                if run:
                    samples[ef][index].append(elapsed)
    return ranks, samples


async def benchmark() -> None:
    dataset = (ROOT / "examples" / "kubernetes-retrieval-cases.json").read_bytes()
    cases = loads(dataset)
    embeddings = [await asyncio.to_thread(embed_query, case["question"]) for case in cases]
    engine = create_database_engine()
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            identity, corpus = await public_corpus_scope(connection)
            version = await connection.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
            await connection.execute(visible_query(f"""
                CREATE TEMP TABLE hnsw_corpus ON COMMIT DROP AS
                WITH {VISIBLE_CHUNKS}
                SELECT id AS chunk_id, embedding FROM visible_chunks
                WHERE classification = 'public' AND embedding IS NOT NULL
                ORDER BY id
            """), {"tenant_id": identity.tenant_id, "user_id": identity.id})
            count, digest = (await connection.execute(text("""
                SELECT count(*), md5(string_agg(md5(embedding::text), '' ORDER BY chunk_id)) FROM pg_temp.hnsw_corpus
            """))).one()
            if count != corpus.vectors or count < MAX_RANK:
                raise RuntimeError("临时表与可见公开语料快照不一致。")
            await connection.execute(text("ANALYZE pg_temp.hnsw_corpus"))
            await verify_plan(connection, embeddings[0], "Seq Scan")
            exact, exact_samples = await sample(connection, embeddings, (None,))

            results = []
            for m, ef_construction in BUILD_OPTIONS:
                started = perf_counter()
                await connection.execute(text(f"""
                    CREATE INDEX hnsw_corpus_embedding ON pg_temp.hnsw_corpus USING hnsw (embedding vector_cosine_ops)
                    WITH (m = {m}, ef_construction = {ef_construction})
                """))
                build_ms = (perf_counter() - started) * 1000
                size = await connection.scalar(text("SELECT pg_relation_size('pg_temp.hnsw_corpus_embedding')"))
                await connection.execute(text("SET LOCAL enable_seqscan = off"))
                await verify_plan(connection, embeddings[0], "Index Scan")
                ranks, durations = await sample(connection, embeddings, SEARCH_OPTIONS)
                await connection.execute(text("DROP INDEX pg_temp.hnsw_corpus_embedding"))
                for ef in SEARCH_OPTIONS:
                    recalls = [len(set(actual).intersection(expected)) / MAX_RANK
                               for actual, expected in zip(ranks[ef], exact[None], strict=True)]
                    results.append({
                        "m": m, "ef_construction": ef_construction, "ef_search": ef,
                        "build_ms": round(build_ms, 2), "index_bytes": size, "recall_at_10": mean(recalls),
                        "min_recall_at_10": min(recalls), "query_ms": summarize(durations[ef]),
                        "per_question_recall": recalls, "samples_ms": durations[ef], "ranks": ranks[ef],
                    })
                print(f"m={m}, ef_construction={ef_construction} completed", flush=True)
    finally:
        await engine.dispose()
    report = {
        "corpus_revision": REVISION, "dataset_sha256": sha256(dataset).hexdigest(), "embedding_model": MODEL_NAME,
        "corpus": dict(corpus._mapping), "vector_snapshot_md5": digest, "pgvector": version,
        "questions": [case["question"] for case in cases], "top_k": MAX_RANK, "rounds": ROUNDS,
        "exact": {"scan": "Seq Scan", "query_ms": summarize(exact_samples[None]),
                  "samples_ms": exact_samples[None], "ranks": exact[None]},
        "approximate_scan": "Index Scan", "groups": results,
    }
    output = ROOT / ".corpus" / "kubernetes-hnsw.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exact {report['exact']['query_ms']} · {len(results)} HNSW settings · {output}")


def summarize(samples):
    return timing_summary({"query": [value for question_samples in samples for value in question_samples]})["query"]


if __name__ == "__main__":
    asyncio.run(benchmark())

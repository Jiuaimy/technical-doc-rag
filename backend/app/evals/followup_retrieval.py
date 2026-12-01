import asyncio
from json import dumps, loads
from statistics import mean

from sqlalchemy import text

from ..db.session import create_database_engine
from ..harness.context import TopicContext
from ..retrieval.query_rewrite import resolve_question
from ..retrieval.reranker import score_passages
from ..retrieval.service import retrieve_hits
from .kubernetes_retrieval import ROOT, resolve_gold


async def benchmark() -> None:
    examples = ROOT / "examples"
    dataset = loads((examples / "kubernetes-followup-cases.json").read_text(encoding="utf-8"))
    cases = {case["question"]: case for case in loads((examples / "kubernetes-retrieval-cases.json").read_text(encoding="utf-8"))}
    engine = create_database_engine()
    rows = []
    try:
        # Warm the same CPU model used by the website before comparing rankings.
        await score_passages("预热", ["模型预热片段。"], timeout=15)
        async with engine.connect() as connection:
            identity = (await connection.execute(text("""
                SELECT u.id, u.tenant_id FROM users AS u JOIN tenants AS t ON t.id = u.tenant_id
                WHERE t.code = 'corpus' AND u.username = 'corpus-reader' AND u.status = 'active'
            """))).one_or_none()
            if identity is None:
                raise SystemExit("请先导入 Kubernetes 公开语料。")
            gold = [await resolve_gold(connection, identity.tenant_id, cases[entry["gold_question"]]) for entry in dataset]

        for entry, targets in zip(dataset, gold, strict=True):
            context = (await resolve_question(entry["topic"], TopicContext())).context
            resolved = await resolve_question(entry["follow_up"], context)
            rankings = {}
            for name, question in (("raw", entry["follow_up"]), ("rewritten", resolved.query)):
                if question is None:
                    rankings[name] = []
                    continue
                result = await retrieve_hits(engine, question, identity.tenant_id, "hybrid", 5, user_id=identity.id)
                if result.rerank not in {"applied", "no_candidates"}:
                    raise SystemExit(f"评测重排未完成：{name} {result.rerank}")
                rankings[name] = [hit["chunk_id"] for hit in result.hits]
            rows.append({**entry, "decision": resolved.decision, "query": resolved.query, "gold_chunk_ids": targets, "rankings": rankings})
    finally:
        await engine.dispose()

    summary = {name: {f"recall_at_{k}": mean(
        len(set(row["gold_chunk_ids"]).intersection(row["rankings"][name][:k])) / len(row["gold_chunk_ids"])
        for row in rows
    ) for k in (1, 3, 5)} for name in ("raw", "rewritten")}
    output = ROOT / ".corpus" / "kubernetes-followup-evaluation.json"
    output.write_text(dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps({"summary": summary, "queries": [{"query": row["query"], "decision": row["decision"]} for row in rows]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(benchmark())

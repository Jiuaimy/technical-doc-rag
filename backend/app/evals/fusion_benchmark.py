import argparse
import asyncio
from collections import defaultdict
from hashlib import sha256
from json import dumps, loads
from statistics import mean
from time import perf_counter

from sqlalchemy import text

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from ..db.session import create_database_engine
from ..harness.answer import candidate_sentences, relevant_citations, selection_inputs, verified_citations
from ..ingestion.embedder import MODEL_NAME, embed_query
from ..ingestion.kubernetes_corpus import REVISION
from ..llm.gateway import InvalidSelection, select_evidence
from ..retrieval.fusion import reciprocal_rank_fusion
from ..retrieval.hybrid import search_channels
from ..retrieval.reranker import REVISION as RERANK_REVISION, RERANK_MODEL
from ..retrieval.service import SOURCE_CANDIDATES
from .bm25 import B, K1, BM25
from .fixture import prepare_fixture
from .kubernetes_retrieval import ROOT, public_corpus_scope, resolve_gold, timing_summary

TOP_K = (3, 5, 10, 20)
VECTOR_WEIGHTS = (0.4, 0.6, 0.8)


def channel_scores(hits, normalized):
    scores = {hit["chunk_id"]: hit["score"] for hit in hits}
    if not normalized or not scores:
        return scores
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return dict.fromkeys(scores, 1.0)
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def weighted_ranks(keyword, vector, weight, normalized):
    kw = channel_scores(keyword, normalized)
    vec = channel_scores(vector, normalized)
    scores = {key: weight * vec.get(key, 0) + (1 - weight) * kw.get(key, 0) for key in kw.keys() | vec.keys()}
    return sorted(scores, key=lambda key: (-scores[key], key))


def rankings(keyword, vector, bm25):
    return {
        "trigram": [hit["chunk_id"] for hit in keyword],
        "bm25": [hit["chunk_id"] for hit in bm25],
        "vector": [hit["chunk_id"] for hit in vector],
        "rrf": [hit["chunk_id"] for hit in reciprocal_rank_fusion(keyword, vector, max(TOP_K))],
        "rrf_bm25": [hit["chunk_id"] for hit in reciprocal_rank_fusion(bm25, vector, max(TOP_K))],
        **{f"{name}_{mode}_vector_{weight:.1f}": weighted_ranks(hits, vector, weight, mode == "minmax")[:max(TOP_K)]
           for name, hits in (("trigram", keyword), ("bm25", bm25)) for mode in ("raw", "minmax") for weight in VECTOR_WEIGHTS},
    }


def summarize(rows):
    answerable = [row for row in rows if row["gold_chunk_ids"]]
    unanswerable = [row for row in rows if not row["gold_chunk_ids"]]
    results = {"answerable": len(answerable), "unanswerable": len(unanswerable), "modes": {}}
    for mode in rows[0]["rankings"]:
        cutoffs = {}
        for k in TOP_K:
            matched = [len(set(row["gold_chunk_ids"]).intersection(row["rankings"][mode][:k])) for row in answerable]
            cutoffs[str(k)] = {
                "gold_recall": mean(n / len(row["gold_chunk_ids"]) for n, row in zip(matched, answerable, strict=True)) if matched else None,
                "known_gold_precision": mean(n / max(1, len(row["rankings"][mode][:k]))
                                             for n, row in zip(matched, answerable, strict=True)) if matched else None,
                "unanswerable_candidate_rate": mean(bool(row["rankings"][mode][:k]) for row in unanswerable) if unanswerable else None,
            }
        results["modes"][mode] = cutoffs
    return results


async def answer_at_cutoff(question, hits):
    started = perf_counter()
    candidates = candidate_sentences(hits)
    supported = await relevant_citations(question, list(candidates.values()))
    checked = {item.cmark: item for item in supported}
    citations, usage = [], {}
    status = "no_supported_candidates"
    if checked:
        try:
            selection, usage = await select_evidence(question, selection_inputs(supported), tier="balanced")
            citations = verified_citations(selection, checked)
            status = "answered" if citations else "no_selection"
        except InvalidSelection as error:
            usage = {"model_attempts": error.attempts}
            status = "invalid_selection"
    attempts = [item for item in usage.get("model_attempts", ()) if item.get("status") != "circuit_open"]
    tokens = {field: sum(item[field] for item in attempts) if all(item.get(field) is not None for item in attempts) else None
              for field in ("prompt_tokens", "completion_tokens")}
    return {
        "status": status, "ms": (perf_counter() - started) * 1000, **tokens, "model": usage.get("model"),
        "prompt_sha256": usage.get("prompt_sha256"), "candidates": len(candidates), "supported_sentences": len(supported),
        "citations": [{"chunk_id": item.chunk_id, "snippet": item.snippet} for item in citations],
    }


def summarize_answers(rows):
    report = {}
    for k in TOP_K:
        samples = [row["answers"][str(k)] for row in rows]
        answerable = [(set(row["gold_chunk_ids"]), item) for row, item in zip(rows, samples, strict=True) if row["gold_chunk_ids"]]
        unanswerable = [item for row, item in zip(rows, samples, strict=True) if not row["gold_chunk_ids"]]
        report[str(k)] = {
            "gold_citation_recall": mean(len(gold & {citation["chunk_id"] for citation in item["citations"]}) / len(gold)
                                         for gold, item in answerable),
            "unanswerable_refusals": sum(item["status"] in {"no_supported_candidates", "no_selection"} for item in unanswerable),
            "unanswerable_cases": len(unanswerable),
            "invalid_selections": sum(item["status"] == "invalid_selection" for item in samples),
            "mean_prompt_tokens": mean(item["prompt_tokens"] for item in samples) if all(item["prompt_tokens"] is not None for item in samples) else None,
            "mean_supported_sentences": mean(item["supported_sentences"] for item in samples),
            "selection_ms": timing_summary({"selection": [item["ms"] for item in samples]})["selection"],
        }
    return report


async def run_benchmark(answer_cutoffs=False, answer_ranking="rrf"):
    kubernetes = (ROOT / "examples" / "kubernetes-retrieval-cases.json").read_bytes()
    support = (ROOT / "examples" / "ax100-retrieval-cases.json").read_bytes()
    engine = create_database_engine()
    rows = []
    answer_inputs = []
    try:
        fixture = await prepare_fixture(engine)
        ax_ids = {chunk["ordinal"]: chunk_id for chunk_id, chunk in fixture.chunks.items()
                  if chunk["source_name"] == "ax100-troubleshooting.md"}
        async with engine.begin() as connection:
            await connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            identity, corpus = await public_corpus_scope(connection)
            for name, data, tenant, user in (
                ("kubernetes", kubernetes, identity.tenant_id, identity.id),
                ("support", support, fixture.tenant_id, fixture.user_ids["staff"]),
            ):
                cases = loads(data)
                visible = (await connection.execute(visible_query(f"""
                    WITH {VISIBLE_CHUNKS}
                    SELECT id AS chunk_id, document_id, ordinal, content, heading_path, page, source_uri
                    FROM visible_chunks WHERE classification = 'public'
                """), {"tenant_id": tenant, "user_id": user})).mappings().all()
                bm25 = BM25(visible, [case["question"] for case in cases])
                by_id = {item["chunk_id"]: dict(item) for item in visible} if answer_cutoffs else {}
                for case in cases:
                    question = case["question"]
                    if name == "support":
                        gold = [ax_ids[ordinal] for ordinal in case["gold_ordinals"]]
                        kind = case["question_type"]
                    else:
                        gold = await resolve_gold(connection, tenant, case)
                        kind = "kubernetes_fact" if gold else "unanswerable"
                    embedding = await asyncio.to_thread(embed_query, question)
                    keyword, vector = await search_channels(connection, question, embedding, tenant, SOURCE_CANDIDATES,
                                                            user_id=user, classification="public")
                    ranked = rankings(keyword, vector, bm25.search(question, SOURCE_CANDIDATES))
                    rows.append({"corpus": name, "question": question, "question_type": kind, "gold_chunk_ids": gold, "rankings": ranked})
                    if answer_cutoffs:
                        answer_inputs.append([by_id[key] for key in ranked[answer_ranking]])
    finally:
        await engine.dispose()
    if answer_cutoffs:
        for index, (row, hits) in enumerate(zip(rows, answer_inputs, strict=True)):
            offset = index % len(TOP_K)
            row["answers"] = {str(k): await answer_at_cutoff(row["question"], hits[:k]) for k in TOP_K[offset:] + TOP_K[:offset]}
            print(f"Cutoff answers {index + 1}/{len(rows)}", flush=True)
    by_corpus = defaultdict(list)
    support_types = defaultdict(list)
    for row in rows:
        by_corpus[row["corpus"]].append(row)
        if row["corpus"] == "support":
            support_types[row["question_type"]].append(row)
    report = {
        "kubernetes_revision": REVISION, "kubernetes_corpus": dict(corpus._mapping), "support_fixture": fixture.digest,
        "dataset_sha256": {"kubernetes": sha256(kubernetes).hexdigest(), "support": sha256(support).hexdigest()},
        "embedding_model": MODEL_NAME, "per_channel_limit": SOURCE_CANDIDATES, "top_k": TOP_K,
        "bm25": {"k1": K1, "b": B, "tokens": "han_bigrams_and_ascii_identifiers"},
        "corpora": {name: summarize(group) for name, group in by_corpus.items()},
        "support_types": {name: summarize(group) for name, group in support_types.items()}, "cases": rows,
    }
    if answer_cutoffs:
        report["answer_ranking"] = answer_ranking
        report["answer_reranker"] = f"{RERANK_MODEL}@{RERANK_REVISION}"
        report["answer_cutoffs"] = {name: summarize_answers(group) for name, group in by_corpus.items()}
    filename = "retrieval-fusion.json"
    if answer_cutoffs:
        suffix = "" if answer_ranking == "rrf" else f"-{answer_ranking}"
        filename = f"retrieval-answer-cutoffs{suffix}.json"
    output = ROOT / ".corpus" / filename
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} questions · {len(rows[0]['rankings'])} methods · {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比较两路检索融合及 RRF 截断深度")
    parser.add_argument("--answer-cutoffs", action="store_true", help="用本地生成模型测量不同候选深度下的证据选择")
    parser.add_argument("--answer-ranking", choices=("rrf", "rrf_bm25", "bm25"), default="rrf", help="生成对照使用的排序")
    args = parser.parse_args()
    if args.answer_ranking != "rrf" and not args.answer_cutoffs:
        parser.error("--answer-ranking requires --answer-cutoffs")
    asyncio.run(run_benchmark(args.answer_cutoffs, args.answer_ranking))

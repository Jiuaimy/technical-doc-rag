from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from os import getenv
from time import perf_counter
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.concurrency import run_in_threadpool

from ..authz.chunks import visible_chunk_ids
from .bm25 import search_bm25
from .fusion import reciprocal_rank_fusion
from .hybrid import LexicalMode, search_channels
from .keyword import search_chunks
from .recall_cache import Channels, cache_channels, get_channels, recall_key, recall_stamp
from .reranker import RerankerBusy, RerankerUnavailable, apply_ranking, render_passage, score_passages
from .vector import search_vectors

SearchMode = Literal["keyword", "vector", "hybrid", "bm25"]
DEMO_TENANT_ID = 1
SOURCE_CANDIDATES = 40
RERANK_DEPTH = 24
RERANK_TIMEOUT = 5.0
BM25_RRF_WEIGHT = 2.0


class EmbeddingUnavailable(RuntimeError):
    pass


@dataclass
class Retrieved:
    hits: Sequence[Mapping[str, Any]]
    candidates: int
    rerank: str = "not_requested"
    timings_ms: dict[str, int] = field(default_factory=dict)
    recall_cache: str = "disabled"
    lexical: LexicalMode | None = None


async def query_embedding(query: str, timings: dict[str, int]) -> str:
    started = perf_counter()
    from ..ingestion.embedder import embed_query

    try:
        embedding = await run_in_threadpool(embed_query, query)
    except Exception as error:
        raise EmbeddingUnavailable("本地向量模型暂不可用，请稍后重试。") from error
    timings["embedding"] = round((perf_counter() - started) * 1000)
    return embedding


async def hybrid_channels(
    engine: AsyncEngine, query: str, tenant_id: int, user_id: int, classification: str | None, timings: dict[str, int],
    lexical: LexicalMode,
) -> tuple[Channels, str]:
    key = None
    if getenv("KNOWFORGE_RECALL_CACHE", "on") != "off":
        started = perf_counter()
        async with engine.connect() as connection:
            stamp = await recall_stamp(connection, tenant_id)
        timings["cache_probe"] = round((perf_counter() - started) * 1000)
        key = recall_key(engine, tenant_id, user_id, stamp, query, classification, SOURCE_CANDIDATES, lexical)
        if (cached := get_channels(key)) is not None:
            return cached, "hit"

    embedding = await query_embedding(query, timings)
    started = perf_counter()
    async with engine.connect() as connection:
        channels = await search_channels(connection, query, embedding, tenant_id, SOURCE_CANDIDATES,
                                         user_id=user_id, classification=classification, lexical=lexical)
        timings["database"] = round((perf_counter() - started) * 1000)
        if key is not None:
            started = perf_counter()
            # The token and recall are separate READ COMMITTED statements. Confirm their input state
            # still matches before allowing another request to reuse these results.
            if stamp == await recall_stamp(connection, tenant_id):
                cache_channels(key, channels)
            timings["cache_store_check"] = round((perf_counter() - started) * 1000)
    return channels, "miss" if key is not None else "disabled"


async def retrieve_hits(
    engine: AsyncEngine, query: str, tenant_id: int, mode: SearchMode, limit: int = 3, *, user_id: int,
    classification: str | None = None, rerank: bool = True, wait_for_rerank: bool = False,
) -> Retrieved:
    timings: dict[str, int] = {}
    if mode != "hybrid":
        embedding = await query_embedding(query, timings) if mode == "vector" else None
        started = perf_counter()
        async with engine.connect() as connection:
            if mode == "bm25":
                hits = await search_bm25(connection, query, tenant_id, limit, user_id=user_id, classification=classification)
            elif embedding is None:
                hits = await search_chunks(connection, query, tenant_id, limit, user_id=user_id, classification=classification)
            else:
                hits = await search_vectors(connection, embedding, tenant_id, limit, user_id=user_id, classification=classification)
        timings["database"] = round((perf_counter() - started) * 1000)
        return Retrieved(hits, len(hits), timings_ms=timings)

    lexical: LexicalMode = "trigram" if getenv("KNOWFORGE_HYBRID_LEXICAL") == "trigram" else "bm25"
    (keyword_hits, vector_hits), cache_state = await hybrid_channels(engine, query, tenant_id, user_id, classification, timings, lexical)
    started = perf_counter()
    permitted = await visible_chunk_ids(engine, tenant_id, user_id, [hit["chunk_id"] for hit in (*keyword_hits, *vector_hits)])
    candidates = reciprocal_rank_fusion(
        [hit for hit in keyword_hits if hit["chunk_id"] in permitted],
        [hit for hit in vector_hits if hit["chunk_id"] in permitted],
        RERANK_DEPTH,
        keyword_weight=BM25_RRF_WEIGHT if lexical == "bm25" else 1.0,
    )
    timings["prefilter_fusion"] = round((perf_counter() - started) * 1000)
    if not candidates:
        return Retrieved([], 0, "no_candidates", timings, cache_state, lexical)
    if not rerank:
        return Retrieved(candidates[:limit], len(candidates), "not_requested", timings, cache_state, lexical)

    recalled = Retrieved(candidates, len(candidates), "not_requested", timings, cache_state, lexical)
    return await rerank_retrieved(engine, query, tenant_id, user_id, recalled, limit, wait=wait_for_rerank)


async def rerank_retrieved(
    engine: AsyncEngine, query: str, tenant_id: int, user_id: int, recalled: Retrieved, limit: int, *, wait: bool,
) -> Retrieved:
    if not recalled.hits:
        return recalled

    started = perf_counter()
    permitted = await visible_chunk_ids(engine, tenant_id, user_id, [hit["chunk_id"] for hit in recalled.hits])
    candidates = [hit for hit in recalled.hits if hit["chunk_id"] in permitted]
    timings = {**recalled.timings_ms, "rerank_visibility": round((perf_counter() - started) * 1000)}
    if not candidates:
        return replace(recalled, hits=[], rerank="no_candidates", timings_ms=timings)

    started = perf_counter()
    ranked = candidates
    status = "applied"
    try:
        passages = [render_passage(hit["heading_path"], hit["content"]) for hit in candidates]
        scores = await score_passages(query, passages, timeout=RERANK_TIMEOUT, wait=wait, scope=(tenant_id, user_id))
        ranked = apply_ranking(candidates, scores)
    except TimeoutError:
        status = "timeout_fallback"
    except RerankerBusy:
        status = "busy_fallback"
    except RerankerUnavailable:
        status = "unavailable_fallback"
    timings["rerank"] = round((perf_counter() - started) * 1000)

    started = perf_counter()
    permitted = await visible_chunk_ids(engine, tenant_id, user_id, [hit["chunk_id"] for hit in ranked])
    timings["postfilter"] = round((perf_counter() - started) * 1000)
    return replace(recalled, hits=[hit for hit in ranked if hit["chunk_id"] in permitted][:limit], rerank=status, timings_ms=timings)

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

RRF_K = 60


def reciprocal_rank_fusion(
    keyword_hits: Sequence[Mapping[str, Any]], vector_hits: Sequence[Mapping[str, Any]], limit: int = 3, *,
    keyword_weight: float = 1.0,
) -> list[dict[str, Any]]:
    if not isfinite(keyword_weight) or keyword_weight <= 0:
        raise ValueError("keyword_weight must be positive")
    keyword_ranks = {chunk_id: rank for rank, chunk_id in enumerate(dict.fromkeys(hit["chunk_id"] for hit in keyword_hits), 1)}
    vector_ranks = {chunk_id: rank for rank, chunk_id in enumerate(dict.fromkeys(hit["chunk_id"] for hit in vector_hits), 1)}
    candidates = {hit["chunk_id"]: hit for hit in (*keyword_hits, *vector_hits)}
    fused = []
    for chunk_id, hit in candidates.items():
        keyword_rank = keyword_ranks.get(chunk_id)
        vector_rank = vector_ranks.get(chunk_id)
        score = (keyword_weight / (RRF_K + keyword_rank) if keyword_rank is not None else 0) + (
            1 / (RRF_K + vector_rank) if vector_rank is not None else 0
        )
        fused.append({**hit, "score": score, "keyword_rank": keyword_rank, "vector_rank": vector_rank})

    fused.sort(key=lambda hit: (-hit["score"], hit["chunk_id"]))
    return fused[:limit]

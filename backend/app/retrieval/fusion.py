from collections.abc import Mapping, Sequence
from typing import Any

RRF_K = 60


def reciprocal_rank_fusion(
    keyword_hits: Sequence[Mapping[str, Any]], vector_hits: Sequence[Mapping[str, Any]], limit: int = 3
) -> list[dict[str, Any]]:
    keyword_ranks = {hit["chunk_id"]: rank for rank, hit in enumerate(keyword_hits, 1)}
    vector_ranks = {hit["chunk_id"]: rank for rank, hit in enumerate(vector_hits, 1)}
    candidates = {hit["chunk_id"]: hit for hit in (*keyword_hits, *vector_hits)}
    fused = []
    for chunk_id, hit in candidates.items():
        keyword_rank = keyword_ranks.get(chunk_id)
        vector_rank = vector_ranks.get(chunk_id)
        score = sum(1 / (RRF_K + rank) for rank in (keyword_rank, vector_rank) if rank is not None)
        fused.append({**hit, "score": score, "keyword_rank": keyword_rank, "vector_rank": vector_rank})

    fused.sort(key=lambda hit: (-hit["score"], hit["chunk_id"]))
    return fused[:limit]

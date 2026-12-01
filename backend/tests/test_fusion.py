import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def test_shared_hit_moves_up_and_keeps_both_ranks() -> None:
    keyword = [{"chunk_id": 3, "score": 0.9}, {"chunk_id": 2, "score": 0.4}]
    vector = [{"chunk_id": 1, "score": 0.7}, {"chunk_id": 2, "score": 0.5}]

    hits = reciprocal_rank_fusion(keyword, vector)

    assert [hit["chunk_id"] for hit in hits] == [2, 1, 3]
    assert hits[0]["keyword_rank"] == hits[0]["vector_rank"] == 2
    assert hits[0]["score"] == pytest.approx(2 / 62)
    assert hits[1]["keyword_rank"] is None


def test_one_empty_channel_preserves_surviving_order() -> None:
    hits = reciprocal_rank_fusion([], [{"chunk_id": 3}, {"chunk_id": 1}])

    assert [hit["chunk_id"] for hit in hits] == [3, 1]
    assert [hit["vector_rank"] for hit in hits] == [1, 2]
    assert reciprocal_rank_fusion([], []) == []


def test_duplicate_candidates_do_not_change_rank_or_inflate_fusion_score():
    hits = reciprocal_rank_fusion([{"chunk_id": 3}, {"chunk_id": 3}, {"chunk_id": 1}], [{"chunk_id": 1}], keyword_weight=2)
    assert [hit["chunk_id"] for hit in hits] == [1, 3]
    assert hits[0]["keyword_rank"] == 2
    assert hits[0]["score"] == pytest.approx(2/62 + 1/61)
    for value in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            reciprocal_rank_fusion([], [], keyword_weight=value)


def test_weighting_lexical_channel_can_retain_its_unique_evidence():
    keyword = [{"chunk_id": index} for index in range(1, 41)]
    vector = [{"chunk_id": 41}, {"chunk_id": 35}]
    assert reciprocal_rank_fusion(keyword, vector, 1)[0]["chunk_id"] == 35
    assert reciprocal_rank_fusion(keyword, vector, 1, keyword_weight=4)[0]["chunk_id"] == 1

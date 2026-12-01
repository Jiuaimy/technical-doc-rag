import asyncio
from threading import Event

import pytest

from app.retrieval.reranker import RerankerBusy, apply_ranking, score_passages
from app.retrieval.service import Retrieved, rerank_retrieved


def test_reranking_preserves_fusion_metadata_and_breaks_ties_by_input_order() -> None:
    candidates = [
        {"chunk_id": 21, "score": 0.032, "keyword_rank": 1},
        {"chunk_id": 22, "score": 0.031, "keyword_rank": 2},
        {"chunk_id": 23, "score": 0.030, "keyword_rank": 3},
    ]

    ranked = apply_ranking(candidates, [0.0, 2.5, 2.5])

    assert [item["chunk_id"] for item in ranked] == [22, 23, 21]
    assert ranked[0] == {**candidates[1], "rerank_score": 2.5}
    assert "rerank_score" not in candidates[1]


async def test_evidence_waits_with_budget_while_optional_ranking_falls_back(monkeypatch):
    started, release = Event(), Event()

    def score(question, passages):
        if question == "first":
            started.set()
            assert release.wait(3)
        return [1.0]

    monkeypatch.setattr("app.retrieval.reranker.score_pairs", score)
    first = asyncio.create_task(score_passages("first", ["passage"], timeout=4))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        with pytest.raises(RerankerBusy):
            await score_passages("optional", ["passage"], timeout=1)
        with pytest.raises(TimeoutError):
            await score_passages("timed out", ["passage"], timeout=0.02, wait=True)
        waiting = asyncio.create_task(score_passages("required", ["passage"], timeout=2, wait=True))
        await asyncio.sleep(0)
        assert not waiting.done()
    finally:
        release.set()
        await first
    assert await waiting == [1.0]


async def test_deferred_ranking_excludes_revocations_before_and_after_scoring(monkeypatch):
    visibility = iter(({2, 3}, {3}))

    async def permitted(engine, tenant_id, user_id, ids):
        return next(visibility)

    async def score(question, passages, **kwargs):
        assert passages == ["\n第二个片段", "\n第三个片段"]
        return [2.0, 1.0]

    monkeypatch.setattr("app.retrieval.service.visible_chunk_ids", permitted)
    monkeypatch.setattr("app.retrieval.service.score_passages", score)
    recalled = Retrieved([{"chunk_id": index, "heading_path": [], "content": content, "score": 0.1}
                         for index, content in enumerate(("撤权片段", "第二个片段", "第三个片段"), 1)], 3)
    ranked = await rerank_retrieved(None, "question", 1, 1, recalled, 1, wait=True)
    assert [hit["chunk_id"] for hit in ranked.hits] == [3]
    assert ranked.rerank == "applied"
    assert len(recalled.hits) == 3


async def test_cached_scores_are_bounded_to_scope_and_exact_inputs(monkeypatch):
    calls = []
    clock = [0.0]

    def score(question, passages):
        calls.append((question, tuple(passages)))
        return [float(len(calls)) for _ in passages]

    monkeypatch.setenv("KNOWFORGE_RERANK_CACHE", "on")
    monkeypatch.setattr("app.retrieval.reranker.score_pairs", score)
    monkeypatch.setattr("app.retrieval.reranker.monotonic", lambda: clock[0])
    args = {"timeout": 1, "wait": True}
    first, second = await asyncio.gather(*(
        score_passages("q", ["passage"], scope=(1, 2), **args) for _ in range(2)
    ))
    assert first == second == [1.0]
    first[0] = -1.0
    assert await score_passages("q", ["passage"], scope=(1, 2), **args) == [1.0]
    assert await score_passages("q", ["passage"], scope=(1, 3), **args) == [2.0]
    assert await score_passages("q", ["passage"], scope=(2, 2), **args) == [3.0]
    assert await score_passages("q", ["updated passage"], scope=(1, 2), **args) == [4.0]
    clock[0] += 121
    assert await score_passages("q", ["passage"], scope=(1, 2), **args) == [5.0]

from json import loads
from math import log2
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.evals import retrieval_quality
from app.evals.retrieval_quality import interleaved_union, scores_at


def test_metrics_penalize_missing_results_and_duplicate_hits():
    result = scores_at([4, 4, 8], [4, 12], 5)
    assert result["recall"] == .5
    assert result["precision"] == .2
    assert result["mrr"] == result["hit"] == 1
    assert result["ndcg"] == pytest.approx(1 / (1 + 1 / log2(3)))
    assert all(value == 0 for value in scores_at([], [4], 5).values())


def test_union_is_a_stable_deduplicated_interleaving_without_rrf():
    keyword = [{"chunk_id": i} for i in (4, 3, 2)]
    vector = [{"chunk_id": i} for i in (3, 8)]
    assert [hit["chunk_id"] for hit in interleaved_union(keyword, vector, 5)] == [4, 3, 8, 2]


@pytest.mark.parametrize("unavailable", ["embed_query", "score_pairs"])
async def test_unavailable_models_leave_an_incomplete_report_without_metrics(tmp_path, monkeypatch, unavailable):
    engine = SimpleNamespace(dispose=AsyncMock())
    monkeypatch.setattr(retrieval_quality, "create_database_engine", lambda: engine)
    monkeypatch.setattr(retrieval_quality, "embed_query", lambda question: "unused")

    def fail(*args):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(retrieval_quality, unavailable, fail)
    output = tmp_path / "unavailable.json"
    with pytest.raises(RuntimeError, match="model unavailable"):
        await retrieval_quality.benchmark(output, 1, .42, 2)
    report = loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "incomplete" and report["error"] == "RuntimeError"
    assert report["cases"] == [] and "metrics" not in report
    engine.dispose.assert_awaited_once()

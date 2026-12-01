from math import log1p

import pytest

from app.evals.bm25 import BM25, tokens


def test_bm25_preserves_identifiers_and_builds_chinese_bigrams():
    assert list(tokens("ＡＸ-１００ 的 E17 联网故障")) == ["ax-100", "的", "e17", "联网", "网故", "故障"]


def test_bm25_uses_full_document_lengths_with_query_only_postings():
    chunks = [
        {"chunk_id": 1, "heading_path": [], "content": "E17 网关"},
        {"chunk_id": 2, "heading_path": [], "content": "E17 记录故障"},
        {"chunk_id": 3, "heading_path": [], "content": "AX-100"},
    ]
    index = BM25(chunks, ["E17", "AX-100", "F42"])
    hits = index.search("E17", 3)
    idf = log1p((3 - 2 + 0.5) / (2 + 0.5))
    average_length = (2 + 4 + 1) / 3
    penalty = 1.2 * (0.25 + 0.75 * 2 / average_length)
    assert [hit["chunk_id"] for hit in hits] == [1, 2]
    assert hits[0]["score"] == pytest.approx(idf * 2.2 / (1 + penalty))
    assert index.search("F42", 3) == []

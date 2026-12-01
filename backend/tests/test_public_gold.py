from app.evals.fixture import Fixture
import pytest

from app.evals.public_gold import DATASET, SOURCE_BASE, Case, Reference, comparison, diagnosis, grade, load_cases, resolve_reference


def test_authored_public_gold_cases_load_with_unique_questions():
    cases, digest = load_cases()
    assert cases and all(case.gold_answer for case in cases)
    assert len(digest) == 64


def test_combined_public_gold_batches_use_a_distinct_snapshot_and_reject_duplicates():
    second = DATASET.with_name("kubernetes-gold-candidates-batch-02.json")
    original, original_digest = load_cases()
    combined, combined_digest = load_cases((DATASET, second))
    assert combined[:len(original)] == original
    assert len(combined) == len(original) + 24
    assert combined_digest != original_digest
    with pytest.raises(ValueError, match="duplicate"):
        load_cases((DATASET, DATASET))


def test_identical_quote_from_another_document_cannot_satisfy_the_gold_source():
    expected_uri = SOURCE_BASE + "concepts/expected.md"
    other_uri = SOURCE_BASE + "concepts/other.md"
    quote = "节点可以上报事件。"
    rows = {
        chunk_id: {"chunk_id": chunk_id, "document_id": chunk_id, "ordinal": 0, "content": quote, "heading_path": [],
                   "source_uri": source, "classification": "public"}
        for chunk_id, source in ((1, expected_uri), (2, other_uri))
    }
    reference = Reference(path="concepts/expected.md", anchor=quote)
    resolved = resolve_reference(reference, {expected_uri: [rows[1]], other_uri: [rows[2]]})
    case = Case(id="kb-01", question="节点可以上报什么？", question_type="single_fact", gold_answer="事件。", gold=[reference])
    fixture = Fixture("corpus", 1, "fixture", {"corpus-reader": 1}, rows)
    citation = {"document_id": 2, "chunk_id": 2, "ordinal": 0, "heading_path": [], "source_uri": other_uri,
                "snippet": quote, "cmark": "c1"}
    result = {"answer": f"{quote} [c1]", "citations": [citation], "refusal": None}
    checked = grade(case, result, fixture, [resolved])
    assert checked["citation_integrity"] and checked["source_links"]
    assert not checked["gold_anchors"]
    citation.update(chunk_id=1, document_id=1, source_uri=expected_uri)
    assert all(grade(case, result, fixture, [resolved]).values())


def test_retrieval_diagnosis_uses_the_runtime_candidate_ids():
    entry = {"passed": False, "checks": {"citation_integrity": True, "source_links": True}, "evidence": [{"chunk_ids": [4, 5]}]}
    trace = {"steps": [{"step_type": "retrieval", "details": {"chunk_ids": [1, 2]}}]}
    assert diagnosis(entry, trace) == "gold_missing_from_retrieval"
    trace["steps"][0]["details"]["chunk_ids"].append(5)
    assert diagnosis(entry, trace) == "gold_retrieved_but_not_cited"
    assert diagnosis(entry, {"steps": []}) == "multi_hop_or_routing"


def test_retrieval_diagnosis_distinguishes_anchor_loss_between_stages():
    content = "背景描述。应先检查网线。"
    fixture = Fixture("corpus", 1, "fixture", {"corpus-reader": 1}, {4: {"content": content}})
    entry = {"passed": False, "checks": {"citation_integrity": True, "source_links": True},
             "evidence": [{"chunk_ids": [4], "anchor": "应先检查网线"}]}
    span = {"chunk_id": 4, "start": content.index("应"), "length": len("应先检查网线。")}
    steps = [{"step_type": "retrieval", "details": {"chunk_ids": [4], "candidate_spans": []}}]
    trace = {"steps": steps}
    assert diagnosis(entry, trace, fixture) == "gold_missing_from_candidate_spans"
    steps[0]["details"]["candidate_spans"] = [span]
    steps.append({"step_type": "evidence_relevance", "details": {"supported_spans": []}})
    assert diagnosis(entry, trace, fixture) == "gold_filtered_by_relevance"
    steps[1]["details"]["supported_spans"] = [span]
    steps.append({"step_type": "llm_call", "details": {"model_input_spans": []}})
    assert diagnosis(entry, trace, fixture) == "gold_missing_from_model_input"
    steps[2]["details"]["model_input_spans"] = [span]
    assert diagnosis(entry, trace, fixture) == "gold_model_input_not_cited"


def test_multihop_diagnosis_uses_both_branches_and_distinguishes_candidate_loss():
    checks = {"citation_integrity": True, "source_links": True}
    entry = {"passed": False, "checks": checks, "evidence": [
        {"chunk_ids": [4], "anchor": "检查网线"}, {"chunk_ids": [8], "anchor": "清理地址池"},
    ]}
    fixture = Fixture("corpus", 1, "fixture", {"corpus-reader": 1}, {
        4: {"content": "检查网线。"}, 8: {"content": "清理地址池。"},
    })
    steps = [{"step_type": "multi_hop_lookup", "details": {
        "hop": f"branch_{index}", "retrieved_chunk_ids": [chunk_id],
        "candidate_spans": [{"chunk_id": chunk_id, "start": 0, "length": length}],
    }} for index, chunk_id, length in ((1, 4, 5), (2, 8, 6))]
    assert diagnosis(entry, {"steps": steps[:1]}, fixture) == "multi_hop_or_routing"
    assert diagnosis(entry, {"steps": steps}, fixture) == "gold_retrieved_but_not_cited"
    steps[1]["details"]["candidate_spans"] = []
    assert diagnosis(entry, {"steps": steps}, fixture) == "gold_missing_from_candidate_spans"
    steps[1]["details"]["retrieved_chunk_ids"] = [9]
    assert diagnosis(entry, {"steps": steps}, fixture) == "gold_missing_from_retrieval"


def test_baseline_comparison_requires_identical_evidence_snapshot():
    baseline = {"dataset_sha256": "questions", "corpus_sha256": "corpus", "cases": [
        {"id": "kb-01", "passed": False}, {"id": "kb-02", "passed": True},
    ]}
    candidate = {**baseline, "cases": [{"id": "kb-02", "passed": False}, {"id": "kb-01", "passed": True}]}
    assert comparison(baseline, candidate) == {"fixed": ["kb-01"], "regressions": ["kb-02"]}
    with pytest.raises(ValueError, match="corpus_sha256"):
        comparison(baseline, {**candidate, "corpus_sha256": "changed"})

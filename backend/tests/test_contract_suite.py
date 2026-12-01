from dataclasses import replace

import pytest

from app.evals.contract_suite import compare_reports, grade_answer, local_url
from app.evals.fixture import Fixture


def test_fixed_case_reports_block_only_new_regressions_for_matching_snapshots():
    base = {"schema": 1, "dataset_sha256": "dataset", "fixture_sha256": "fixture",
            "cases": [{"id": "one", "checks": {"passed_before": True, "known_failure": False}}]}
    candidate = {**base, "cases": [{"id": "one", "checks": {"passed_before": False, "known_failure": False}}]}
    assert compare_reports(base, candidate)["regressions"] == [{"id": "one", "checks": ["passed_before"]}]
    with pytest.raises(ValueError, match="fixture_sha256"):
        compare_reports(base, {**candidate, "fixture_sha256": "different"})
    with pytest.raises(ValueError, match="基线样本"):
        compare_reports(base, {**candidate, "cases": []})


def test_contract_checks_verbatim_answer_and_reader_classification():
    fixture = Fixture("eval-test", 4, "fixture", {"staff": 9}, {
        1: {"document_id": 3, "ordinal": 2, "heading_path": ["故障"], "content": "检查 DHCP 地址池。", "classification": "public"},
    })
    case = {"expect": "answer", "type": "fact", "role": "staff", "gold": ["DHCP 地址池"]}
    result = {"answer": "检查 DHCP 地址池。 [c1]", "citations": [{"chunk_id": 1, "document_id": 3, "ordinal": 2,
                 "heading_path": ["故障"], "cmark": "c1", "snippet": "检查 DHCP 地址池。"}]}
    assert all(grade_answer(case, result, fixture).values())
    assert not grade_answer(case, {**result, "answer": result["answer"] + "费用可报销。"}, fixture)["citation_integrity"]
    private = replace(fixture, chunks={1: {**fixture.chunks[1], "classification": "confidential"}})
    assert not grade_answer(case, result, private)["citation_integrity"]


@pytest.mark.parametrize("url", ["https://example.org", "http://127.0.0.1:8000@other.org", "http://127.0.0.1:8000/path"])
def test_eval_credentials_are_restricted_to_local_origin(url):
    with pytest.raises(ValueError):
        local_url(url)

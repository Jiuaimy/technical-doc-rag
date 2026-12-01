import pytest

from app.evals.public_gold_annotations import Review, adjudicate
from app.evals.public_gold_review import review_snapshot


def report_fixture():
    return {
        "dataset_sha256": "questions", "corpus_sha256": "corpus",
        "cases": [{"id": key, "question_type": "single_fact", "question": key, "gold_answer": key, "evidence": []}
                  for key in ("a", "b", "c")],
    }


def review(report, name, *rows):
    return Review.model_validate({"schema": 1, "snapshot": review_snapshot(report), "reviewer": name,
                                  "rows": [{"id": key, "decision": decision, "note": note} for key, decision, note in rows]})


def test_agreement_is_required_and_only_disputes_can_be_adjudicated():
    report = report_fixture()
    first = review(report, "A", ("a", "accept", ""), ("b", "accept", ""), ("c", "accept", ""))
    second = review(report, "B", ("a", "accept", ""), ("b", "revise", "需要补条件"))
    combined = adjudicate(report, first, second)
    assert combined["status_counts"] == {"agreed": 1, "disagreement": 1, "pending": 1}
    assert combined["accepted"] == 1
    third = review(report, "C", ("b", "revise", "原文仅适用于特定版本"))
    assert adjudicate(report, first, second, third)["rows"][1]["decision"] == "revise"
    unrelated = review(report, "C", ("c", "accept", "核对原文"))
    with pytest.raises(ValueError, match="不一致"):
        adjudicate(report, first, second, unrelated)


def test_merge_rejects_duplicate_reviewer_and_revised_reference():
    report = report_fixture()
    first = review(report, "Ａ", ("a", "accept", ""))
    duplicate = review(report, "a", ("a", "accept", ""))
    with pytest.raises(ValueError, match="不同"):
        adjudicate(report, first, duplicate)
    second = review(report, "B", ("a", "accept", ""))
    report["cases"][0]["gold_answer"] = "修正答案"
    with pytest.raises(ValueError, match="快照"):
        adjudicate(report, first, second)

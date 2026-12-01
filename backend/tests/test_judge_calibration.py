from csv import DictReader
from json import loads

import pytest

from app.evals.judge_calibration import bias_correction, compare_reports, corrected_rate, export_blind_review, kappa, load_cases, split_metrics


def test_judge_agreement_and_bias_correction_have_defined_failure_cases():
    assert kappa([True, False], [True, False]) == 1
    assert kappa([True, False], [False, True]) == -1
    assert kappa([True, True], [True, True]) is None
    assert corrected_rate(0.65, 0.8, 0.6) == pytest.approx(0.625)
    assert corrected_rate(0.5, 0.5, 0.5) is None
    assert corrected_rate(0.9, 0.6, 0.6) == 1


def test_swapped_preference_records_a_position_conflict():
    rows = [
        {"id": "p1", "binary": [True, False], "pair": ["supported", "supported"]},
        {"id": "p2", "binary": [True, True], "pair": ["supported", "unsupported"]},
    ]
    result = split_metrics(rows)
    assert result["sensitivity"]["rate"] == 1
    assert result["specificity"]["rate"] == 0.5
    assert result["pair_first_correct"] == 2
    assert result["pair_consistent_decisive"] == 1
    assert result["review_ids"] == ["p2"]
    assert bias_correction(rows, rows)["adjusted_positive_rate"] == 0.5


def test_judge_comparison_queues_binary_and_pair_disagreement():
    metadata = {"dataset_sha256": "dataset", "prompt_version": "v1", "seed": 1, "label_source": "constructed"}
    row = {"id": "h1", "split": "heldout", "category": "condition", "binary": [True, False], "pair": ["supported", "supported"]}
    first = {**metadata, "model": {"sha256": "first"}, "rows": [row]}
    second = {**metadata, "model": {"sha256": "second"}, "rows": [{**row, "binary": [True, True], "pair": ["tie", "tie"]}]}
    result = compare_reports(first, second)
    assert result["review_queue"] == [{"id": "h1", "category": "condition", "qwen": "supported", "granite": "review", "binary_disagreement": True}]
    with pytest.raises(ValueError, match="dataset_sha256"):
        compare_reports(first, {**second, "dataset_sha256": "mismatch"})


def test_calibration_and_heldout_contains_distinct_fixture_pairs():
    cases, _ = load_cases()
    assert sum(case["split"] == "calibration" for case in cases) == 14
    assert sum(case["split"] == "heldout" for case in cases) == 12


def test_blind_review_export_keeps_labels_separate(tmp_path):
    export_blind_review(tmp_path)
    with (tmp_path / "judge-blind-review.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(DictReader(stream))
    assert len(rows) == 52 and all(not row["supported"] and "case_id" not in row for row in rows)
    key = loads((tmp_path / "judge-blind-review-key.json").read_text(encoding="utf-8"))
    assert set(key["mapping"]) == {row["review_id"] for row in rows}

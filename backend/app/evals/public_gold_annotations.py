import argparse
from collections import Counter
from pathlib import Path
from typing import Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .dataset import write_report
from .public_gold_review import render_report, review_snapshot


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    decision: Literal["accept", "revise", "reject"]
    note: str = Field(max_length=1000)

    @model_validator(mode="after")
    def require_reason(self):
        if self.decision != "accept" and not self.note:
            raise ValueError("修订或剔除必须填写理由。")
        return self


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: Literal[1] = Field(alias="schema")
    snapshot: str
    reviewer: str = Field(min_length=1, max_length=80)
    rows: list[Annotation] = Field(min_length=1)


def adjudicate(report: dict, first: Review, second: Review, third: Review | None = None) -> dict:
    snapshot = review_snapshot(report)
    cases = [row["id"] for row in report["cases"]]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("源报告没有题目或包含重复编号。")
    reviewers = (first, second) if third is None else (first, second, third)
    labels = {normalize("NFKC", review.reviewer).casefold().strip() for review in reviewers}
    if len(labels) != len(reviewers):
        raise ValueError("两份标注及仲裁必须使用不同的复核编号。")
    by_reviewer = []
    for review in reviewers:
        if review.snapshot != snapshot:
            raise ValueError("标注与当前题集及原文快照不一致。")
        indexed = {row.id: row for row in review.rows}
        if len(indexed) != len(review.rows) or not indexed.keys() <= set(cases):
            raise ValueError("标注包含未知或重复题目编号。")
        by_reviewer.append(indexed)
    left, right, *resolutions = by_reviewer
    arbitration = resolutions[0] if resolutions else {}
    disputes = {key for key in left.keys() & right.keys() if left[key].decision != right[key].decision}
    if not arbitration.keys() <= disputes or any(not row.note for row in arbitration.values()):
        raise ValueError("仲裁只接受两人意见不一致的题目，且每题必须填写理由。")

    rows = []
    for key in cases:
        submitted = [row.model_dump() for row in (left.get(key), right.get(key)) if row is not None]
        resolution = arbitration.get(key)
        if resolution is not None:
            status, decision = "adjudicated", resolution.decision
        elif key in disputes:
            status, decision = "disagreement", None
        elif len(submitted) == 2:
            status, decision = "agreed", left[key].decision
        else:
            status, decision = "pending", None
        rows.append({"id": key, "status": status, "decision": decision, "reviews": submitted,
                     "adjudication": resolution.model_dump() if resolution else None})
    return {"schema": 1, "snapshot": snapshot, "reviewers": [first.reviewer, second.reviewer],
            "adjudicator": third.reviewer if third else None, "status_counts": dict(Counter(row["status"] for row in rows)),
            "accepted": sum(row["decision"] == "accept" for row in rows), "rows": rows}


def main() -> None:
    from json import loads

    parser = argparse.ArgumentParser(description="核对两份公开黄金题标注并合并仲裁")
    parser.add_argument("report", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--adjudicator", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dispute-page", type=Path)
    args = parser.parse_args()
    report = loads(args.report.read_text(encoding="utf-8"))
    first = Review.model_validate_json(args.first.read_bytes())
    second = Review.model_validate_json(args.second.read_bytes())
    third = Review.model_validate_json(args.adjudicator.read_bytes()) if args.adjudicator else None
    result = adjudicate(report, first, second, third)
    sources = {path.resolve() for path in (args.report, args.first, args.second, args.adjudicator) if path}
    outputs = [path.resolve() for path in (args.output, args.dispute_page) if path]
    if sources.intersection(outputs) or len(outputs) != len(set(outputs)):
        parser.error("输出文件不能覆盖源报告或标注文件。")
    write_report(args.output, result)
    if args.dispute_page:
        args.dispute_page.parent.mkdir(parents=True, exist_ok=True)
        render_report(report, args.dispute_page, blind=True, disputes=result)
    print(result["status_counts"])


if __name__ == "__main__":
    main()

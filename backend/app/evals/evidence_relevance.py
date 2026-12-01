import argparse
from json import dumps, loads
from pathlib import Path

from ..retrieval.reranker import RERANK_MODEL, REVISION, render_passage, score_pairs

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(description="测量证据相关性判定的校准与留出样例")
    parser.add_argument("--threshold", type=float, required=True)
    threshold = parser.parse_args().threshold
    cases = loads((ROOT / "examples" / "evidence-relevance-cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        score, = score_pairs(case["question"], [render_passage([case["heading"]], case["snippet"])])
        results.append({**case, "score": score, "accepted": score >= threshold})
    summary = {}
    for split in ("calibration", "heldout"):
        rows = [row for row in results if row["split"] == split]
        summary[split] = {
            "true_accept": sum(row["accepted"] and row["supported"] for row in rows),
            "false_accept": sum(row["accepted"] and not row["supported"] for row in rows),
            "true_reject": sum(not row["accepted"] and not row["supported"] for row in rows),
            "false_reject": sum(not row["accepted"] and row["supported"] for row in rows),
        }
    report = {"model": RERANK_MODEL, "revision": REVISION, "threshold": threshold, "summary": summary, "cases": results}
    output = ROOT / ".corpus" / "evidence-relevance-evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

import argparse
import asyncio
from collections import Counter
from csv import DictWriter
from dataclasses import asdict
from hashlib import sha256
from json import dumps, loads
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import httpx

from .judges.llm import BINARY_PROMPT, MODELS, PAIR_PROMPT, PROMPT_VERSION, ROOT, BinaryVerdict, PairVerdict, judge, verified_weights

DATASET = ROOT / "examples" / "judge-calibration-pairs.json"
OUTPUT_DIR = ROOT / ".corpus"
SEED = 20261128
BOOTSTRAP_REPEATS = 2000


def kappa(first: list, second: list) -> float | None:
    if len(first) != len(second) or not first:
        raise ValueError("Kappa 要求非空且等长的配对标签。")
    marginal_a, marginal_b = Counter(first), Counter(second)
    observed = mean(a == b for a, b in zip(first, second, strict=True))
    expected = sum(value * marginal_b[label] for label, value in marginal_a.items()) / len(first)**2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def rate_with_ci(successes: int, total: int) -> dict:
    if total == 0:
        return {"rate": None, "wilson_95": None, "total": 0}
    p, z = successes / total, 1.959963984540054
    scale = 1 + z*z / total
    center = (p + z*z / (2 * total)) / scale
    margin = z * sqrt(p * (1 - p) / total + z*z / (4 * total*total)) / scale
    return {"rate": p, "wilson_95": [max(0, center - margin), min(1, center + margin)], "total": total, "successes": successes}


def corrected_rate(observed: float, sensitivity: float, specificity: float) -> float | None:
    youden = sensitivity + specificity - 1
    if youden <= 0:
        return None
    return min(1, max(0, (observed + specificity - 1) / youden))


def positive_rate(rows: list[dict]) -> float:
    return mean(value for row in rows for value in row["binary"])


def bias_correction(calibration: list[dict], heldout: list[dict]) -> dict:
    def estimate(cal, test):
        return corrected_rate(positive_rate(test), mean(row["binary"][0] for row in cal), mean(not row["binary"][1] for row in cal))

    raw = positive_rate(heldout)
    adjusted = estimate(calibration, heldout)
    seed = Random(SEED)
    draws = sorted(value for _ in range(BOOTSTRAP_REPEATS) if (value := estimate(
        seed.choices(calibration, k=len(calibration)), seed.choices(heldout, k=len(heldout)),
    )) is not None)
    interval = [draws[int((len(draws) - 1) * p)] for p in (0.025, 0.975)] if draws and adjusted is not None else None
    return {"raw_positive_rate": raw, "adjusted_positive_rate": adjusted, "paired_bootstrap_95": interval,
            "identifiable_bootstrap_draws": len(draws), "bootstrap_repeats": BOOTSTRAP_REPEATS, "reference_positive_rate": 0.5}


def split_metrics(rows: list[dict]) -> dict:
    positive = [row["binary"][0] for row in rows]
    negative = [row["binary"][1] for row in rows]
    pair_choices = [row["pair"] for row in rows]
    decisive = [first for first, second in pair_choices if first == second and first != "tie"]
    picks_a = [winner == order[index] for row in rows if (order := row.get("first_order"))
               for index, winner in enumerate(row["pair"]) if winner != "tie"]
    return {"pair_count": len(rows), "claim_count": len(rows) * 2,
            "sensitivity": rate_with_ci(sum(positive), len(positive)),
            "specificity": rate_with_ci(len(negative) - sum(negative), len(negative)),
            "binary_kappa": kappa([True] * len(rows) + [False] * len(rows), positive + negative),
            "pair_first_correct": sum(first == "supported" for first, _ in pair_choices),
            "pair_swapped_correct": sum(second == "supported" for _, second in pair_choices),
            "pair_consistent_correct": decisive.count("supported"), "pair_consistent_decisive": len(decisive),
            "pair_order_conflicts": sum(first != second for first, second in pair_choices),
            "position_a_share_when_decisive": rate_with_ci(sum(picks_a), len(picks_a)),
            "review_ids": [row["id"] for row in rows if row["pair"][0] != row["pair"][1] or "tie" in row["pair"]]}


def load_cases() -> tuple[list[dict], str]:
    data = DATASET.read_bytes()
    cases = loads(data)
    if (len(cases) != len({case["id"] for case in cases})
            or {case["split"] for case in cases} != {"calibration", "heldout"}
            or any(not case["evidence"] or case["supported"] == case["unsupported"] for case in cases)):
        raise ValueError("裁判样例缺少分组、证据或相异的答案。")
    return cases, sha256(data).hexdigest()


def export_blind_review(output: Path) -> None:
    cases, digest = load_cases()
    randomized = [(case, label) for case in cases for label in ("supported", "unsupported")]
    Random(SEED).shuffle(randomized)
    mapping = {}
    with (output / "judge-blind-review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = DictWriter(stream, fieldnames=["review_id", "question", "evidence", "answer", "supported", "note"])
        writer.writeheader()
        for index, (case, label) in enumerate(randomized, 1):
            review_id = f"J{index:03d}"
            mapping[review_id] = {"case_id": case["id"], "constructed_label": label}
            writer.writerow({"review_id": review_id, "question": case["question"], "evidence": "\n".join(case["evidence"]),
                             "answer": case[label], "supported": "", "note": ""})
    (output / "judge-blind-review-key.json").write_text(dumps({"dataset_sha256": digest, "mapping": mapping}, indent=2), encoding="utf-8")


async def evaluate_model(name: str) -> dict:
    model = MODELS[name]
    verified_weights(model)
    cases, digest = load_cases()
    seed = Random(SEED)
    rows = []
    started = perf_counter()
    async with httpx.AsyncClient(base_url=model.base_url, timeout=httpx.Timeout(45, connect=3), trust_env=False) as client:
        async with asyncio.timeout(30):
            while True:
                try:
                    health = await client.get(f"http://127.0.0.1:{model.port}/health", timeout=2)
                    if health.is_success and health.json().get("status") == "ok":
                        break
                    if health.status_code != 503:
                        raise ValueError(f"裁判健康检查返回 {health.status_code}。")
                except (httpx.ConnectError, httpx.TimeoutException):
                    pass
                await asyncio.sleep(0.5)
        served = (await client.get("/models")).raise_for_status().json()["data"]
        if {entry["id"] for entry in served} != {model.alias}:
            raise ValueError(f"裁判端口 {model.port} 当前运行的模型与记录不符。")
        for case in cases:
            inputs = {"question": case["question"], "evidence": case["evidence"]}
            labels = ["supported", "unsupported"]
            seed.shuffle(labels)
            binary = {}
            for label in labels:
                result = await judge(client, model, BinaryVerdict, BINARY_PROMPT, {**inputs, "answer": case[label]})
                binary[label] = result.supported
            choices = []
            for order in (labels, labels[::-1]):
                answers = {side: case[label] for side, label in zip(("A", "B"), order, strict=True)}
                result = await judge(client, model, PairVerdict, PAIR_PROMPT, {**inputs, "answers": answers})
                choices.append({"A": order[0], "B": order[1], "tie": "tie"}[result.winner])
            rows.append({"id": case["id"], "split": case["split"], "category": case["category"], "first_order": labels,
                         "binary": [binary["supported"], binary["unsupported"]], "pair": choices})
            print(f"{name} {case['id']} {len(rows)}/{len(cases)}", flush=True)
    groups = {split: [row for row in rows if row["split"] == split] for split in ("calibration", "heldout")}
    return {"dataset_sha256": digest, "label_source": "constructed_by_codex_pending_human_review", "prompt_version": PROMPT_VERSION,
            "model": asdict(model), "seed": SEED, "elapsed_seconds": round(perf_counter() - started, 2),
            "metrics": {split: split_metrics(items) for split, items in groups.items()},
            "bias_correction": bias_correction(groups["calibration"], groups["heldout"]), "rows": rows}


def compare_reports(qwen: dict, granite: dict) -> dict:
    for field in ("dataset_sha256", "prompt_version", "seed"):
        if qwen[field] != granite[field]:
            raise ValueError(f"裁判报告的 {field} 不一致。")
    groups = [{row["id"]: row for row in report["rows"] if row["split"] == "heldout"} for report in (qwen, granite)]
    if groups[0].keys() != groups[1].keys() or qwen["model"]["sha256"] == granite["model"]["sha256"]:
        raise ValueError("需要不同裁判对同一留出样例的结果。")
    left = [groups[0][key] for key in groups[0]]
    right = [groups[1][key] for key in groups[0]]

    def preference(row):
        first, second = row["pair"]
        return first if first == second and first != "tie" else "review"

    review = []
    for a, b in zip(left, right, strict=True):
        first, second = preference(a), preference(b)
        if first != second or first == "review" or a["binary"] != b["binary"]:
            review.append({"id": a["id"], "category": a["category"], "qwen": first, "granite": second,
                           "binary_disagreement": a["binary"] != b["binary"]})
    return {"dataset_sha256": qwen["dataset_sha256"], "prompt_version": qwen["prompt_version"], "label_source": qwen["label_source"],
            "heldout_pairs": len(left),
            "binary_judge_agreement_kappa": kappa([x for row in left for x in row["binary"]], [x for row in right for x in row["binary"]]),
            "pair_preference_kappa_including_review": kappa([preference(row) for row in left], [preference(row) for row in right]),
            "preference_counts": {"qwen": dict(Counter(map(preference, left))), "granite": dict(Counter(map(preference, right)))},
            "review_queue": review}


def main() -> None:
    parser = argparse.ArgumentParser(description="验证独立裁判的判断一致性、位置偏差和二分类误差")
    parser.add_argument("mode", choices=[*MODELS, "compare", "review"])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "review":
        export_blind_review(args.output_dir)
        return

    def path(name):
        return args.output_dir / f"judge-{name}.json"

    if args.mode == "compare":
        report = compare_reports(*(loads(path(name).read_text(encoding="utf-8")) for name in ("qwen", "granite")))
    else:
        report = asyncio.run(evaluate_model(args.mode))
    path(args.mode).write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps({key: value for key, value in report.items() if key != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

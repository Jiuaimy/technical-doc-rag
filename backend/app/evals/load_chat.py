"""Closed-loop load against the local API with one fresh session per question."""

import argparse
import asyncio
from collections import Counter
from json import dumps, loads
from math import ceil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from ..db.session import create_database_engine
from ..ingestion.seed_demo import DEMO_PASSWORD
from .contract_suite import grade_answer, local_url
from .dataset import load_dataset
from .fixture import ROOT, prepare_fixture

CASE_IDS = ("e17-fact", "e17-dhcp", "kfd-current", "router-password")


async def sample(client, case, fixture):
    started = perf_counter()
    result = {"id": case["id"], "outcome": "stream_incomplete"}
    try:
        async with client.stream("POST", "/api/v1/chat/completions", json={
            "question": case["question"], "session_id": str(uuid4()), "top_k": 5,
        }) as response:
            response.raise_for_status()
            event = ""
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    result.setdefault("first_event_ms", round((perf_counter() - started) * 1000))
                    event = line[7:]
                elif line.startswith("data: "):
                    payload = loads(line[6:])
                    if event == "harness_step" and payload["step_type"] == "retrieval":
                        result["retrieval_ms"] = payload["latency_ms"]
                        result["rerank"] = payload["details"]["rerank"]
                        result["recall_cache"] = payload["details"].get("recall_cache", "unavailable")
                        for name, elapsed in payload["details"].get("timings_ms", {}).items():
                            result[f"stage_{name}_ms"] = elapsed
                    elif event == "answer_done":
                        result["outcome"] = (payload.get("refusal") or {}).get("code", "answer")
                        result["quality_passed"] = all(grade_answer(case, payload, fixture).values())
                    elif event == "run_error":
                        result["outcome"] = "run_error"
    except httpx.HTTPStatusError as error:
        result["outcome"] = f"http_{error.response.status_code}"
    except (httpx.RequestError, ValueError, LookupError) as error:
        result["outcome"] = type(error).__name__
    return {**result, "complete_ms": round((perf_counter() - started) * 1000)}


def summarize(rows, seconds, concurrency):
    def percentile(field):
        values = sorted(row[field] for row in rows if row.get(field) is not None)
        return values[ceil(0.95 * len(values)) - 1] if values else None

    stages = sorted({key for row in rows for key in row if key.startswith("stage_")})
    return {"concurrency": concurrency, "requests": len(rows), "elapsed_seconds": round(seconds, 3),
            "requests_per_second": round(len(rows) / seconds, 3),
            "mean_in_flight": round(sum(row["complete_ms"] for row in rows) / (1000 * seconds), 2),
            "quality_passed": sum(row.get("quality_passed", False) for row in rows),
            "outcomes": dict(Counter(row["outcome"] for row in rows)),
            "rerank": dict(Counter(row.get("rerank", "unavailable") for row in rows)),
            "recall_cache": dict(Counter(row.get("recall_cache", "unavailable") for row in rows)),
            **{f"p95_{field}": percentile(field) for field in ("first_event_ms", "complete_ms", "retrieval_ms", *stages)}}


async def run(url, concurrency, count):
    url = local_url(url)
    cases, digest = load_dataset()
    selected = [next(case for case in cases if case["id"] == key) for key in CASE_IDS]
    engine = create_database_engine()
    try:
        fixture = await prepare_fixture(engine)
    finally:
        await engine.dispose()
    async with httpx.AsyncClient(base_url=url, timeout=45, trust_env=False) as client:
        (await client.post("/api/v1/auth/login", json={"tenant": fixture.tenant, "username": "staff", "password": DEMO_PASSWORD})).raise_for_status()
        try:
            for case in selected:
                warm = await sample(client, case, fixture)
                if not warm.get("quality_passed"):
                    raise RuntimeError(f"预热未通过：{warm}")
            results = []
            for size in concurrency:
                queue = iter([selected[index % len(selected)] for index in range(count)])

                async def worker():
                    return [await sample(client, case, fixture) for case in queue]

                started = perf_counter()
                rows = [row for chunk in await asyncio.gather(*(worker() for _ in range(size))) for row in chunk]
                metrics = summarize(rows, perf_counter() - started, size)
                results.append({"metrics": metrics, "samples": rows})
                print(dumps(metrics, ensure_ascii=False), flush=True)
            return {"dataset_sha256": digest, "fixture_sha256": fixture.digest, "cases": CASE_IDS, "rounds": results}
        finally:
            await client.post("/api/v1/auth/logout")


def main():
    parser = argparse.ArgumentParser(description="实测本地 KnowForge 并发问答")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--output", type=Path, default=ROOT / ".corpus" / "chat-load.json")
    args = parser.parse_args()
    if not all(1 <= size <= args.requests for size in args.concurrency) or args.requests % len(CASE_IDS):
        parser.error("并发须介于 1 和请求数之间，请求数须为用例数的倍数。")
    report = asyncio.run(run(args.url, args.concurrency, args.requests))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

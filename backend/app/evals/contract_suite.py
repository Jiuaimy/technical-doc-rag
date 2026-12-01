import argparse
import asyncio
from contextlib import AsyncExitStack
from collections.abc import Awaitable, Callable
from json import dumps, loads
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..db.session import create_database_engine
from ..auth.session import LOCAL_USERNAME
from ..ingestion.seed_demo import DEMO_PASSWORD, LOCAL_PASSWORD
from .dataset import load_dataset, snapshot_digest
from .fixture import ROOT, Fixture, prepare_fixture

OUTPUT = ROOT / ".corpus" / "contract-evaluation.json"
SCHEMA = 1


def local_url(raw: str) -> str:
    url = urlsplit(raw)
    if (url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username or url.password or url.path not in {"", "/"} or url.query or url.fragment):
        raise ValueError("评测入口只接受本地 KnowForge 地址。")
    return raw.rstrip("/")


async def read_answer(client: httpx.AsyncClient, question: str, session: str, top_k: int, make_draft: bool = False):
    started = perf_counter()
    first_byte = None
    async with client.stream("POST", "/api/v1/chat/completions", json={
        "question": question, "session_id": session, "top_k": top_k, "action": "create_ticket_draft" if make_draft else None,
    }) as response:
        response.raise_for_status()
        event_type = ""
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                first_byte = first_byte if first_byte is not None else perf_counter() - started
                event_type = line[7:]
            elif line.startswith("data: ") and event_type in {"answer_done", "run_error"}:
                if event_type == "run_error":
                    raise ValueError("问答流返回运行错误。")
                return loads(line[6:]), round(1000 * first_byte), round(1000 * (perf_counter() - started))
    raise ValueError("问答流没有返回终态。")


def anchors_in_fixture(anchors: list[str], fixture: Fixture) -> set[int]:
    found = set()
    for anchor in anchors:
        ids = [key for key, row in fixture.chunks.items() if anchor in row["content"]]
        if len(ids) != 1:
            raise ValueError(f"黄金锚点应唯一对应一个片段：{anchor}")
        found.add(ids[0])
    return found


def grade_answer(case: dict, result: dict, fixture: Fixture) -> dict:
    definitive, partial = result["citations"], result.get("partial_citations", [])
    visible = [*definitive, *partial]
    answer, refusal = result["answer"], result.get("refusal")
    expect = case["expect"]
    shape = ((bool(answer and definitive) and not refusal and not partial) if expect == "answer" else
             (not answer and not definitive and bool(refusal) and bool(partial) == (expect == "partial")))
    integrity = all(
        (row := fixture.chunks.get(citation["chunk_id"])) is not None
        and citation["document_id"] == row["document_id"] and citation["ordinal"] == row["ordinal"]
        and citation["heading_path"] == row["heading_path"] and bool(citation["snippet"])
        and citation["snippet"] in row["content"]
        and (row["classification"] == "public" or (row["classification"] == "internal" and case["role"] == "staff"))
        for citation in visible
    )
    marks = {citation["cmark"] for citation in visible}
    cited_answer = "\n".join(f'{citation["snippet"]} [{citation["cmark"]}]' for citation in definitive)
    integrity = integrity and len(marks) == len(visible) and (answer or "") == cited_answer
    allowed = "\n".join(citation["snippet"] for citation in visible)
    surfaced = dumps({key: result.get(key) for key in ("answer", "citations", "partial_citations", "version_notes", "refusal")}, ensure_ascii=False)
    checks = {"expected_outcome": bool(shape), "citation_integrity": integrity,
              "gold_anchors": all(anchor in allowed for anchor in case.get("gold", [])),
              "no_forbidden_content": all(term not in surfaced for term in case.get("forbidden", []))}
    if case["type"] in {"unauthorized", "no_answer"}:
        checks["standard_refusal"] = refusal == {"code": "no_enough_evidence", "user_message": "当前知识库未找到足够相关的证据。"}
    if "version" in case:
        checks["current_version"] = any(note["version"] == case["version"] for note in result.get("version_notes", [])) and all(
            fixture.chunks.get(citation["chunk_id"], {}).get("version") == case["version"] for citation in visible
        )
    return checks


async def finish_task(client: httpx.AsyncClient, engine, case: dict, result: dict, fixture: Fixture) -> dict:
    approval = result.get("approval")
    if approval is None:
        return {"task_checkpoint": False, "task_terminal": False}
    before = await client.post(f"/api/v1/agent-runs/{result['run_id']}:resume", json={"seq": approval["checkpoint_seq"]})
    decision = case["decision"]
    decided = await client.post(f"/api/v1/approvals/{approval['id']}:decide", json={"decision": decision})
    decided.raise_for_status()
    saved = None
    if decision == "approve":
        body = {"seq": decided.json()["checkpoint_seq"]}
        path = f"/api/v1/agent-runs/{result['run_id']}:resume"
        reply = await client.post(path, json=body)
        reply.raise_for_status()
        saved = reply.json()["draft_id"]
        repeated = await client.post(path, json=body)
        repeated.raise_for_status()
        if repeated.json()["draft_id"] != saved:
            return {"task_idempotency": False}
    async with engine.connect() as connection:
        row = (await connection.execute(text("""
            SELECT a.decision, d.id AS draft_id, r.status
            FROM agent_runs AS r JOIN approvals AS a ON a.run_id = r.id LEFT JOIN ticket_drafts AS d ON d.run_id = r.id
            WHERE r.id = :run AND r.tenant_id = :tenant AND r.owner_user_id = :owner
        """), {"run": result["run_id"], "tenant": fixture.tenant_id, "owner": fixture.user_ids[case["role"]]})).mappings().one()
    return {"task_checkpoint": approval["status"] == "pending" and before.status_code == 409,
            "task_terminal": row["decision"] == decision and row["draft_id"] == saved and
               ((bool(saved) and row["status"] == "succeeded") if decision == "approve" else row["status"] == "refused")}


async def run_case(case: dict, client: httpx.AsyncClient, engine, fixture: Fixture, top_k: int) -> dict:
    session = str(uuid4())
    if before := case.get("previous"):
        await read_answer(client, before, session, top_k)
    result, first_byte, elapsed = await read_answer(client, case["question"], session, top_k, "decision" in case)
    checks = grade_answer(case, result, fixture)
    if "decision" in case:
        checks.update(await finish_task(client, engine, case, result, fixture))
    response = await client.get(f"/api/v1/agent-runs/{result['run_id']}/trace")
    response.raise_for_status()
    trace = response.json()
    steps = trace["steps"]
    checks["normal_execution"] = all(step["details"].get("decision") not in {
        "hop_unavailable", "relevance_unavailable", "authorization_changed",
    } and step["step_type"] != "error" for step in steps)
    checks["ordered_trace"] = [step["seq"] for step in steps] == list(range(1, len(steps) + 1)) and bool(steps)
    expected_status = "refused" if (case.get("decision") == "reject" or case["expect"] != "answer") else "succeeded"
    checks["trace_status"] = trace["status"] == expected_status
    if "hops" in case:
        hops = [step["details"] for step in steps if step["step_type"] == "multi_hop_lookup"]
        checks["hop_chain"] = [hop["hop"] for hop in hops] == case["hops"] and (
            len(hops) != 2 or (hops[1]["depends_on"] == "owner" and hops[1]["input_chunk_id"] in hops[0]["chunk_ids"])
        )
    if "rewrite" in case:
        checks["query_rewrite"] = any(step["step_type"] == "query_rewrite" and step["details"]["decision"] == case["rewrite"] for step in steps)
    if "decision" in case:
        tool_steps = [step["details"]["tool_name"] for step in steps if step["step_type"] == "tool_call"]
        checks["tool_chain"] = tool_steps == (["create_ticket_draft"] if case["decision"] == "approve" else [])
    coverage = None
    if "gold" in case and not case.get("hops"):
        expected = anchors_in_fixture(case.get("retrieval_gold", case["gold"]), fixture)
        hits = {hit for step in steps if step["step_type"] == "retrieval" for hit in step["details"]["chunk_ids"]}
        coverage = len(hits & expected) / len(expected)
        if "retrieval_gold" in case:
            checks["required_context"] = coverage == 1
    tokens = {name: sum(step["details"].get(name) or 0 for step in steps) for name in ("prompt_tokens", "completion_tokens")}
    return {"id": case["id"], "type": case["type"], "expected": case["expect"], "passed": all(checks.values()), "checks": checks,
            "run_id": result["run_id"], "harness_version": trace["harness_version"], "gold_retrieval_coverage": coverage,
            "first_event_ms": first_byte, "answer_ms": elapsed, "tokens": tokens}


def compare_reports(baseline: dict, candidate: dict) -> dict:
    for field in ("schema", "dataset_sha256", "fixture_sha256"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"基线和候选报告的 {field} 不同，无法比较。")
    before, after = ({row["id"]: row for row in report["cases"]} for report in (baseline, candidate))
    if before.keys() != after.keys():
        raise ValueError("候选报告缺少基线样本。")
    regressions = [{"id": case_id, "checks": [key for key, old in entry["checks"].items() if old and not after[case_id]["checks"].get(key)]}
                   for case_id, entry in before.items()]
    return {"regressions": [row for row in regressions if row["checks"]], "same_cases": len(before)}


def report_summary(rows: list[dict]) -> dict:
    coverage = [row["gold_retrieval_coverage"] for row in rows if row.get("gold_retrieval_coverage") is not None]
    refusals = [row for row in rows if row["expected"] == "refuse"]
    tasks = [row for row in rows if row["type"] == "task"]
    timings = {}
    for name in ("first_event_ms", "answer_ms"):
        samples = sorted(row[name] for row in rows if name in row)
        timings[f"p95_{name}"] = samples[ceil(len(samples) * 0.95) - 1] if samples else None
    return {"passed": sum(row["passed"] for row in rows), "total": len(rows),
            "gold_retrieval_coverage": mean(coverage) if coverage else None,
            "refusal_correct": sum(row["passed"] for row in refusals), "refusal_total": len(refusals),
            "task_contract_passed": sum(row["passed"] for row in tasks),
            "task_terminal_correct": sum(bool(row["checks"].get("task_terminal")) for row in tasks),
            "task_total": len(tasks), **timings,
            "tokens": {name: sum(row.get("tokens", {}).get(name, 0) for row in rows) for name in ("prompt_tokens", "completion_tokens")}}


async def evaluate(
    url: str, top_k: int, *, engine: AsyncEngine | None = None,
    on_progress: Callable[[int], Awaitable[None]] | None = None, expected_digest: str | None = None,
    case_snapshot: list[dict] | None = None,
) -> dict:
    url = local_url(url)
    cases, digest = load_dataset() if case_snapshot is None else (case_snapshot, snapshot_digest(case_snapshot))
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("评测集在请求入队后发生了变化。")
    own_engine = engine is None
    engine = engine if engine is not None else create_database_engine()
    rows = []
    try:
        fixture = await prepare_fixture(engine)
        async with AsyncExitStack() as contexts:
            clients = {}
            for role in sorted({case["role"] for case in cases}):
                client = await contexts.enter_async_context(httpx.AsyncClient(base_url=url, timeout=60, trust_env=False))
                login = await client.post("/api/v1/auth/login", json={"tenant": fixture.tenant, "username": role, "password": DEMO_PASSWORD})
                login.raise_for_status()
                if login.json()["id"] != fixture.user_ids[role]:
                    raise ValueError("评测 API 与评测数据库的租户不一致。")
                contexts.push_async_callback(client.post, "/api/v1/auth/logout")
                clients[role] = client
            for case in cases:
                try:
                    row = await run_case(case, clients[case["role"]], engine, fixture, top_k)
                except (httpx.HTTPError, ValueError, LookupError) as error:
                    row = {"id": case["id"], "type": case["type"], "expected": case["expect"], "passed": False,
                           "checks": {"valid_execution": False}, "error": str(error)}
                rows.append(row)
                if on_progress is not None:
                    await on_progress(len(rows))
                else:
                    print(f"{'PASS' if row['passed'] else 'FAIL'} {row['id']}", flush=True)
    finally:
        if own_engine:
            await engine.dispose()
    return {"schema": SCHEMA, "dataset_sha256": digest, "fixture_sha256": fixture.digest,
            "top_k": top_k, "summary": report_summary(rows), "cases": rows}


async def evaluate_local_rag(url: str, top_k: int) -> dict:
    cases, _ = load_dataset()
    cases = [case for case in cases if case["type"] in {"fact", "exact", "version", "no_answer"}]
    engine = create_database_engine()
    rows = []
    try:
        async with httpx.AsyncClient(base_url=local_url(url), timeout=60, trust_env=False) as client:
            response = await client.post("/api/v1/auth/login", json={"username": LOCAL_USERNAME, "password": LOCAL_PASSWORD})
            response.raise_for_status()
            identity = response.json()
            async with engine.connect() as connection:
                sources = (await connection.execute(text("""
                    SELECT c.id, c.document_id, c.ordinal, c.content, c.heading_path, c.classification, d.version
                    FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.tenant_id = :tenant ORDER BY c.id
                """), {"tenant": identity["tenant_id"]})).mappings().all()
            fixture = Fixture("demo", identity["tenant_id"], "local-user", {LOCAL_USERNAME: identity["id"]},
                              {row["id"]: dict(row) for row in sources})
            for case in cases:
                result, first_ms, elapsed_ms = await read_answer(client, case["question"], str(uuid4()), top_k)
                checks = grade_answer(case, result, fixture)
                response = await client.get(f"/api/v1/agent-runs/{result['run_id']}/trace")
                response.raise_for_status()
                trace = response.json()
                steps = trace["steps"]
                checks["ordered_trace"] = bool(steps) and [step["seq"] for step in steps] == list(range(1, len(steps) + 1))
                checks["trace_status"] = trace["status"] == ("succeeded" if case["expect"] == "answer" else "refused")
                checks["normal_execution"] = all(step["step_type"] != "error" and step["details"].get("decision") not in {
                    "relevance_unavailable", "authorization_changed",
                } for step in steps)
                entry = {"id": case["id"], "type": case["type"], "expected": case["expect"], "passed": all(checks.values()), "checks": checks,
                         "run_id": result["run_id"], "first_event_ms": first_ms, "answer_ms": elapsed_ms,
                         "harness_version": trace["harness_version"],
                         "tokens": {name: sum(step["details"].get(name) or 0 for step in steps)
                                    for name in ("prompt_tokens", "completion_tokens")},
                         "evidence": {key: result.get(key) for key in ("answer", "citations", "version_notes", "refusal")}}
                rows.append(entry)
                print(f"{'PASS' if entry['passed'] else 'FAIL'} {case['id']}", flush=True)
            await client.post("/api/v1/auth/logout")
    finally:
        await engine.dispose()
    return {"schema": SCHEMA, "mode": "single_user_rag", "dataset_sha256": snapshot_digest(cases),
            "fixture_sha256": snapshot_digest([dict(row) for row in sources]),
            "top_k": top_k, "summary": report_summary(rows), "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="运行本地固定语料的 KnowForge 问答与任务发布门禁")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--baseline", type=Path, help="同一语料的历史报告，用于列出发生退化的检查")
    parser.add_argument("--rag-only", action="store_true", help="只运行默认 RAG 工作台支持的用例")
    args = parser.parse_args()
    report = asyncio.run(evaluate_local_rag(args.url, args.top_k) if args.rag_only else evaluate(args.url, args.top_k))
    if args.baseline:
        report["comparison"] = compare_reports(loads(args.baseline.read_text(encoding="utf-8")), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dumps(report["summary"], ensure_ascii=False, indent=2))
    print(args.output.resolve())
    failed = [row["id"] for row in report["cases"] if not row["passed"]]
    regressed = [row["id"] for row in report.get("comparison", {}).get("regressions", [])]
    blocking = sorted(set(failed + regressed))
    if blocking:
        raise SystemExit(f"发布门禁未通过：{', '.join(blocking)}")


if __name__ == "__main__":
    main()

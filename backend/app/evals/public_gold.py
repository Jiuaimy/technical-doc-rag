import argparse
import asyncio
from collections import Counter, defaultdict
from collections.abc import Sequence
from hashlib import sha256
from json import dumps, loads
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from sqlalchemy import text

from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from ..db.session import create_database_engine
from ..ingestion.kubernetes_corpus import REVISION
from ..ingestion.seed_demo import DEMO_PASSWORD
from .contract_suite import grade_answer, local_url, read_answer
from .dataset import question_key, snapshot_digest, write_report
from .fixture import Fixture
from .kubernetes_retrieval import ROOT, public_corpus_scope
from .public_gold_review import render_report


DATASET = ROOT / "examples" / "kubernetes-gold-candidates.json"
SOURCE_BASE = f"https://github.com/kubernetes/website/blob/{REVISION}/content/zh-cn/docs/"


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)
    anchor: str = Field(min_length=5)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^kb-\d{2,3}$")
    question_type: Literal["single_fact", "exact_match", "cross_document", "no_answer"]
    question: str = Field(min_length=1, max_length=500)
    gold_answer: str = Field(min_length=1)
    gold: list[Reference]

    @model_validator(mode="after")
    def check_references(self):
        paths = {ref.path for ref in self.gold}
        for path in paths:
            parsed = PurePosixPath(path)
            if parsed.parts[:1] != ("concepts",) or ".." in parsed.parts or parsed.suffix != ".md" or parsed.as_posix() != path:
                raise ValueError("invalid source path")
        count = {"single_fact": 1, "exact_match": 1, "cross_document": 2, "no_answer": 0}[self.question_type]
        if len(self.gold) != count or len(paths) != count:
            raise ValueError("each required fact must have its own source")
        return self


def load_cases(paths: Sequence[Path] = (DATASET,)) -> tuple[list[Case], str]:
    if not paths:
        raise ValueError("至少需要一个候选题文件。")
    files = [path.read_bytes() for path in paths]
    adapter = TypeAdapter(list[Case])
    cases = [case for raw in files for case in adapter.validate_json(raw)]
    if not cases or len({case.id for case in cases}) != len(cases) or len({question_key(case.question) for case in cases}) != len(cases):
        raise ValueError("public gold set is empty or has duplicate IDs or questions")
    digest = sha256(files[0]).hexdigest() if len(files) == 1 else snapshot_digest([case.model_dump() for case in cases])
    return cases, digest


def resolve_reference(reference: Reference, sources) -> dict:
    uri = SOURCE_BASE + quote(reference.path)
    matches = sorted(row["chunk_id"] for row in sources.get(uri, ()) if reference.anchor in row["content"])
    if not matches:
        raise ValueError(f"未在已发布的公开原文找到锚点：{reference.path} · {reference.anchor}")
    return {"source_uri": uri, "anchor": reference.anchor, "chunk_ids": matches}


async def read_snapshot(connection):
    identity, corpus = await public_corpus_scope(connection)
    result = await connection.execute(visible_query(f"""
        WITH {VISIBLE_CHUNKS}
        SELECT id AS chunk_id, document_id, ordinal, heading_path, content, classification, source_uri
        FROM visible_chunks WHERE classification = 'public' AND source_uri LIKE :prefix
        ORDER BY source_uri, ordinal, id
    """), {"tenant_id": identity.tenant_id, "user_id": identity.id, "prefix": SOURCE_BASE + "%"})
    chunks = {row["chunk_id"]: dict(row) for row in result.mappings()}
    if len(chunks) != corpus.chunks:
        raise ValueError("部分语料不属于锁定提交或当前账号不可见。")
    digest = snapshot_digest([{key: row[key] for key in ("source_uri", "ordinal", "content", "heading_path")} for row in chunks.values()])
    return Fixture("corpus", identity.tenant_id, digest, {"corpus-reader": identity.id}, chunks), dict(corpus._mapping)


async def load_snapshot():
    engine = create_database_engine()
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            return await read_snapshot(connection)
    finally:
        await engine.dispose()


def grade(case: Case, result: dict, fixture: Fixture, references: list[dict]) -> dict:
    refusal = case.question_type == "no_answer"
    checks = grade_answer({"expect": "refuse" if refusal else "answer", "type": case.question_type, "role": "staff"}, result, fixture)
    citations = result["citations"]
    checks["gold_anchors"] = all(any(
        citation["chunk_id"] in ref["chunk_ids"] and ref["anchor"] in citation["snippet"]
        for citation in citations
    ) for ref in references)
    checks["source_links"] = all(
        (row := fixture.chunks.get(citation["chunk_id"])) is not None and citation.get("source_uri") == row["source_uri"]
        for citation in (*citations, *result.get("partial_citations", []))
    )
    return checks


def diagnosis(entry: dict, trace: dict, fixture: Fixture | None = None) -> str:
    if entry["passed"]:
        return "passed"
    if not entry["checks"]["citation_integrity"] or not entry["checks"]["source_links"]:
        return "citation_integrity"
    if not entry["evidence"]:
        return "unexpected_answer_or_refusal"
    lookup = next((step for step in trace["steps"] if step["step_type"] == "retrieval"), None)
    if lookup is not None:
        picked = set(lookup["details"]["chunk_ids"])
        stages = {
            "candidate_spans": "retrieval", "supported_spans": "evidence_relevance", "model_input_spans": "llm_call",
        }
        observed = {key: next((step["details"][key] for step in trace["steps"]
                              if step["step_type"] == kind and key in step["details"]), None)
                    for key, kind in stages.items()}
    else:
        branches = {step["details"].get("hop"): step["details"] for step in trace["steps"]
                    if step["step_type"] == "multi_hop_lookup" and "retrieved_chunk_ids" in step["details"]}
        if set(branches) != {"branch_1", "branch_2"}:
            return "multi_hop_or_routing"
        picked = {chunk_id for branch in branches.values() for chunk_id in branch["retrieved_chunk_ids"]}
        observed = {key: [span for branch in branches.values() for span in branch[key]]
                    for key in ("candidate_spans", "supported_spans", "model_input_spans")
                    if all(key in branch for branch in branches.values())}
    if any(not picked.intersection(reference["chunk_ids"]) for reference in entry["evidence"]):
        return "gold_missing_from_retrieval"
    if fixture is not None:
        stage_keys = (
            ("candidate_spans", "gold_missing_from_candidate_spans"),
            ("supported_spans", "gold_filtered_by_relevance"),
            ("model_input_spans", "gold_missing_from_model_input"),
        )
        for key, failure in stage_keys:
            spans = observed.get(key)
            if spans is not None and any(not span_covers(reference, spans, fixture) for reference in entry["evidence"]):
                return failure
        if observed.get("model_input_spans") is not None:
            return "gold_model_input_not_cited"
    return "gold_retrieved_but_not_cited"


def span_covers(reference: dict, spans: list[dict], fixture: Fixture) -> bool:
    for span in spans:
        chunk_id = span["chunk_id"]
        if chunk_id not in reference["chunk_ids"] or chunk_id not in fixture.chunks:
            continue
        start, length = span["start"], span["length"]
        content = fixture.chunks[chunk_id]["content"]
        if 0 <= start < start + length <= len(content) and reference["anchor"] in content[start:start + length]:
            return True
    return False


def comparison(baseline: dict, candidate: dict) -> dict:
    for key in ("dataset_sha256", "corpus_sha256"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"评测基线与本次报告的 {key} 不同。")
    old = {row["id"]: row["passed"] for row in baseline["cases"]}
    new = {row["id"]: row["passed"] for row in candidate["cases"]}
    if old.keys() != new.keys():
        raise ValueError("评测基线与本次题目编号不同。")
    return {
        "fixed": sorted(key for key in old if new[key] and not old[key]),
        "regressions": sorted(key for key in old if old[key] and not new[key]),
    }


async def evaluate(
    url: str, check_only: bool, output: Path | None = None, baseline: dict | None = None, resume: bool = False,
    paths: Sequence[Path] = (DATASET,),
) -> None:
    cases, dataset_sha = load_cases(paths)
    fixture, corpus = await load_snapshot()
    sources = defaultdict(list)
    for row in fixture.chunks.values():
        sources[row["source_uri"]].append(row)
    examples = []
    errors = []
    for case in cases:
        entry = case.model_dump(exclude={"gold"})
        references = []
        for reference in case.gold:
            try:
                references.append(resolve_reference(reference, sources))
            except ValueError as error:
                errors.append(f"{case.id} · {error}")
        examples.append({**entry, "evidence": references, "review_status": "pending_human_review"})
    if errors:
        raise SystemExit("\n".join(errors))
    output = output or ROOT / ".corpus" / ("public-gold-anchors.json" if check_only else "public-gold-api.json")
    checkpoint = output.with_suffix(".partial.json")
    report = {
        "dataset_sha256": dataset_sha, "corpus_sha256": fixture.digest, "corpus_revision": REVISION, "corpus": corpus,
        "case_counts": Counter(case.question_type for case in cases), "resolved_references": sum(len(entry["evidence"]) for entry in examples),
        "mode": "anchors" if check_only else "api", "cases": examples,
    }
    if not check_only:
        url = local_url(url)
        report["api_url"] = url
        harness_version = None
        if resume or checkpoint.exists():
            if not resume:
                raise ValueError("检测到未完成的评测。请添加 --resume 或换一个输出文件。")
            saved = loads(checkpoint.read_text(encoding="utf-8"))
            if any(saved.get(key) != value for key, value in (
                ("dataset_sha256", dataset_sha), ("corpus_sha256", fixture.digest), ("api_url", url),
            )):
                raise ValueError("断点的题集、语料快照或 API 地址已变化。")
            done = saved["cases"]
            if len(done) > len(examples) or any(
                original["id"] != recovered.get("id") or "passed" not in recovered
                for original, recovered in zip(examples, done)
            ):
                raise ValueError("断点题目顺序或运行状态无效。")
            examples[:len(done)] = done
            versions = {row["harness_version"] for row in done if "harness_version" in row}
            if len(versions) > 1:
                raise ValueError("断点包含多份 Harness 版本。")
            harness_version = next(iter(versions), None)
            print(f"Resume {len(done)}/{len(examples)}", flush=True)
        if baseline is not None and (
            baseline.get("mode") != "api" or baseline.get("dataset_sha256") != dataset_sha
            or baseline.get("corpus_sha256") != fixture.digest
            or {row["id"] for row in baseline["cases"]} != {case.id for case in cases}
        ):
            raise ValueError("基线需要相同题目和语料的 API 报告。")
        async with httpx.AsyncClient(base_url=url, timeout=60, trust_env=False) as client:
            response = await client.post("/api/v1/auth/login", json={"tenant": "corpus", "username": "corpus-reader", "password": DEMO_PASSWORD})
            response.raise_for_status()
            if response.json()["id"] != fixture.user_ids["corpus-reader"]:
                raise ValueError("评测数据库与 API 未指向同一语料身份。")
            for index, (case, entry) in enumerate(zip(cases, examples, strict=True)):
                if "passed" in entry:
                    continue
                try:
                    result, first_ms, elapsed_ms = await read_answer(client, case.question, str(uuid4()), 5)
                    checks = grade(case, result, fixture, entry["evidence"])
                    entry.update(passed=all(checks.values()), checks=checks, run_id=result["run_id"],
                                 first_event_ms=first_ms, answer_ms=elapsed_ms, answer=result["answer"],
                                 refusal=result["refusal"], citations=result["citations"], partial_citations=result["partial_citations"])
                    trace_response = await client.get(f"/api/v1/agent-runs/{result['run_id']}/trace")
                    trace_response.raise_for_status()
                    trace = trace_response.json()
                    version = trace["harness_version"]
                    if harness_version is not None and version != harness_version:
                        raise RuntimeError("问答服务版本变化，请使用新文件重新发起评测。")
                    harness_version = version
                    lexical = sorted({step["details"]["lexical"] for step in trace["steps"] if step["details"].get("lexical")})
                    entry.update(harness_version=version, diagnosis=diagnosis(entry, trace, fixture), lexical=lexical)
                except (httpx.HTTPError, ValueError) as error:
                    entry.update(passed=False, error=str(error), diagnosis="execution_error")
                write_report(checkpoint, {"dataset_sha256": dataset_sha, "corpus_sha256": fixture.digest,
                                          "api_url": url, "cases": examples[:index + 1]})
                print(f"{entry['id']} · {'PASS' if entry['passed'] else 'FAIL'}", flush=True)
            await client.post("/api/v1/auth/logout")
        report["passed"] = sum(entry["passed"] for entry in examples)
        report["total"] = len(examples)
        report["harness_version"] = harness_version
        report["diagnoses"] = Counter(entry["diagnosis"] for entry in examples)
        if baseline is not None:
            report["comparison"] = comparison(baseline, report)
    write_report(checkpoint if not check_only else output, report)
    if not check_only:
        checkpoint.replace(output)
    render_report(report, output.with_suffix(".html"))
    print(dumps({key: value for key, value in report.items() if key != "cases"}, ensure_ascii=False))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核对或实跑 Kubernetes 黄金题候选集")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", action="append", type=Path, help="候选题 JSON，可重复指定以合并批次")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.check_only and (args.baseline or args.resume):
        parser.error("--baseline and --resume require an API run")
    if args.dataset and args.output is None:
        parser.error("--dataset requires --output to identify the batch report")
    baseline = loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    asyncio.run(evaluate(args.url, args.check_only, args.output, baseline, args.resume, args.dataset or (DATASET,)))

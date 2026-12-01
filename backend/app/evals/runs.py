import asyncio
import os
from logging import getLogger
from json import dumps, loads
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = getLogger(__name__)
MAX_ATTEMPTS = 2


class LeaseLost(RuntimeError):
    pass


async def claim_eval(engine: AsyncEngine):
    async with engine.begin() as connection:
        if not await connection.scalar(text("SELECT pg_try_advisory_xact_lock(75101629)")):
            return None
        await connection.execute(text("""
            UPDATE eval_runs SET status = 'failed', error_code = 'worker_timeout', finished_at = now(),
                lease_token = NULL, lease_until = NULL
            WHERE status = 'running' AND lease_until <= now() AND attempts >= :max_attempts
        """), {"max_attempts": MAX_ATTEMPTS})
        statement = text("""
            WITH candidate AS (
                SELECT id FROM eval_runs
                WHERE status = 'running' AND lease_until <= now()
                ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED
            ), next_run AS (
                SELECT id FROM candidate
                UNION ALL
                SELECT id FROM (
                    SELECT id FROM eval_runs WHERE status = 'queued' AND NOT EXISTS (
                        SELECT 1 FROM eval_runs WHERE status = 'running'
                    ) ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED
                ) AS queued
            )
            UPDATE eval_runs AS r SET status = 'running', lease_token = :lease, lease_until = now() + interval '3 minutes',
                started_at = now(), cases_done = 0, attempts = attempts + 1
            FROM next_run WHERE r.id = next_run.id
            RETURNING r.id, r.tenant_id, r.requested_by, r.top_k, r.baseline_id, r.dataset_sha256, r.case_count, r.lease_token,
                CAST(r.case_snapshot AS text) AS case_snapshot
        """)
        return (await connection.execute(statement, {"lease": uuid4()})).mappings().first()


async def save_progress(engine: AsyncEngine, job, done: int) -> None:
    async with engine.begin() as connection:
        result = await connection.scalar(text("""
            UPDATE eval_runs SET cases_done = :done
            WHERE id = :id AND status = 'running' AND lease_token = :lease AND lease_until > now()
            RETURNING id
        """), {"done": done, "id": job["id"], "lease": job["lease_token"]})
        if result is None:
            raise LeaseLost


async def finish_eval(engine: AsyncEngine, job, report: dict | None, *, error_code: str | None = None) -> bool:
    passed = None
    if report is not None:
        if len(report["cases"]) != job["case_count"] or report["dataset_sha256"] != job["dataset_sha256"]:
            return await finish_eval(engine, job, None, error_code="dataset_changed")
        passed = report["summary"]["passed"] == job["case_count"] and not report.get("comparison", {}).get("regressions")
        report = {**report, "cases": [{key: value for key, value in row.items() if key not in {"error", "run_id"}} for row in report["cases"]]}
    async with engine.begin() as connection:
        result = await connection.scalar(text("""
            UPDATE eval_runs SET status = :status, gate_passed = :passed, report = CAST(:report AS jsonb),
                cases_done = CASE WHEN :status = 'completed' THEN case_count ELSE cases_done END,
                lease_token = NULL, lease_until = NULL, finished_at = now(), error_code = :error_code
            WHERE id = :id AND status = 'running' AND lease_token = :lease AND lease_until > now()
            RETURNING id
        """), {"status": "completed" if report is not None else "failed", "passed": passed,
                 "report": dumps(report) if report is not None else None, "error_code": error_code,
                 "id": job["id"], "lease": job["lease_token"]})
    return result is not None


async def process_eval(engine: AsyncEngine) -> bool:
    from .contract_suite import compare_reports, evaluate
    from .dataset import load_dataset, snapshot_digest
    from .fixture import valid_public_anchor

    job = await claim_eval(engine)
    if job is None:
        return False
    try:
        async with engine.connect() as connection:
            manager = await connection.scalar(text("""
                SELECT id FROM users WHERE id = :user_id AND tenant_id = :tenant_id
                    AND role = 'platform_admin' AND status = 'active'
            """), {"user_id": job["requested_by"], "tenant_id": job["tenant_id"]})
            baseline = None
            if job["baseline_id"] is not None:
                baseline = await connection.scalar(text("""
                    SELECT CAST(report AS text) FROM eval_runs WHERE id = :id AND tenant_id = :tenant_id AND status = 'completed'
                """), {"id": job["baseline_id"], "tenant_id": job["tenant_id"]})
        if manager is None:
            await finish_eval(engine, job, None, error_code="permission_changed")
            return True
        if job["baseline_id"] is not None and baseline is None:
            await finish_eval(engine, job, None, error_code="baseline_mismatch")
            return True
        snapshot = loads(job["case_snapshot"]) if job["case_snapshot"] is not None else None
        digest = load_dataset()[1] if snapshot is None else snapshot_digest(snapshot)
        invalid_anchor = snapshot is not None and any(
            not valid_public_anchor(anchor) for case in snapshot
            if case["id"].startswith(("feedback-", "execution-")) for anchor in case.get("gold", [])
        )
        if digest != job["dataset_sha256"] or invalid_anchor:
            await finish_eval(engine, job, None, error_code="dataset_changed")
            return True
        async with asyncio.timeout(150):
            report = await evaluate(os.getenv("KNOWFORGE_EVAL_API_URL", "http://127.0.0.1:8000"), job["top_k"],
                                    engine=engine, expected_digest=job["dataset_sha256"],
                                    case_snapshot=snapshot,
                                    on_progress=lambda done: save_progress(engine, job, done))
            if baseline is not None:
                try:
                    report["comparison"] = compare_reports(loads(baseline), report)
                except ValueError:
                    await finish_eval(engine, job, None, error_code="baseline_mismatch")
                    return True
            await finish_eval(engine, job, report)
    except LeaseLost:
        logger.info("Evaluation %s lost its lease", job["id"])
    except TimeoutError:
        await finish_eval(engine, job, None, error_code="worker_timeout")
    except Exception as error:
        logger.warning("Evaluation %s failed: %s", job["id"], type(error).__name__)
        await finish_eval(engine, job, None, error_code="evaluation_failed")
    return True

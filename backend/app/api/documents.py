from datetime import date, datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ..auth.session import KnowledgeUser, Principal
from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from ..ingestion.uploads import Classification, enqueue_uploads, read_uploads

router = APIRouter(prefix="/api/v1", tags=["documents"])
DocumentId = Annotated[int, Path(ge=1, le=2**63 - 1)]
Status = Literal["draft", "active", "archived", "abolished"]

MANAGED_DOCUMENT = """
    d.tenant_id = :tenant_id AND d.owner_dept = :dept
    AND (d.initial_classification IN ('public', 'internal') OR d.created_by = :user_id)
    AND EXISTS (
        SELECT 1 FROM users AS manager WHERE manager.id = :user_id AND manager.tenant_id = d.tenant_id
            AND manager.status = 'active' AND manager.role = 'dept_admin' AND manager.dept_code = d.owner_dept
    )
"""


def department_manager(user: KnowledgeUser) -> Principal:
    if user.role != "dept_admin" or not user.dept_code:
        raise HTTPException(403, "此操作需要部门管理员权限。")
    return user


Manager = Annotated[Principal, Depends(department_manager)]


class UploadReceipt(BaseModel):
    document_id: int
    task_id: UUID
    ingestion_status: str
    duplicate: bool


class DocumentEntry(BaseModel):
    id: int
    title: str
    source_name: str | None
    source_uri: str | None
    owner_dept: str | None
    version: str | None
    series_key: str | None
    superseded: bool
    status: Status
    effective_at: date | None
    expire_at: date | None
    lifecycle_version: int
    source_priority: int
    classification: Classification | None
    ingestion_status: str
    error_code: str | None
    chunk_count: int
    can_manage: bool


class DocumentPage(BaseModel):
    items: list[DocumentEntry]
    page: int
    has_more: bool


class LifecycleUpdate(BaseModel):
    status: Literal["active", "archived", "abolished"]
    lifecycle_version: int = Field(ge=1, le=2**31 - 1)


class SourcePriorityUpdate(BaseModel):
    source_priority: int = Field(ge=0, le=2, strict=True)
    lifecycle_version: int = Field(ge=1, le=2**31 - 1, strict=True)


class GrantUpdate(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    effect: Literal["allow", "deny", "remove"]
    expires_at: datetime | None = None


def scope_for(user: Principal) -> dict:
    return {"tenant_id": user.tenant_id, "user_id": user.id, "dept": user.dept_code}


@router.post("/documents", status_code=202)
async def upload_document(request: Request, user: Manager) -> UploadReceipt:
    uploads = await read_uploads(request, batch=False)
    return UploadReceipt.model_validate((await enqueue_uploads(request.app.state.engine, user, uploads))[0])


@router.post("/documents:batch_ingest", status_code=202)
async def upload_batch(request: Request, user: Manager) -> list[UploadReceipt]:
    uploads = await read_uploads(request, batch=True)
    return [UploadReceipt.model_validate(job) for job in await enqueue_uploads(request.app.state.engine, user, uploads)]


@router.get("/documents")
async def list_documents(
    request: Request, response: Response, user: KnowledgeUser,
    page: Annotated[int, Query(ge=1, le=100_000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> DocumentPage:
    async with request.app.state.engine.connect() as connection:
        result = await connection.execute(visible_query(f"""
            WITH {VISIBLE_CHUNKS}, visible_counts AS (
                SELECT document_id, count(*) AS chunk_count FROM visible_chunks GROUP BY document_id
            ), eligible AS (
                SELECT d.*, coalesce(({MANAGED_DOCUMENT}), false) AS can_manage,
                    coalesce(v.chunk_count, 0) AS visible_count
                FROM documents AS d LEFT JOIN visible_counts AS v ON v.document_id = d.id
                WHERE d.tenant_id = :tenant_id
            )
            SELECT e.id, e.title, e.source_name, e.source_uri, e.owner_dept, e.version, e.status, e.effective_at, e.expire_at,
                e.lifecycle_version, e.source_priority, e.can_manage,
                CASE WHEN e.can_manage THEN e.series_key END AS series_key,
                (e.can_manage AND e.series_key IS NOT NULL AND EXISTS (SELECT 1 FROM dated_documents AS d WHERE d.id = e.id)
                    AND NOT EXISTS (SELECT 1 FROM current_documents AS d WHERE d.id = e.id)) AS superseded,
                CASE WHEN e.can_manage THEN e.initial_classification END AS classification,
                CASE WHEN e.can_manage THEN j.error_code END AS error_code,
                coalesce(j.status, 'ready') AS ingestion_status,
                CASE WHEN e.can_manage THEN (SELECT count(*) FROM chunks AS c WHERE c.document_id = e.id)
                    ELSE e.visible_count END AS chunk_count
            FROM eligible AS e LEFT JOIN ingest_jobs AS j ON j.document_id = e.id
            WHERE e.can_manage OR e.visible_count > 0
            ORDER BY e.id DESC LIMIT :limit OFFSET :offset
        """), {**scope_for(user), "limit": page_size + 1, "offset": (page - 1) * page_size})
        rows = result.mappings().all()
    response.headers["Cache-Control"] = "no-store"
    return DocumentPage(items=[DocumentEntry.model_validate(row) for row in rows[:page_size]], page=page, has_more=len(rows) > page_size)


async def lock_managed_document(connection: AsyncConnection, document_id: int, user: Principal):
    result = await connection.execute(text(f"""
        SELECT d.status, d.lifecycle_version, d.source_priority, d.expire_at, j.status AS job_status
        FROM documents AS d LEFT JOIN ingest_jobs AS j ON j.document_id = d.id
        WHERE d.id = :document_id AND {MANAGED_DOCUMENT} FOR UPDATE OF d
    """), {**scope_for(user), "document_id": document_id})
    document = result.mappings().first()
    if document is None:
        raise HTTPException(404, "没有找到该可管理的文档。")
    return document


async def change_status(request: Request, user: Principal, document_id: int, update: LifecycleUpdate) -> dict:
    async with request.app.state.engine.begin() as connection:
        current = await lock_managed_document(connection, document_id, user)
        if current["lifecycle_version"] != update.lifecycle_version:
            raise HTTPException(409, "文档状态已变化，请刷新后重试。")
        if current["status"] == update.status:
            return {"status": update.status, "lifecycle_version": update.lifecycle_version}
        if current["status"] == "abolished":
            raise HTTPException(409, "已废止的文档不能重新发布或归档。")
        if update.status == "active":
            if current["job_status"] not in (None, "ready"):
                raise HTTPException(409, "向量索引就绪后才能发布。")
            if current["expire_at"] and current["expire_at"] <= datetime.now(timezone.utc).date():
                raise HTTPException(409, "已经失效的文档不能发布。")
        row = (await connection.execute(text("""
            UPDATE documents SET status = :status, lifecycle_version = lifecycle_version + 1
            WHERE id = :id RETURNING status, lifecycle_version
        """), {"id": document_id, "status": update.status})).mappings().one()
    return dict(row)


@router.patch("/documents/{document_id}/status")
async def update_status(document_id: DocumentId, body: LifecycleUpdate, request: Request, user: Manager) -> dict:
    return await change_status(request, user, document_id, body)


@router.patch("/documents/{document_id}/source-priority")
async def update_source_priority(document_id: DocumentId, body: SourcePriorityUpdate, request: Request, user: Manager) -> SourcePriorityUpdate:
    async with request.app.state.engine.begin() as connection:
        current = await lock_managed_document(connection, document_id, user)
        if current["lifecycle_version"] != body.lifecycle_version:
            raise HTTPException(409, "文档已变化，请刷新后重试。")
        if current["status"] == "abolished":
            raise HTTPException(409, "已废止文档无法修改来源优先级。")
        if current["source_priority"] == body.source_priority:
            return body
        revision = body.lifecycle_version + 1
        await connection.execute(text("""
            UPDATE documents SET source_priority = :priority, lifecycle_version = :revision WHERE id = :id
        """), {"priority": body.source_priority, "revision": revision, "id": document_id})
        await connection.execute(text("""
            INSERT INTO source_priority_changes (document_id, lifecycle_version, previous_priority, source_priority, changed_by)
            VALUES (:id, :revision, :previous, :priority, :actor)
        """), {"id": document_id, "revision": revision, "previous": current["source_priority"],
               "priority": body.source_priority, "actor": user.id})
        return SourcePriorityUpdate(source_priority=body.source_priority, lifecycle_version=revision)


@router.delete("/documents/{document_id}")
async def archive(
    document_id: DocumentId, request: Request, user: Manager,
    lifecycle_version: Annotated[int, Query(ge=1, le=2**31 - 1)],
) -> dict:
    return await change_status(request, user, document_id, LifecycleUpdate(status="archived", lifecycle_version=lifecycle_version))


@router.post("/documents/{document_id}/retry", status_code=202)
async def retry_ingest(document_id: DocumentId, request: Request, user: Manager) -> dict:
    async with request.app.state.engine.begin() as connection:
        current = await lock_managed_document(connection, document_id, user)
        if current["status"] != "draft":
            raise HTTPException(409, "仅可重试草稿的处理任务。")
        task_id = await connection.scalar(text("""
            UPDATE ingest_jobs SET status = 'queued', attempts = 0, available_at = now(), updated_at = now(), error_code = NULL
            WHERE document_id = :doc AND status = 'failed' AND error_code IN ('processing_failed', 'worker_timeout') RETURNING id
        """), {"doc": document_id})
        if task_id is None:
            raise HTTPException(409, "当前任务无法重试。")
    return {"task_id": task_id, "ingestion_status": "queued"}


@router.get("/documents/{document_id}/chunks")
async def list_chunks(document_id: DocumentId, request: Request, response: Response, user: Manager) -> list[dict]:
    async with request.app.state.engine.begin() as connection:
        await lock_managed_document(connection, document_id, user)
        result = await connection.execute(visible_query(f"""
            WITH {VISIBLE_CHUNKS}
            SELECT c.id, c.ordinal, c.heading_path, c.classification
            FROM permitted_chunks AS c WHERE c.document_id = :document_id ORDER BY c.ordinal
        """), {**scope_for(user), "document_id": document_id})
        rows = result.mappings().all()
    response.headers["Cache-Control"] = "no-store"
    return [dict(row) for row in rows]


@router.put("/documents/{document_id}/chunks/{chunk_id}/acl", status_code=204)
async def update_chunk_acl(
    document_id: DocumentId, chunk_id: DocumentId, body: GrantUpdate, request: Request, user: Manager,
) -> None:
    if body.expires_at and (body.expires_at.utcoffset() is None or body.expires_at <= datetime.now(timezone.utc)):
        raise HTTPException(422, "到期时间必须包含时区并晚于当前时间。")
    async with request.app.state.engine.begin() as connection:
        await lock_managed_document(connection, document_id, user)
        permitted = await connection.scalar(visible_query(f"""
            WITH {VISIBLE_CHUNKS} SELECT id FROM permitted_chunks WHERE id = :chunk_id AND document_id = :document_id
        """), {**scope_for(user), "chunk_id": chunk_id, "document_id": document_id})
        if permitted is None:
            raise HTTPException(404, "没有找到该可管理的片段。")
        target = await connection.scalar(text("""
            SELECT id FROM users WHERE tenant_id = :tenant AND username = :username AND status = 'active'
                AND role NOT IN ('auditor', 'platform_admin')
        """), {"tenant": user.tenant_id, "username": body.username.strip()})
        if target is None or target == user.id:
            raise HTTPException(422, "请选择同企业下可授权的其他有效知识账号。")
        if body.effect == "remove":
            await connection.execute(text("""
                DELETE FROM chunk_acl WHERE chunk_id = :id AND subject_type = 'user' AND subject_id = :subject
            """), {"id": chunk_id, "subject": str(target)})
        else:
            await connection.execute(text("""
                INSERT INTO chunk_acl (chunk_id, subject_type, subject_id, effect, expires_at)
                VALUES (:id, 'user', :subject, :effect, :expiry)
                ON CONFLICT (chunk_id, subject_type, subject_id) DO UPDATE
                SET effect = excluded.effect, expires_at = excluded.expires_at
            """), {"id": chunk_id, "subject": str(target), "effect": body.effect, "expiry": body.expires_at})

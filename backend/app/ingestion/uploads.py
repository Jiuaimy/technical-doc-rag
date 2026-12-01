import re
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.datastructures import UploadFile

from ..auth.session import Principal

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_BATCH = 5
MIME_BY_SUFFIX = {
    ".md": {"text/markdown", "text/x-markdown", "text/plain"},
    ".html": {"text/html", "application/xhtml+xml", "text/plain"},
    ".htm": {"text/html", "application/xhtml+xml", "text/plain"},
    ".pdf": {"application/pdf"},
    ".docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
}
HTML_MARKUP = re.compile(r"<(?:!doctype\s+html|html\b|body\b|main\b|article\b|h[1-6]\b|p\b|div\b|table\b|section\b)", re.IGNORECASE)
UPLOAD_PATHS = {"/api/v1/documents": 1, "/api/v1/documents:batch_ingest": MAX_BATCH}
Classification = Literal["public", "internal", "confidential", "restricted"]


class UploadBodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        batch = UPLOAD_PATHS.get(scope.get("path"))
        if scope["type"] != "http" or scope["method"] != "POST" or batch is None:
            await self.app(scope, receive, send)
            return
        limit = batch * MAX_FILE_BYTES + 64 * 1024
        for name, value in scope.get("headers", ()):
            if name == b"content-length" and value.isdigit() and int(value) > limit:
                await JSONResponse({"detail": "上传请求超过大小限制。"}, status_code=413)(scope, receive, send)
                return
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "上传请求超过大小限制。")
            return message

        await self.app(scope, bounded_receive, send)


@dataclass
class Upload:
    name: str
    content: bytes
    classification: str
    version: str | None
    effective_at: date | None
    expire_at: date | None
    source_type: str = "upload"
    source_uri: str | None = None
    series_key: str | None = None


async def read_uploads(request: Request, *, batch: bool) -> list[Upload]:
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "上传请求必须来自当前工作台。")
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
        raise HTTPException(415, "请以文件表单上传 PDF、DOCX、Markdown 或 HTML。")
    file_field, limit = ("files", MAX_BATCH) if batch else ("file", 1)
    async with request.form(max_files=limit, max_fields=5, max_part_size=1024) as form:
        files = form.getlist(file_field)
        if not 1 <= len(files) <= limit or any(not isinstance(file, UploadFile) for file in files):
            raise HTTPException(422, f"请选择 1 至 {limit} 个文件。")
        classification = form.get("classification", "internal")
        if not isinstance(classification, str) or classification not in {"public", "internal", "confidential", "restricted"}:
            raise HTTPException(422, "请选择有效密级。")
        version = form.get("version", "")
        if not isinstance(version, str) or len(version) > 50:
            raise HTTPException(422, "版本号最多 50 个字符。")
        series = form.get("series_key", "")
        if not isinstance(series, str) or (series.strip() and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,49}", series.strip())):
            raise HTTPException(422, "版本系列编号须为 1 至 50 个小写英文字母、数字或连字符，且以字母或数字开头。")
        series_key = series.strip() or None

        def read_date(field: str) -> date | None:
            value = form.get(field)
            if not value:
                return None
            if not isinstance(value, str):
                raise ValueError
            return date.fromisoformat(value)

        try:
            effective_at, expire_at = read_date("effective_at"), read_date("expire_at")
            if effective_at and expire_at and expire_at <= effective_at:
                raise ValueError
        except ValueError as error:
            raise HTTPException(422, "生效与失效日期格式无效，失效日期须晚于生效日期。") from error
        if series_key and (len(files) != 1 or not version.strip() or not effective_at):
            raise HTTPException(422, "添加系列版本时请单独上传，并填写版本号和生效日期。")

        uploads = []
        for file in files:
            name = PurePosixPath((file.filename or "").replace("\\", "/")).name
            path = PurePosixPath(name)
            suffix = path.suffix.lower()
            mime = (file.content_type or "").split(";", 1)[0].lower()
            if (len(name) > 240 or not path.stem.strip() or suffix not in MIME_BY_SUFFIX
                or mime not in MIME_BY_SUFFIX[suffix] | {"application/octet-stream"} or any(ord(char) < 32 for char in name)):
                raise HTTPException(415, "仅支持 PDF、DOCX 和 UTF-8 Markdown、HTML。")
            content = await file.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(413, "单个文件不得超过 2 MiB。")
            if suffix == ".pdf":
                if not content.startswith(b"%PDF-"):
                    raise HTTPException(415, "文件内容与 PDF 格式不符。")
            elif suffix == ".docx":
                if not content.startswith(b"PK\x03\x04"):
                    raise HTTPException(415, "文件内容与 DOCX 格式不符。")
            else:
                try:
                    decoded = content.decode("utf-8-sig")
                except UnicodeError as error:
                    raise HTTPException(415, "Markdown 和 HTML 须使用 UTF-8。") from error
                if not decoded.strip():
                    raise HTTPException(422, "文件正文为空。")
                if decoded.startswith("%PDF-") or any(ord(char) < 32 and char not in "\r\n\t" for char in decoded):
                    raise HTTPException(415, "文件内容与文本格式不符。")
                if suffix in {".html", ".htm"} and not HTML_MARKUP.search(decoded):
                    raise HTTPException(415, "没有找到 HTML 正文结构。")
            uploads.append(Upload(name, content, classification, version.strip() or None, effective_at, expire_at, series_key=series_key))
        return uploads


async def enqueue_uploads(engine: AsyncEngine, user: Principal, uploads: list[Upload]) -> list[dict]:
    jobs = []
    async with engine.begin() as connection:
        manager = await connection.scalar(text("""
            SELECT id FROM users WHERE id = :id AND tenant_id = :tenant AND dept_code = :dept
                AND role = 'dept_admin' AND status = 'active' FOR SHARE
        """), {"id": user.id, "tenant": user.tenant_id, "dept": user.dept_code})
        if manager is None:
            raise HTTPException(403, "当前账号没有上传权限。")
        for upload in uploads:
            identity = {"tenant": user.tenant_id, "scope": f"manager:{user.id}:{user.dept_code}", "hash": sha256(upload.content).hexdigest()}
            document_id = await connection.scalar(text("""
                INSERT INTO documents (tenant_id, dedupe_scope, content_hash, title, source_name, source_type, source_uri, owner_dept,
                    version, initial_classification, effective_at, expire_at, series_key, created_by, status)
                VALUES (:tenant, :scope, :hash, :title, :name, :source_type, :source_uri, :dept, :version, :level, :effective, :expire, :series, :creator, 'draft')
                ON CONFLICT DO NOTHING RETURNING id
            """), {**identity, "title": upload.name.rsplit(".", 1)[0], "name": upload.name,
                    "dept": user.dept_code, "version": upload.version, "level": upload.classification,
                    "source_type": upload.source_type, "source_uri": upload.source_uri,
                    "effective": upload.effective_at, "expire": upload.expire_at, "series": upload.series_key, "creator": user.id})
            if document_id is not None:
                task_id = uuid4()
                await connection.execute(text("""
                    INSERT INTO ingest_jobs (id, document_id, source_bytes, status)
                    VALUES (:id, :doc, :source_bytes, 'queued')
                """), {"id": task_id, "doc": document_id, "source_bytes": upload.content})
                jobs.append({"document_id": document_id, "task_id": task_id, "ingestion_status": "queued", "duplicate": False})
                continue
            existing = (await connection.execute(text("""
                SELECT d.id AS document_id, j.id AS task_id, j.status AS ingestion_status, d.series_key, d.version,
                    d.effective_at, d.expire_at, d.initial_classification
                FROM documents AS d JOIN ingest_jobs AS j ON j.document_id = d.id
                WHERE d.tenant_id = :tenant AND d.dedupe_scope = :scope AND d.content_hash = :hash
            """), identity)).mappings().first()
            if existing is None:
                raise HTTPException(409, "该系列已有相同生效日期的版本。")
            if (upload.series_key or existing["series_key"]) and (
                existing["series_key"], existing["version"], existing["effective_at"], existing["expire_at"], existing["initial_classification"]
            ) != (upload.series_key, upload.version, upload.effective_at, upload.expire_at, upload.classification):
                raise HTTPException(409, "相同内容已保存，版本或权限信息与现有记录不一致。")
            jobs.append({**existing, "duplicate": True})
    return jobs

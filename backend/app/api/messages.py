from datetime import datetime
from json import loads
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text

from ..auth.session import KnowledgeUser, PlatformAdmin, Principal
from ..authz.chunks import VISIBLE_CHUNKS
from ..retrieval.version_scope import visible_query
from ..harness.answer import Citation
from ..harness.conflicts import SourceResolution

router = APIRouter(prefix="/api/v1", tags=["conversation feedback"])
MessageId = Annotated[int, Path(ge=1, le=2**63 - 1)]
Before = Annotated[int | None, Query(ge=1, le=2**63 - 1)]
PageSize = Annotated[int, Query(ge=1, le=100)]
Verdict = Literal["useful", "useless", "wrong_citation", "stale"]
Quality = Literal["excellent", "acceptable", "poor", "severe"]
Issue = Literal["unsupported", "logic", "off_topic", "format", "verbose"]
REVIEW_FIELDS = "f.message_id, r.id AS run_id, f.verdict, f.review_context, f.revision, f.quality, f.issue, f.updated_at, f.reviewed_at"


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    verdict: Verdict
    note: str | None = Field(default=None, max_length=300)
    review_context: str | None = Field(default=None, max_length=300)


class Feedback(FeedbackInput):
    revision: int


class ConversationItem(BaseModel):
    id: int
    run_id: int
    question: str
    citations: list[Citation]
    partial_citations: list[Citation]
    refusal: dict | None
    source_resolution: SourceResolution | None
    withheld: bool
    feedback: Feedback | None
    created_at: datetime


class ConversationPage(BaseModel):
    items: list[ConversationItem]
    next_before: int | None


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1, le=2**31 - 1, strict=True)
    quality: Quality
    issue: Issue


class ReviewCase(BaseModel):
    message_id: int
    run_id: int
    verdict: Verdict
    review_context: str | None
    revision: int
    quality: Quality | None
    issue: Issue | None
    updated_at: datetime
    reviewed_at: datetime | None


class ReviewPage(BaseModel):
    items: list[ReviewCase]
    next_before: int | None
    useful: int
    total: int


def scope(user: Principal) -> dict:
    return {"tenant_id": user.tenant_id, "user_id": user.id}


@router.get("/conversations/{session_id}/messages")
async def conversation_messages(
    session_id: UUID, request: Request, response: Response, user: KnowledgeUser, before: Before = None, page_size: PageSize = 20,
) -> ConversationPage:
    async with request.app.state.engine.connect() as connection:
        rows = (await connection.execute(text("""
            SELECT m.id, m.run_id, m.question, CAST(m.citations AS text) AS citations, CAST(m.partial_citations AS text) AS partial_citations,
                CAST(m.refusal AS text) AS refusal, CAST(m.source_resolution AS text) AS source_resolution,
                m.created_at, f.verdict, f.note, f.review_context, f.revision
            FROM messages AS m JOIN agent_runs AS r ON r.id = m.run_id LEFT JOIN feedback AS f ON f.message_id = m.id
            WHERE r.tenant_id = :tenant_id AND r.owner_user_id = :user_id AND r.session_id = :session
                AND (CAST(:before AS bigint) IS NULL OR m.id < :before)
            ORDER BY m.id DESC LIMIT :limit
        """), {**scope(user), "session": session_id, "before": before, "limit": page_size + 1})).mappings().all()
        loaded = [(row, loads(row["citations"]), loads(row["partial_citations"])) for row in rows[:page_size]]
        ids = {citation["chunk_id"] for _, cited, partial in loaded for citation in (*cited, *partial)}
        visible = {}
        if ids:
            visible = dict((await connection.execute(visible_query(f"""
                WITH {VISIBLE_CHUNKS} SELECT id, content FROM visible_chunks WHERE id = ANY(:ids)
            """), {**scope(user), "ids": list(ids)})).all())
    items = []
    for row, cited, partial in loaded:
        withheld = any(item["snippet"] not in visible.get(item["chunk_id"], "") for item in (*cited, *partial))
        feedback = Feedback(verdict=row["verdict"], note=row["note"], review_context=row["review_context"],
                            revision=row["revision"]) if row["verdict"] else None
        items.append(ConversationItem(id=row["id"], run_id=row["run_id"], question=row["question"], created_at=row["created_at"],
                                      citations=[] if withheld else cited, partial_citations=[] if withheld else partial, withheld=withheld,
                                      source_resolution=loads(row["source_resolution"]) if row["source_resolution"] and not withheld else None,
                                      refusal=loads(row["refusal"]) if row["refusal"] else None, feedback=feedback))
    response.headers["Cache-Control"] = "no-store"
    return ConversationPage(items=items, next_before=rows[page_size - 1]["id"] if len(rows) > page_size else None)


@router.post("/messages/{message_id}/feedback")
async def submit_feedback(message_id: MessageId, body: FeedbackInput, request: Request, response: Response, user: KnowledgeUser) -> Feedback:
    review_context = body.review_context if body.verdict != "useful" else None
    async with request.app.state.engine.begin() as connection:
        allowed = await connection.scalar(text("""
            SELECT m.id FROM messages AS m JOIN agent_runs AS r ON r.id = m.run_id
            WHERE m.id = :message_id AND r.tenant_id = :tenant_id AND r.owner_user_id = :user_id
        """), {**scope(user), "message_id": message_id})
        if allowed is None:
            raise HTTPException(404, "没有找到该会话消息。")
        row = (await connection.execute(text("""
            INSERT INTO feedback (message_id, verdict, note, review_context) VALUES (:message_id, :verdict, :note, :context)
            ON CONFLICT (message_id) DO UPDATE SET
                verdict = excluded.verdict, note = excluded.note, review_context = excluded.review_context, revision = feedback.revision + 1,
                quality = NULL, issue = NULL, reviewed_by = NULL, reviewed_at = NULL, updated_at = now()
            WHERE (feedback.verdict, feedback.note, feedback.review_context) IS DISTINCT FROM (excluded.verdict, excluded.note, excluded.review_context)
            RETURNING verdict, note, review_context, revision
        """), {"message_id": message_id, "verdict": body.verdict, "note": body.note or None,
                "context": review_context or None})).mappings().first()
        if row is None:
            row = (await connection.execute(text("SELECT verdict, note, review_context, revision FROM feedback WHERE message_id = :id"),
                                            {"id": message_id})).mappings().one()
    response.headers["Cache-Control"] = "no-store"
    return Feedback.model_validate(row)


@router.get("/feedback/review")
async def review_queue(
    request: Request, response: Response, user: PlatformAdmin, before: Before = None, page_size: PageSize = 20,
) -> ReviewPage:
    async with request.app.state.engine.connect() as connection:
        rows = (await connection.execute(text(f"""
            SELECT {REVIEW_FIELDS} FROM feedback AS f JOIN messages AS m ON m.id = f.message_id
                JOIN agent_runs AS r ON r.id = m.run_id
            WHERE r.tenant_id = :tenant_id AND f.verdict <> 'useful'
                AND (CAST(:before AS bigint) IS NULL OR f.message_id < :before)
            ORDER BY f.message_id DESC LIMIT :limit
        """), {**scope(user), "before": before, "limit": page_size + 1})).mappings().all()
        counts = (await connection.execute(text("""
            SELECT count(*) FILTER (WHERE f.verdict = 'useful') AS useful, count(*) AS total
            FROM feedback AS f JOIN messages AS m ON m.id = f.message_id JOIN agent_runs AS r ON r.id = m.run_id
            WHERE r.tenant_id = :tenant_id AND jsonb_array_length(m.citations) > 0
        """), scope(user))).mappings().one()
    response.headers["Cache-Control"] = "no-store"
    return ReviewPage(items=[ReviewCase.model_validate(row) for row in rows[:page_size]], **counts,
                      next_before=rows[page_size - 1]["message_id"] if len(rows) > page_size else None)


@router.put("/feedback/{message_id}/review")
async def review(message_id: MessageId, body: ReviewRequest, request: Request, response: Response, user: PlatformAdmin) -> ReviewCase:
    async with request.app.state.engine.begin() as connection:
        row = (await connection.execute(text(f"""
            UPDATE feedback AS f SET quality = :quality, issue = :issue, reviewed_by = :user_id,
                reviewed_at = now(), revision = f.revision + 1
            FROM messages AS m JOIN agent_runs AS r ON r.id = m.run_id
            WHERE f.message_id = :message_id AND m.id = f.message_id AND r.tenant_id = :tenant_id
                AND f.revision = :revision AND f.verdict <> 'useful'
            RETURNING {REVIEW_FIELDS}
        """), {**scope(user), **body.model_dump(), "message_id": message_id})).mappings().first()
        if row is None:
            exists = await connection.scalar(text("""
                SELECT f.message_id FROM feedback AS f JOIN messages AS m ON m.id = f.message_id JOIN agent_runs AS r ON r.id = m.run_id
                WHERE f.message_id = :id AND r.tenant_id = :tenant_id
            """), {"id": message_id, "tenant_id": user.tenant_id})
            if exists is None:
                raise HTTPException(404, "没有找到该反馈样本。")
            raise HTTPException(409, "反馈状态已变化，请刷新后复核。")
    response.headers["Cache-Control"] = "no-store"
    return ReviewCase.model_validate(row)

from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

MAX_TOPIC_TURNS = 8
CONTEXT_TTL_MINUTES = 30


@dataclass(frozen=True)
class TopicContext:
    question: str = ""
    identifiers: list[str] = field(default_factory=list)
    recent_questions: list[str] = field(default_factory=list)
    turn_count: int = 0


async def load_context(engine: AsyncEngine, tenant: int, user: int, session: UUID) -> TopicContext:
    async with engine.connect() as connection:
        row = (await connection.execute(text("""
            SELECT topic_question, topic_identifiers, recent_questions, turn_count
            FROM conversation_context
            WHERE tenant_id = :tenant AND owner_user_id = :user AND session_id = :session
                AND turn_count < :max_turns
                AND updated_at > statement_timestamp() - (:ttl * interval '1 minute')
        """), {"tenant": tenant, "user": user, "session": session, "max_turns": MAX_TOPIC_TURNS, "ttl": CONTEXT_TTL_MINUTES})).first()
    return TopicContext(row.topic_question, row.topic_identifiers, row.recent_questions, row.turn_count) if row else TopicContext()


async def store_context(
    engine: AsyncEngine, tenant: int, user: int, session: UUID, run_id: int, context: TopicContext,
) -> None:
    async with engine.begin() as connection:
        await connection.execute(text("""
            INSERT INTO conversation_context (tenant_id, owner_user_id, session_id, last_run_id,
                topic_question, topic_identifiers, recent_questions, turn_count)
            VALUES (:tenant, :user, :session, :run, :question, :identifiers, :recent, :count)
            ON CONFLICT (tenant_id, owner_user_id, session_id) DO UPDATE SET
                last_run_id = excluded.last_run_id, topic_question = excluded.topic_question,
                topic_identifiers = excluded.topic_identifiers, recent_questions = excluded.recent_questions,
                turn_count = excluded.turn_count, updated_at = now()
            WHERE conversation_context.last_run_id < excluded.last_run_id
        """), {"tenant": tenant, "user": user, "session": session, "run": run_id,
                "question": context.question, "identifiers": context.identifiers,
                "recent": context.recent_questions, "count": context.turn_count})

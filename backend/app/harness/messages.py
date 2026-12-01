from hashlib import sha256
from json import dumps

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection


async def save_message(
    connection: AsyncConnection, run_id: int, question: str, payload: dict, *, comparison_input: str | None = None,
) -> int:
    comparison_output = None
    if comparison_input:
        citations = sorted({(item["chunk_id"], item["snippet"]) for item in payload["citations"]})
        comparison_output = sha256(dumps(citations, ensure_ascii=False).encode()).digest()
    result = await connection.execute(text("""
        INSERT INTO messages (run_id, question, citations, partial_citations, refusal, source_resolution, comparison_input, comparison_output)
        VALUES (:run, :question, CAST(:citations AS jsonb), CAST(:partial AS jsonb), CAST(:refusal AS jsonb),
                CAST(:resolution AS jsonb), :comparison_input, :comparison_output)
        RETURNING id
    """), {"run": run_id, "question": question, "citations": dumps(payload["citations"]),
            "partial": dumps(payload.get("partial_citations", [])),
            "resolution": dumps(payload["source_resolution"]) if payload.get("source_resolution") else None,
            "comparison_input": bytes.fromhex(comparison_input) if comparison_input else None,
            "comparison_output": comparison_output,
            "refusal": dumps(payload["refusal"]) if payload["refusal"] else None})
    return result.scalar_one()

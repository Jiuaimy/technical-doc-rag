from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

TICKET_DRAFT = "create_ticket_draft"


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    summary: str = Field(min_length=1, max_length=500)


@dataclass(frozen=True)
class ToolPolicy:
    name: str
    description: str
    input_schema: type[BaseModel]
    risk_level: Literal["read", "write_draft", "write_exec"]
    needs_approval: bool
    timeout_seconds: float


class ToolUnavailable(ValueError):
    pass


def register_tool(registry: dict[str, ToolPolicy], tool: ToolPolicy) -> None:
    if tool.risk_level == "write_exec" or (tool.risk_level == "write_draft" and not tool.needs_approval):
        raise ToolUnavailable("Tool risk exceeds the approval policy.")
    if tool.name in registry:
        raise ToolUnavailable("Tool name already registered.")
    registry[tool.name] = tool


TOOLS: dict[str, ToolPolicy] = {}
register_tool(TOOLS, ToolPolicy(TICKET_DRAFT, "保存本地售后工单草稿", TicketInput, "write_draft", True, 3))


def draft_policy(name: str) -> ToolPolicy:
    tool = TOOLS.get(name)
    if tool is None or tool.name != TICKET_DRAFT or tool.risk_level != "write_draft" or not tool.needs_approval:
        raise ToolUnavailable("Draft tool is unavailable.")
    return tool


async def create_ticket_draft(connection: AsyncConnection, run_id: int, summary: str) -> int:
    return (await connection.execute(text("""
        INSERT INTO ticket_drafts (run_id, summary) VALUES (:run_id, :summary)
        RETURNING id
    """), {"run_id": run_id, "summary": summary})).scalar_one()

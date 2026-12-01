from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy import text

from ..auth.session import PlatformAdmin

router = APIRouter(prefix="/api/v1/model-usage", tags=["model usage"])


class UsageTotals(BaseModel):
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    missing_usage: int = 0
    unpriced_calls: int = 0
    known_cost_usd: Decimal = Decimal(0)


class DailyUsage(UsageTotals):
    day: date
    questions: int = 0
    cost_per_question_usd: Decimal | None = None


class StepUsage(UsageTotals):
    step_type: str


class UsageReport(BaseModel):
    daily: list[DailyUsage]
    steps: list[StepUsage]


@router.get("")
async def model_usage(
    request: Request, response: Response, user: PlatformAdmin,
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> UsageReport:
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = today - timedelta(days=days - 1)
    end = today + timedelta(days=1)
    async with request.app.state.engine.connect() as connection:
        rows = (await connection.execute(text("""
            WITH scoped AS (
                SELECT id, (created_at AT TIME ZONE 'UTC')::date AS day
                FROM agent_runs
                WHERE tenant_id = :tenant AND tracks_model_usage
                  AND created_at >= :start AND created_at < :end
            ),
            daily_questions AS (
                SELECT day, count(*) AS questions FROM scoped GROUP BY day
            ),
            totals AS (
                SELECT r.day, c.step_type, count(*) AS calls,
                       coalesce(sum(c.prompt_tokens), 0) AS prompt_tokens,
                       coalesce(sum(c.completion_tokens), 0) AS completion_tokens,
                       count(*) FILTER (WHERE c.prompt_tokens IS NULL OR c.completion_tokens IS NULL) AS missing_usage,
                       count(*) FILTER (WHERE c.estimated_usd IS NULL) AS unpriced_calls,
                       coalesce(sum(c.estimated_usd), 0) AS known_cost_usd
                FROM scoped AS r JOIN model_calls AS c ON c.run_id = r.id
                GROUP BY GROUPING SETS ((r.day), (c.step_type))
            )
            SELECT totals.*, NULL AS questions FROM totals WHERE totals.step_type IS NOT NULL
            UNION ALL
            SELECT q.day, NULL, coalesce(t.calls, 0), coalesce(t.prompt_tokens, 0), coalesce(t.completion_tokens, 0),
                   coalesce(t.missing_usage, 0), coalesce(t.unpriced_calls, 0), coalesce(t.known_cost_usd, 0), q.questions
            FROM daily_questions AS q LEFT JOIN totals AS t USING (day)
        """), {"tenant": user.tenant_id, "start": start, "end": end})).mappings().all()

    daily = {}
    steps = []
    for row in rows:
        if row["step_type"] is not None:
            steps.append(StepUsage.model_validate(row))
        else:
            average = row["known_cost_usd"] / row["questions"] if not row["unpriced_calls"] else None
            day = DailyUsage.model_validate({**row, "cost_per_question_usd": average})
            daily[day.day] = day
    calendar = [(start + timedelta(days=offset)).date() for offset in range(days)]
    response.headers["Cache-Control"] = "no-store"
    return UsageReport(
        daily=[daily[day] if day in daily else DailyUsage(day=day) for day in calendar],
        steps=sorted(steps, key=lambda row: row.step_type),
    )

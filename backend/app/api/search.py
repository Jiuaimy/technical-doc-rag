from logging import getLogger
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from ..auth.session import KnowledgeUser
from ..retrieval.service import EmbeddingUnavailable, SearchMode, retrieve_hits
from ..retrieval.version_scope import resolve_version_scope, version_scope

router = APIRouter(prefix="/api/v1/search", tags=["search"])
logger = getLogger(__name__)


class SearchHit(BaseModel):
    chunk_id: int
    document_id: int
    ordinal: int
    heading_path: list[str]
    content: str
    score: float
    page: int | None = None
    source_uri: str | None = None
    keyword_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


@router.get("/retrieve")
async def retrieve(
    request: Request,
    response: Response,
    user: KnowledgeUser,
    q: Annotated[str, Query(min_length=1, max_length=500)],
    mode: SearchMode = "keyword",
    document_series: Annotated[str | None, Query(pattern=r"^[a-z0-9][a-z0-9-]{0,49}$")] = None,
    document_version: Annotated[str | None, Query(min_length=1, max_length=50)] = None,
) -> list[SearchHit]:
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="请输入检索内容。")

    try:
        with version_scope(resolve_version_scope(query, document_series, document_version)):
            result = await retrieve_hits(request.app.state.engine, query, user.tenant_id, mode, user_id=user.id)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except EmbeddingUnavailable as error:
        logger.warning("Embedding failed: %s", type(error.__cause__).__name__)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (SQLAlchemyError, OSError) as error:
        logger.warning("Search database request failed: %s", type(error).__name__)
        raise HTTPException(status_code=503, detail="知识库暂不可用，请稍后重试。") from error

    response.headers["Cache-Control"] = "no-store"
    return [SearchHit.model_validate(row) for row in result.hits]

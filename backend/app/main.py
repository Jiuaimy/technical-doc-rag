from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import getenv
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.approvals import router as approvals_router
from .api.auth import router as auth_router
from .api.chat import router as chat_router
from .api.chat import extensions_router
from .api.documents import router as documents_router
from .api.eval_cases import router as eval_cases_router
from .api.evals import router as evals_router
from .api.execution_review import router as execution_review_router
from .api.messages import router as messages_router
from .api.model_usage import router as model_usage_router
from .api.search import router as search_router
from .api.training_examples import router as training_examples_router
from .db.session import create_database_engine
from .harness.query_plan import PLAN_PROMPT, PLAN_PROMPT_VERSION, QuerySplit
from .harness.scaffold import register_prompts
from .ingestion.uploads import UploadBodyLimit
from .llm.gateway import EvidenceSelection, PROMPT_VERSION, SYSTEM_PROMPT
from .retrieval.query_rewrite import SCOPE_PROMPT, SCOPE_PROMPT_VERSION, TopicAnchor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = create_database_engine()
    lock_engine = create_database_engine(for_execution_locks=True)
    app.state.engine = engine
    app.state.lock_engine = lock_engine
    try:
        await register_prompts(
            engine, (PROMPT_VERSION, SYSTEM_PROMPT, EvidenceSelection), (SCOPE_PROMPT_VERSION, SCOPE_PROMPT, TopicAnchor),
            (PLAN_PROMPT_VERSION, PLAN_PROMPT, QuerySplit),
        )
        yield
    finally:
        await engine.dispose()
        await lock_engine.dispose()


app = FastAPI(title="KnowForge", lifespan=lifespan)
app.state.agent_extensions = getenv("KNOWFORGE_AGENT_EXTENSIONS") == "on"
app.add_middleware(UploadBodyLimit)
app.include_router(auth_router)
app.include_router(search_router)
app.include_router(chat_router)
app.include_router(documents_router)
if app.state.agent_extensions:
    for extension in (extensions_router, approvals_router, evals_router, eval_cases_router, messages_router,
                      model_usage_router, execution_review_router, training_examples_router):
        app.include_router(extension)

frontend = Path(__file__).resolve().parents[2] / "frontend" / "dist"
app.mount("/assets", StaticFiles(directory=frontend / "assets", check_dir=False), name="assets")


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    index = frontend / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=503, detail="请先构建 KnowForge 前端。")
    return FileResponse(index)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

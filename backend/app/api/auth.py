from datetime import datetime, timedelta, timezone
from secrets import token_urlsafe
from os import getenv
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from ..auth.session import (
    ACCESS_COOKIE, DUMMY_HASH, PASSWORD_HASH, REFRESH_COOKIE, REFRESH_PATH, REFRESH_SECONDS,
    AuthenticatedUser, Principal, LOCAL_USERNAME, local_account, refresh_digest, set_session_cookies,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LocalCredentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)


class Credentials(LocalCredentials):
    tenant: str = Field(default="demo", min_length=1, max_length=80)


LoginCredentials = Credentials if getenv("KNOWFORGE_AGENT_EXTENSIONS") == "on" else LocalCredentials


@router.post("/login")
async def login(body: LoginCredentials, request: Request, response: Response) -> Principal:
    engine = request.app.state.engine
    extensions = getattr(request.app.state, "agent_extensions", False)
    try:
        async with engine.connect() as connection:
            row = (await connection.execute(
                text("""
                    SELECT u.id, u.tenant_id, t.code AS tenant_code, u.username, u.role, u.dept_code, u.password_hash
                    FROM users AS u JOIN tenants AS t ON t.id = u.tenant_id
                    WHERE t.code = :tenant AND u.username = :username AND u.status = 'active'
                """),
                {"tenant": getattr(body, "tenant", "demo").strip(), "username": body.username.strip()},
            )).mappings().first()

        valid = await run_in_threadpool(PASSWORD_HASH.verify, body.password, row["password_hash"] if row else DUMMY_HASH)
        if not valid or row is None or (not extensions and not local_account(row["username"], row["tenant_code"])):
            raise HTTPException(401, "账号或密码错误。")

        principal = Principal.model_validate(row)
        session_id, refresh_token = uuid4(), token_urlsafe(48)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=REFRESH_SECONDS)
        async with engine.begin() as connection:
            await connection.execute(
                text("INSERT INTO auth_sessions (id, user_id, refresh_hash, expires_at) VALUES (:id, :user_id, :hash, :expires_at)"),
                {"id": session_id, "user_id": principal.id, "hash": refresh_digest(refresh_token), "expires_at": expires_at},
            )
    except (SQLAlchemyError, OSError) as error:
        raise HTTPException(503, "登录服务暂不可用。") from error
    set_session_cookies(response, request, session_id, principal.id, refresh_token, expires_at)
    return principal


@router.post("/refresh", status_code=204)
async def refresh(request: Request, response: Response) -> None:
    old_token = request.cookies.get(REFRESH_COOKIE)
    if not old_token:
        raise HTTPException(401, "请重新登录。")
    new_token = token_urlsafe(48)
    try:
        async with request.app.state.engine.begin() as connection:
            row = (await connection.execute(
                text("""
                    UPDATE auth_sessions AS s SET refresh_hash = :new_hash
                    FROM users AS u WHERE s.refresh_hash = :old_hash AND s.user_id = u.id
                        AND u.status = 'active' AND s.expires_at > statement_timestamp()
                        AND (:extensions OR (u.username = :local_username AND u.tenant_id = (SELECT id FROM tenants WHERE code = 'demo')))
                    RETURNING s.id, s.user_id, s.expires_at
                """),
                {"old_hash": refresh_digest(old_token), "new_hash": refresh_digest(new_token),
                 "extensions": getattr(request.app.state, "agent_extensions", False), "local_username": LOCAL_USERNAME},
            )).first()
    except (SQLAlchemyError, OSError) as error:
        raise HTTPException(503, "登录服务暂不可用。") from error
    if row is None:
        raise HTTPException(401, "请重新登录。")
    set_session_cookies(response, request, row.id, row.user_id, new_token, row.expires_at)


@router.post("/logout", status_code=204)
async def logout(request: Request, response: Response) -> None:
    token = request.cookies.get(REFRESH_COOKIE)
    if token:
        try:
            async with request.app.state.engine.begin() as connection:
                await connection.execute(
                    text("DELETE FROM auth_sessions WHERE refresh_hash = :hash"), {"hash": refresh_digest(token)},
                )
        except (SQLAlchemyError, OSError) as error:
            raise HTTPException(503, "退出登录暂不可用，请重试。") from error
    response.delete_cookie(ACCESS_COOKIE)
    response.delete_cookie(REFRESH_COOKIE, path=REFRESH_PATH)
    response.headers["Cache-Control"] = "no-store"


@router.get("/me")
async def me(user: AuthenticatedUser, response: Response) -> Principal:
    response.headers["Cache-Control"] = "no-store"
    return user

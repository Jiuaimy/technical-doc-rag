import os
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from secrets import token_urlsafe
from typing import Annotated, Literal
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, Request, Response
from pydantic import BaseModel
from pwdlib import PasswordHash
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

ACCESS_COOKIE = "knowforge_access"
REFRESH_COOKIE = "knowforge_refresh"
REFRESH_PATH = "/api/v1/auth"
ACCESS_SECONDS = 15 * 60
REFRESH_SECONDS = 7 * 24 * 60 * 60
TOKEN_SECRET = os.getenv("KNOWFORGE_AUTH_SECRET") or token_urlsafe(48)
PASSWORD_HASH = PasswordHash.recommended()
DUMMY_HASH = PASSWORD_HASH.hash(token_urlsafe(32))
LOCAL_USERNAME = "admin"


def local_account(username: str, tenant: str) -> bool:
    return username == LOCAL_USERNAME and tenant == "demo"


class Principal(BaseModel):
    id: int
    tenant_id: int
    tenant_code: str
    username: str
    role: Literal["staff", "hr", "dept_admin", "platform_admin", "auditor"]
    dept_code: str | None


def refresh_digest(token: str) -> str:
    return sha256(token.encode()).hexdigest()


def set_session_cookies(
    response: Response, request: Request, session_id: UUID, user_id: int, refresh: str, refresh_expires_at: datetime
) -> None:
    now = datetime.now(timezone.utc)
    access = jwt.encode(
        {"sub": str(user_id), "sid": str(session_id), "aud": "knowforge", "iat": now,
         "exp": now + timedelta(seconds=ACCESS_SECONDS)},
        TOKEN_SECRET,
        algorithm="HS256",
    )
    secure = request.url.scheme == "https"
    response.set_cookie(ACCESS_COOKIE, access, max_age=ACCESS_SECONDS, httponly=True, secure=secure, samesite="strict")
    response.set_cookie(
        REFRESH_COOKIE, refresh, max_age=max(0, int((refresh_expires_at - now).total_seconds())),
        path=REFRESH_PATH, httponly=True, secure=secure, samesite="strict",
    )
    response.headers["Cache-Control"] = "no-store"


async def current_user(request: Request) -> Principal:
    unauthorized = HTTPException(401, "请先登录或重新登录。")
    token = request.cookies.get(ACCESS_COOKIE)
    if not token:
        raise unauthorized
    try:
        claims = jwt.decode(
            token, TOKEN_SECRET, algorithms=["HS256"], audience="knowforge",
            options={"require": ["sub", "sid", "aud", "iat", "exp"]},
        )
        user_id, session_id = int(claims["sub"]), UUID(claims["sid"])
    except (jwt.InvalidTokenError, ValueError, TypeError) as error:
        raise unauthorized from error

    try:
        async with request.app.state.engine.connect() as connection:
            user = (await connection.execute(
                text("""
                    SELECT u.id, u.tenant_id, t.code AS tenant_code, u.username, u.role, u.dept_code
                    FROM auth_sessions AS s JOIN users AS u ON u.id = s.user_id
                    JOIN tenants AS t ON t.id = u.tenant_id
                    WHERE s.id = :session_id AND u.id = :user_id
                        AND s.expires_at > statement_timestamp() AND u.status = 'active'
                """),
                {"session_id": session_id, "user_id": user_id},
            )).mappings().first()
    except (SQLAlchemyError, OSError) as error:
        raise HTTPException(503, "登录服务暂不可用。") from error
    if user is None:
        raise unauthorized
    if not getattr(request.app.state, "agent_extensions", False) and not local_account(user["username"], user["tenant_code"]):
        raise unauthorized
    return Principal.model_validate(user)


AuthenticatedUser = Annotated[Principal, Depends(current_user)]


def knowledge_user(user: AuthenticatedUser) -> Principal:
    if user.role == "auditor":
        raise HTTPException(403, "当前角色可查看审计轨迹。")
    return user


KnowledgeUser = Annotated[Principal, Depends(knowledge_user)]


def platform_admin(user: AuthenticatedUser) -> Principal:
    if user.role != "platform_admin":
        raise HTTPException(403, "此操作仅对平台管理员开放。")
    return user


PlatformAdmin = Annotated[Principal, Depends(platform_admin)]

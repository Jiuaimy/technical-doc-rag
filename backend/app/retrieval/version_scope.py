import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from sqlalchemy import bindparam, text


@dataclass(frozen=True)
class VersionScope:
    series: str | None = None
    version: str | None = None


CURRENT_SCOPE: ContextVar[VersionScope] = ContextVar("document_version_scope", default=VersionScope())


def resolve_version_scope(question: str, series: str | None = None, version: str | None = None) -> VersionScope:
    versions = {item.lower() for item in re.findall(r"(?<![A-Za-z0-9_])V\d+(?:\.\d+)*(?![A-Za-z0-9_])", question, re.IGNORECASE)}
    if len(versions) > 1:
        raise ValueError("请一次指定一个文档版本，分别查询后核对原文。")
    requested = version or next(iter(versions), None)
    if version and versions and version.lower() not in versions:
        raise ValueError("指定版本与问题中的版本不一致，请核对后重试。")
    if not series and (requested or re.search(r"当前版本|现行版本|最新版本", question)):
        subjects = set(re.findall(r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9]*-\d+(?![A-Za-z0-9_-])", question))
        if len(subjects) == 1:
            series = subjects.pop().lower()
        elif requested:
            raise ValueError("请同时写明文档系列和版本，例如 KFD-742 V1。")
    return VersionScope(series.lower() if series else None, requested)


@contextmanager
def version_scope(scope: VersionScope):
    token = CURRENT_SCOPE.set(scope)
    try:
        yield
    finally:
        CURRENT_SCOPE.reset(token)


def visible_query(statement: str):
    # Bind at execution time so concurrent requests and cached SQL keep their own scope.
    return text(statement).bindparams(
        bindparam("requested_series", callable_=lambda: CURRENT_SCOPE.get().series),
        bindparam("requested_version", callable_=lambda: CURRENT_SCOPE.get().version),
    )

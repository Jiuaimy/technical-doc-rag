import re
from dataclasses import dataclass
from decimal import Decimal
from itertools import dropwhile
from unicodedata import normalize

from pydantic import BaseModel

from .answer import Citation

QUANTITY_QUESTION = re.compile(r"多少|几(?:个|天|日|小时|分钟|元|次|%|年|月|周)|多久|多长")
PERMISSION_QUESTION = re.compile(r"是否|能否|可否|可以|能不能|要不要|需不需要|该不该|必须|允许|禁止|能[^？?]{1,40}吗")
PROHIBITIONS = {"严禁", "禁止", "不允许", "不可以", "不准", "不得"}
PERMISSION_MARKER = re.compile(r"不允许|不可以|严禁|禁止|不准|不得|允许|可以|必须|应当")
CLAUSE_SEPARATOR = re.compile(r"[，,；;：:。！？!?]")
QUANTITY_ASSERTION = re.compile(
    r"(?P<scope>[^，,；;：:。！？!?]+?(?:设为|固定为|上限为|下限为|不得超过|"
    r"不超过|不得少于|不少于|最多|最少|为|是))\s*"
    r"(?P<value>[0-9]{1,12}(?:\.[0-9]{1,6})?)\s*"
    r"(?P<unit>个工作日|工作日|个自然日|自然日|小时|分钟|秒|万元|元|天|日|次|个|年|个月|月|周|%)"
    r"[。！？.!?]?"
)
EQUAL_UNITS = {"个工作日": "工作日", "个自然日": "自然日", "个月": "月"}


@dataclass(frozen=True)
class Claim:
    citation: Citation
    value: Decimal | bool


class SourceResolution(BaseModel):
    document_id: int
    source_priority: int


def normalize_text(value: str) -> str:
    return " ".join(normalize("NFKC", value).casefold().split())


def permission_claim(snippet: str) -> tuple[str, bool] | None:
    plain = snippet.rstrip("。.!！？?")
    if CLAUSE_SEPARATOR.search(plain):
        return None
    markers = list(PERMISSION_MARKER.finditer(plain))
    if len(markers) != 1:
        return None
    marker = markers[0]
    statement = normalize_text(plain[:marker.start()] + plain[marker.end():])
    return (statement, marker[0] not in PROHIBITIONS) if statement else None


def conflicting_claims(question: str, candidates: list[Citation]) -> list[list[Claim]]:
    normalized_question = normalize_text(question)
    quantity_question = QUANTITY_QUESTION.search(normalized_question)
    permission_question = PERMISSION_QUESTION.search(normalized_question)
    if not quantity_question and not permission_question:
        return []
    statements: dict[tuple[tuple[str, ...], str, str], list[Claim]] = {}
    for candidate in candidates:
        snippet = normalize_text(candidate.snippet)
        path = [normalize_text(part) for part in candidate.heading_path]
        headings = tuple(dropwhile(lambda part: part == path[0], path)) if path else ()
        if quantity_question and (assertion := QUANTITY_ASSERTION.fullmatch(snippet)):
            unit = assertion["unit"]
            key = headings, assertion["scope"], EQUAL_UNITS.get(unit, unit)
            statements.setdefault(key, []).append(Claim(candidate, Decimal(assertion["value"])))
        if permission_question and (permission := permission_claim(snippet)):
            subject_and_action, allowed = permission
            key = headings, subject_and_action, "permission"
            statements.setdefault(key, []).append(Claim(candidate, allowed))
    return [group for group in statements.values()
            if len({claim.citation.document_id for claim in group}) > 1 and len({claim.value for claim in group}) > 1]


def choose_priority_source(
    question: str, candidates: list[Citation], priorities: dict[int, int],
) -> tuple[Citation, list[Citation]] | None:
    groups = conflicting_claims(question, candidates)
    if len(groups) != 1:
        return None
    group = groups[0]
    highest = max(priorities[claim.citation.document_id] for claim in group)
    preferred = [claim for claim in group if priorities[claim.citation.document_id] == highest]
    if len({claim.value for claim in preferred}) != 1:
        return None
    winner = preferred[0]
    return winner.citation, [claim.citation for claim in group if claim.value != winner.value]

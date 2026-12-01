import pytest

from app.harness.answer import Citation
from app.harness.conflicts import choose_priority_source, conflicting_claims


def citation(doc: int, text: str, section: str = "备件管理") -> Citation:
    return Citation(cmark=f"c{doc}", chunk_id=doc, document_id=doc, ordinal=0,
                    heading_path=[f"盘点规范 {doc}", f"盘点规范 {doc}", section], snippet=text)


@pytest.mark.parametrize(("second", "section", "is_conflict"), [
    ("WX-410 备件的盘点周期为 60 天。", "备件管理", True),
    ("WX-410 备件的盘点周期为 ３０ 天。", "备件管理", False),
    ("WX-410 备件的盘点周期为 60 个工作日。", "备件管理", False),
    ("WX-410 备件的盘点周期为 60 天。", "紧急盘点时", False),
    ("WX-420 备件的盘点周期为 60 天。", "备件管理", False),
    ("WX-410 备件的盘点周期为 30 至 60 天。", "备件管理", False),
])
def test_quantity_conflict_requires_comparable_explicit_statements(second, section, is_conflict):
    first = citation(1, "WX-410 备件的盘点周期为 30 天。")
    other = citation(2, second, section)
    assert bool(conflicting_claims("WX-410 的盘点周期是多少天？", [first, other])) is is_conflict


def test_priority_considers_all_relevant_sources_before_adopting_a_value():
    question = "WX-410 的盘点周期是多少天？"
    initial = citation(1, "WX-410 备件的盘点周期为 30 天。")
    preferred = citation(2, "WX-410 备件的盘点周期为 60 天。")
    third = citation(3, "WX-410 备件的盘点周期为 90 天。")
    candidates = [initial, preferred, third]
    assert choose_priority_source(question, candidates, {1: 0, 2: 2, 3: 2}) is None
    assert choose_priority_source(question, candidates, {1: 0, 2: 2, 3: 1}) == (preferred, [initial, third])


@pytest.mark.parametrize(("second", "is_conflict"), [
    ("禁止兼职盘点员携带个人电脑进入仓库。", True),
    ("禁止外部承运人携带个人电脑进入仓库。", False),
    ("夜班禁止兼职盘点员携带个人电脑进入仓库。", False),
    ("禁止兼职盘点员携带个人电脑进入仓库，已批准人员除外。", False),
    ("兼职盘点员允许携带个人电脑进入仓库。", False),
])
def test_permission_conflict_requires_the_same_scope_and_opposite_operators(second, is_conflict):
    first = citation(1, "兼职盘点员可以携带个人电脑进入仓库。")
    other = citation(2, second)
    question = "兼职盘点员可以带个人电脑进仓库吗？"
    assert bool(conflicting_claims(question, [first, other])) is is_conflict
    if is_conflict:
        assert choose_priority_source(question, [first, other], {1: 0, 2: 2}) == (other, [first])

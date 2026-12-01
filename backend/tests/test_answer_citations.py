import pytest

from app.harness.answer import candidate_sentences, relevant_citations, verified_citations
from app.llm.gateway import EvidenceSelection, InvalidSelection


@pytest.mark.asyncio
async def test_exact_number_requires_a_stated_value_before_scoring(monkeypatch):
    async def rank(question, passages, *, timeout, wait=False, scope=None):
        assert len(passages) == 1 and "KF-SUP-217" in passages[0]
        return [4.0]

    monkeypatch.setattr("app.harness.answer.score_passages", rank)
    candidates = candidate_sentences([{"chunk_id": 1, "document_id": 1, "ordinal": 1, "heading_path": [],
                                       "content": "仍无法获取地址时，提交工单并附上故障码。二线交接编号为 KF-SUP-217。"}])
    results = await relevant_citations("E17 的二线交接编号是什么？", list(candidates.values()))
    assert [item.cmark for item in results] == ["c2"]


@pytest.mark.asyncio
async def test_literal_condition_heading_narrows_relevant_sentences(monkeypatch):
    async def rank(question, passages, *, timeout, wait=False, scope=None):
        return [4.0, 3.0]

    monkeypatch.setattr("app.harness.answer.score_passages", rank)
    candidates = list(candidate_sentences([
        {"chunk_id": 1, "document_id": 1, "ordinal": 0, "heading_path": ["故障处理"], "content": "确认网线已插紧。"},
        {"chunk_id": 2, "document_id": 1, "ordinal": 1, "heading_path": ["故障处理", "链路正常时"], "content": "检查 DHCP 地址池。"},
    ]).values())
    relevant = await relevant_citations("链路正常时，现场网络管理员要检查什么？", candidates)
    assert [item.chunk_id for item in relevant] == [2]
    relevant = await relevant_citations("联网故障怎么处理？", candidates)
    assert [item.chunk_id for item in relevant] == [1, 2]


@pytest.mark.asyncio
async def test_explicit_field_requires_the_same_path_in_visible_evidence(monkeypatch):
    async def rank(question, passages, *, timeout, wait=False, scope=None):
        assert len(passages) == 1 and ".spec.renewTime" in passages[0]
        return [4.0]

    monkeypatch.setattr("app.harness.answer.score_passages", rank)
    candidates = list(candidate_sentences([{
        "chunk_id": 1, "document_id": 1, "ordinal": 0, "heading_path": ["Lease"],
        "content": "每次 kubelet 心跳都会更新 Lease 的 `.spec.renewTime`。Lease 对象记录心跳时间。",
    }]).values())
    assert await relevant_citations("spec.renewTimeExtra 字段是什么？", candidates) == []
    assert await relevant_citations("spec.renewTime 和 metadata.renewTime 如何使用？", candidates) == []
    result = await relevant_citations("每次心跳都会更新 spec.renewTime 吗？", candidates)
    assert [item.cmark for item in result] == ["c1"]


def test_answer_copies_evidence_sentences_and_keeps_traceable_source() -> None:
    candidates = candidate_sentences([{
        "chunk_id": 5, "document_id": 2, "ordinal": 3,
        "heading_path": ["手册", "E17"], "content": "E17 表示未获取 IP 地址。请先检查网络连接。",
        "page": 2, "source_uri": "https://example.com/guide.pdf",
    }])

    citations = verified_citations(EvidenceSelection(ids=["c2", "c2"]), candidates)

    assert len(citations) == 1
    assert citations[0].snippet == "请先检查网络连接。"
    assert citations[0].chunk_id == 5
    assert citations[0].heading_path == ["手册", "E17"]
    assert citations[0].page == 2
    assert citations[0].source_uri == "https://example.com/guide.pdf"


def test_unknown_citation_refuses_the_whole_answer() -> None:
    with pytest.raises(InvalidSelection):
        verified_citations(EvidenceSelection(ids=["c99"]), {})


def test_soft_line_break_does_not_create_a_partial_citation() -> None:
    lines = "对前三个方法，kubelet\n使用 ConfigMap 中的数据启动容器。\n\n另一段。"
    candidates = candidate_sentences([{"chunk_id": 2, "document_id": 1, "ordinal": 0, "heading_path": [], "content": lines}])
    assert [candidate.snippet for candidate in candidates.values()] == [
        "对前三个方法，kubelet\n使用 ConfigMap 中的数据启动容器。", "另一段。",
    ]


def test_candidate_budget_keeps_a_matching_sentence_from_a_later_retrieved_chunk() -> None:
    hits = [
        {"chunk_id": 1, "document_id": 1, "ordinal": 0, "heading_path": [],
         "content": "".join(f"执行检查步骤 {index}。" for index in range(30))},
        {"chunk_id": 2, "document_id": 2, "ordinal": 0, "heading_path": [],
         "content": "OPS-712 需要检查风扇继电器。"},
    ]
    assert all(item.chunk_id == 1 for item in candidate_sentences(hits).values())
    candidates = candidate_sentences(hits, "OPS-712 需要检查什么？")
    assert len(candidates) == 24
    assert [item.snippet for item in candidates.values() if item.chunk_id == 2] == [
        "OPS-712 需要检查风扇继电器。",
    ]


def test_candidate_budget_prioritizes_a_default_statement_with_the_requested_field() -> None:
    default = "`operator` 的默认值是 `Equal`。"
    details = "容忍度没有写 operator 时，仍可使用预设配置。容忍度没有写 operator 时，可以稍后添加。"
    unrelated = "`effect` 的默认值是另外一个值。"
    hits = [
        {"chunk_id": 1, "document_id": 1, "ordinal": 0, "heading_path": [],
         "content": "".join(f"执行检查步骤 {index}。" for index in range(30))},
        {"chunk_id": 2, "document_id": 2, "ordinal": 0, "heading_path": [],
         "content": details + unrelated + default},
    ]
    question = "容忍度没有写 operator 时，默认使用哪个值？"
    candidates = candidate_sentences(hits, question)
    assert len(candidates) == 24
    assert [item.snippet for item in candidates.values() if item.chunk_id == 2][0] == default
    assert all(item.snippet != default for item in candidate_sentences(hits, question.replace("默认", "实际")).values())


def test_table_candidates_keep_complete_rows_and_skip_a_legacy_row_tail() -> None:
    complete = "| 需要命令行支持。 | 可以单独运行。 |"
    contents = "旧记录的下半句。 | 不要求 `kubectl` 支持。 |\n" + complete + "\n| --- | --- |\n\n后续说明。"
    hits = [{"chunk_id": 4, "document_id": 2, "ordinal": 0, "heading_path": ["定制资源"], "content": contents}]
    assert [item.snippet for item in candidate_sentences(hits).values()] == [complete, "后续说明。"]


def test_pdf_table_candidate_retains_all_cells_and_page() -> None:
    contents = "OPS-712 | 先断电。再检查继电器。 | 需主管批准"
    hits = [{"chunk_id": 5, "document_id": 2, "ordinal": 1, "heading_path": ["检查手册", "表格"],
             "page": 2, "content": contents}]
    assert [(item.page, item.snippet) for item in candidate_sentences(hits).values()] == [(2, contents)]


def test_dependent_default_value_keeps_the_list_item_subject_without_crossing_items():
    successful = "* `.spec.successfulJobsHistoryLimit`：设定成功记录数。默认值为 `3`。"
    failed = "* `.spec.failedJobsHistoryLimit`：设定失败记录数。\n  默认值为 `1`。"
    content = successful + "\n" + failed + "\n\n默认值是另一段证据。"
    hits = [{"chunk_id": 1, "document_id": 1, "ordinal": 0, "heading_path": [], "content": content}]
    assert [item.snippet for item in candidate_sentences(hits).values()] == [successful, failed, "默认值是另一段证据。"]


def test_long_default_value_context_does_not_discard_short_original_sentences():
    subject = "设定失败记录数" * 42 + "。"
    value = "默认值为 `1`。"
    hits = [{"chunk_id": 1, "document_id": 1, "ordinal": 0, "heading_path": [], "content": subject + value}]
    assert [item.snippet for item in candidate_sentences(hits).values()] == [subject, value]

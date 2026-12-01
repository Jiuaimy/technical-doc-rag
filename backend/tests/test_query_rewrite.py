from app.harness.context import TopicContext
from app.retrieval.query_rewrite import TopicAnchor, resolve_question


async def test_follow_up_keeps_a_previous_identifier_and_literal_user_intent() -> None:
    first = await resolve_question("E17 联网故障怎么处理？", TopicContext())
    follow_up = await resolve_question("那链路正常时呢？", first.context)

    assert follow_up.query == "E17 联网故障，链路正常时该怎么处理？"
    assert follow_up.decision == "identifier_rewrite"
    assert follow_up.context.turn_count == 2


async def test_correction_and_a_new_fault_code_drop_stale_topic() -> None:
    prior = TopicContext("E17 怎么处理？", ["E17"], ["E17 怎么处理？"], 1)
    corrected = await resolve_question("不对，改查 ClusterIP 怎么用？", prior)
    changed = await resolve_question("那 A28 怎么处理？", prior)
    incomplete = await resolve_question("不对，我是市场部的，重新说", prior)

    assert corrected.query == "改查 ClusterIP 怎么用？"
    assert corrected.context.identifiers == ["ClusterIP"]
    assert changed.decision == "topic_changed"
    assert changed.context.identifiers == ["A28"]
    assert incomplete.query is None and incomplete.context == TopicContext()


async def test_ambiguous_follow_up_has_no_retrieval_query() -> None:
    prior = TopicContext("E17 和 E18 怎么处理？", ["E17", "E18"], [], 1)
    ambiguous = await resolve_question("那链路正常时呢？", prior)
    ordinal = await resolve_question("那第二个怎么处理？", prior)
    fresh = await resolve_question("那链路正常时呢？", TopicContext())
    assert ambiguous.query is ordinal.query is fresh.query is None


async def test_model_may_only_select_a_span_from_the_users_topic(monkeypatch) -> None:
    prior = TopicContext("想了解集群里面的存活探针", [], [], 1)

    async def invented(*args, **kwargs):
        return TopicAnchor(anchor="就绪探针"), {}

    monkeypatch.setattr("app.retrieval.query_rewrite.structured_completion", invented)
    result = await resolve_question("那失败了呢？", prior)
    assert result.query is None
    assert result.decision == "anchor_mismatch"


async def test_simple_chinese_topic_can_be_copied_without_a_model_call() -> None:
    prior = TopicContext("存活探针有什么作用？", [], [], 1)
    result = await resolve_question("那失败时会怎样？", prior)
    assert result.query == "存活探针 失败时会怎样？"
    assert result.decision == "literal_topic_rewrite"

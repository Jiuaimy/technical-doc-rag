import pytest

from app.ingestion.markdown import Section, split_markdown


def test_keeps_heading_tree_and_preserves_fenced_code() -> None:
    source = "# 手册\n\n## 排障\n\n提示\n\n### 命令\n\n```sh\n# 注释\n```\n\n## 升级\n\n开工单"

    assert split_markdown(source, "fallback") == (
        "手册",
        [
            Section(["手册", "排障"], "提示"),
            Section(["手册", "排障", "命令"], "```sh\n# 注释\n```"),
            Section(["手册", "升级"], "开工单"),
        ],
    )


def test_rejects_document_without_body() -> None:
    with pytest.raises(ValueError, match="no section body"):
        split_markdown("# 手册\n\n## 排障\n", "fallback")

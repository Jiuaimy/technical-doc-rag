import argparse
from hashlib import sha256
from html import escape
from json import dumps, loads
from pathlib import Path


TYPES = {"single_fact": "单文档事实", "exact_match": "精确匹配", "cross_document": "跨文档", "no_answer": "无答案"}
VERDICTS = {"accept": "原文支持", "revise": "需要修订", "reject": "剔除"}
CHECKS = {
    "expected_outcome": "预期回答或拒答", "citation_integrity": "引文与原文一致", "gold_anchors": "必需证据",
    "source_links": "原文链接", "standard_refusal": "统一拒答", "no_forbidden_content": "禁用内容",
}
DIAGNOSES = {
    "citation_integrity": "引文与原文或原文链接不一致",
    "unexpected_answer_or_refusal": "回答或拒答与预期不符",
    "multi_hop_or_routing": "需核对多跳路由和各分支证据",
    "gold_missing_from_retrieval": "检索结果缺少已标注的片段",
    "gold_retrieved_but_not_cited": "检索命中标注片段，最终引用未覆盖标注锚点",
    "gold_missing_from_candidate_spans": "分块命中标注片段，抽取的候选原句未覆盖锚点",
    "gold_filtered_by_relevance": "候选原句含锚点，相关性校验后被过滤",
    "gold_missing_from_model_input": "通过相关性校验的原句没有进入模型输入",
    "gold_model_input_not_cited": "标注原句已送入模型，最终回答未引用",
    "execution_error": "请求执行失败",
}

HEADER = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kubernetes 黄金题复核</title>
<style>
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #172337; background: #f3f6fa; }
body { margin: 0; }
main { max-width: 900px; margin: auto; padding: 36px 20px 64px; }
h1 { font-size: clamp(26px, 4vw, 39px); margin: 0 0 8px; }
h2 { font-size: 15px; margin: 16px 0 6px; }
p { line-height: 1.68; }
a { color: #1953a0; }
header p { margin: 0; color: #516179; }
.filters { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; padding: 20px 0 12px; }
select { font: inherit; color: inherit; background: white; border: 1px solid #b8c7d9; padding: 7px 10px; border-radius: 6px; }
output { color: #516179; }
details { background: white; border: 1px solid #dbe4ee; border-radius: 8px; margin: 9px 0; }
summary { cursor: pointer; padding: 14px 16px; line-height: 1.5; }
summary:focus-visible, select:focus-visible, a:focus-visible { outline: 2px solid #1953a0; outline-offset: 2px; }
.body { padding: 0 16px 14px; }
.body p { white-space: pre-wrap; margin: 6px 0; overflow-wrap: anywhere; }
.body ul { margin: 6px 0; line-height: 1.6; overflow-wrap: anywhere; }
.body ul span { margin-left: 9px; color: #516179; }
.label { margin-right: 8px; font-size: 0.85em; font-weight: 600; color: #365782; }
[data-outcome=fail] .label { color: #9c3729; }
[data-outcome=pass] .label { color: #166344; }
.checks { color: #516179; }
.review-tools { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin: 20px 0 0; }
.annotation { display: grid; gap: 8px; margin-top: 16px; padding-top: 14px; border-top: 1px solid #dbe4ee; }
input, textarea, button { font: inherit; }
textarea { display: block; width: min(100%, 560px); box-sizing: border-box; }
</style>
</head>
<body>
<main>
<header><h1>Kubernetes 黄金题复核</h1>"""

FOOTER = """
</main>
<script>
const filter = document.querySelector('#result-filter');
const cards = [...document.querySelectorAll('details[data-outcome]')];
const count = document.querySelector('#visible-count');
function refresh() {
  let visible = 0;
  for (const card of cards) {
    card.hidden = filter.value !== 'all' && card.dataset.outcome !== filter.value;
    if (!card.hidden) visible += 1;
  }
  count.value = '显示 ' + visible + ' 条';
}
filter.addEventListener('change', refresh);
refresh();
const reviewer = document.querySelector('#reviewer');
if (reviewer) {
  const root = document.querySelector('main');
  const message = document.querySelector('#review-message');
  const byId = new Map(cards.map(card => [card.dataset.caseId, card]));
  const choices = new Set(['accept', 'revise', 'reject']);
  const requiresNote = row => root.dataset.arbitration === 'true' || row.decision !== 'accept';
  const read = card => ({
    id: card.dataset.caseId,
    decision: card.querySelector('.human-decision').value,
    note: card.querySelector('.human-note').value.trim(),
  });
  function reviewCount() {
    message.value = '已标注 ' + cards.map(read).filter(row => row.decision).length + ' / ' + cards.length + ' 条';
  }
  root.addEventListener('change', event => {
    if (event.target.matches('.human-decision')) reviewCount();
  });
  document.querySelector('#export-review').addEventListener('click', () => {
    const rows = cards.map(read).filter(row => row.decision);
    if (!reviewer.value.trim() || !rows.length || rows.some(row => requiresNote(row) && !row.note)) {
      message.value = '请填写复核编号、判定以及该判定要求的理由。';
      return;
    }
    const result = {schema: 1, snapshot: root.dataset.snapshot, reviewer: reviewer.value.trim(), rows};
    const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'gold-annotations.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    reviewCount();
  });
  document.querySelector('#import-review').addEventListener('change', async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (data.schema !== 1 || data.snapshot !== root.dataset.snapshot ||
          typeof data.reviewer !== 'string' || !data.reviewer.trim() || data.reviewer.length > 80 ||
          !Array.isArray(data.rows) || new Set(data.rows.map(row => row.id)).size !== data.rows.length ||
          data.rows.some(row => !byId.has(row.id) || !choices.has(row.decision) ||
            typeof row.note !== 'string' || row.note.length > 1000 || (requiresNote(row) && !row.note.trim()))) {
        throw new Error('invalid annotations');
      }
      reviewer.value = data.reviewer;
      for (const card of cards) {
        card.querySelector('.human-decision').value = '';
        card.querySelector('.human-note').value = '';
      }
      for (const row of data.rows) {
        byId.get(row.id).querySelector('.human-decision').value = row.decision;
        byId.get(row.id).querySelector('.human-note').value = row.note;
      }
      reviewCount();
    } catch {
      message.value = '导入失败。请使用同一题集导出的标注文件。';
    } finally {
      event.target.value = '';
    }
  });
  reviewCount();
}
</script>
</body>
</html>
"""


def evidence_line(item: dict) -> str:
    uri = escape(item["source_uri"], quote=True)
    label = escape(item["source_uri"].rsplit("/", 1)[-1])
    link = f'<a href="{uri}" target="_blank" rel="noreferrer">{label}</a>' if item["source_uri"].startswith(
        "https://github.com/kubernetes/website/blob/"
    ) else label
    return f'<li>{link}<span>{escape(item["anchor"])}</span></li>'


def card(entry: dict, blind: bool = False, prior_reviews: list[tuple[str, dict]] | None = None) -> str:
    outcome = "pending" if blind or "passed" not in entry else "pass" if entry["passed"] else "fail"
    label = {"pending": "仅核对原文", "pass": "规则通过", "fail": "需复核"}[outcome]
    expected = escape(entry["gold_answer"])
    details = f'<h2>参考答案</h2><p>{expected}</p>'
    if entry["evidence"]:
        details += "<h2>原文锚点</h2><ul>" + "".join(evidence_line(item) for item in entry["evidence"]) + "</ul>"
    if not blind and "passed" in entry:
        refusal = entry.get("refusal") or {}
        displayed = entry.get("answer") or refusal.get("user_message") or entry.get("error") or "无可展示回答"
        failed_checks = [CHECKS.get(key, key) for key, passed in entry.get("checks", {}).items() if not passed]
        details += f"<h2>模型输出</h2><p>{escape(displayed)}</p>"
        cited = entry.get("citations") or entry.get("partial_citations") or []
        if cited:
            heading = "返回的引用" if entry.get("citations") else "返回的部分引用"
            links = "".join(evidence_line({"source_uri": item.get("source_uri") or "", "anchor": item["snippet"]}) for item in cited)
            details += f"<h2>{heading}</h2><ul>{links}</ul>"
        if failed_checks:
            details += f"<p class='checks'>未通过项 {escape('、'.join(failed_checks))}</p>"
        if hint := DIAGNOSES.get(entry.get("diagnosis")):
            details += f"<p class='checks'>{escape(hint)}</p>"
        if "run_id" in entry:
            details += f"<p class='checks'>运行 #{escape(str(entry['run_id']))}</p>"
    if blind:
        if prior_reviews:
            details += "<h2>两位复核人的意见</h2><ul>" + "".join(
                f'<li>{escape(label)} · {VERDICTS[row["decision"]]}' +
                (f'<span>{escape(row["note"])}</span>' if row["note"] else "") + "</li>"
                for label, row in prior_reviews
            ) + "</ul>"
        details += """<div class="annotation"><label>人工判定 <select class="human-decision">
<option value="">待标注</option><option value="accept">原文支持</option>
<option value="revise">需要修订</option><option value="reject">剔除</option></select></label>
<label>标注理由<textarea class="human-note" maxlength="1000" rows="2"></textarea></label></div>"""
    question = escape(entry["question"])
    caption = escape(f'{entry["id"]} · {TYPES[entry["question_type"]]}' + ("" if blind else f" · {label}"))
    case_id = escape(entry["id"], quote=True)
    return f'<details data-case-id="{case_id}" data-outcome="{outcome}"><summary><span class="label">{caption}</span>{question}</summary><div class="body">{details}</div></details>'


def review_snapshot(report: dict) -> str:
    fields = ("id", "question_type", "question", "gold_answer", "evidence")
    snapshot = [report["dataset_sha256"], report["corpus_sha256"], [{key: row[key] for key in fields} for row in report["cases"]]]
    return sha256(dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def render_report(report: dict, output: Path, *, blind: bool = False, disputes: dict | None = None) -> None:
    total = len(report["cases"])
    status = f'{report["passed"]}/{total} 通过自动规则。' if "passed" in report else f"{total} 条已核对原文。"
    if comparison := report.get("comparison"):
        status += f' 相比基线，{len(comparison["fixed"])} 条由失败变为通过，{len(comparison["regressions"])} 条退化。'
    filters = """<div class="filters"><label for="result-filter">规则结果</label>
<select id="result-filter"><option value="all">全部</option><option value="fail">需复核</option>
<option value="pass">规则通过</option><option value="pending">仅核对原文</option></select><output id="visible-count" aria-live="polite"></output></div>"""
    if blind:
        header = HEADER.replace("<main>", f'<main data-snapshot="{review_snapshot(report)}">')
        tools = """<div class="review-tools"><label>复核编号 <input id="reviewer" maxlength="80" autocomplete="off"></label>
<button id="export-review" type="button">导出标注</button><label>继续已有标注 <input type="file" id="import-review" accept=".json"></label>
<output id="review-message" aria-live="polite"></output></div><div hidden>
<select id="result-filter"><option value="all">全部</option></select><output id="visible-count"></output></div>"""
        entries = report["cases"]
        prior_reviews = {}
        instruction = f"{total} 道候选题。请独立核对参考答案和原文，完成后导出标注。"
        if disputes is not None:
            prior_reviews = {row["id"]: list(zip(disputes["reviewers"], row["reviews"], strict=True))
                             for row in disputes["rows"] if row["status"] == "disagreement"}
            entries = [entry for entry in entries if entry["id"] in prior_reviews]
            instruction = f"{len(entries)} 道分歧题。请核对两份意见与原文，填写仲裁理由后导出标注。"
            header = header.replace("黄金题复核", "分歧仲裁").replace("<main ", '<main data-arbitration="true" ')
        page = header + f"<p>{instruction}</p></header>" + tools
        output.write_text(page + "\n".join(card(entry, blind=True, prior_reviews=prior_reviews.get(entry["id"]))
                                            for entry in entries) + FOOTER, encoding="utf-8")
        return
    page = HEADER + f"<p>{escape(status)} 人工语义复核待完成。</p></header>" + filters
    output.write_text(page + "\n".join(card(entry) for entry in report["cases"]) + FOOTER, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成可在本地浏览器打开的公开语料复核页")
    parser.add_argument("report", type=Path)
    parser.add_argument("--blind", action="store_true")
    args = parser.parse_args()
    output = args.report.with_name(f"{args.report.stem}-blind.html") if args.blind else args.report.with_suffix(".html")
    render_report(loads(args.report.read_text(encoding="utf-8")), output, blind=args.blind)

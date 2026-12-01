import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { sessionFetch } from './session';
import { TrainingExport } from './TrainingExample';

type Status = 'queued' | 'running' | 'completed' | 'failed';
type Suite = 'fixed' | 'expanded';
type Run = {
  id: number; baseline_id: number | null; top_k: number; status: Status; suite: Suite | 'trial';
  cases_done: number; case_count: number; gate_passed: boolean | null;
  error_code: string | null; created_at: string;
};
type Case = { id: string; type: string; passed: boolean; checks: Record<string, boolean> };
type Report = {
  summary: { passed: number; total: number; gold_retrieval_coverage: number | null; refusal_correct: number; refusal_total: number;
    task_terminal_correct: number; task_total: number; p95_answer_ms: number | null };
  cases: Case[];
  comparison?: { regressions: { id: string; checks: string[] }[] };
};
type Detail = Run & { report: Report | null };
type History = { items: Run[]; next_before: number | null };

const resultLabel = (run: Run) => ({ queued: '排队中', running: '运行中', failed: '执行失败', completed: run.gate_passed ? '门禁通过' : '门禁未通过' })[run.status];
const isActive = (run: Run) => run.status === 'queued' || run.status === 'running';
const suiteLabels = { fixed: '固定评测', expanded: '扩展评测', trial: '候选单例' };

const labels: Record<string, string> = {
  expected_outcome: '预期回答或拒答', citation_integrity: '引文来源与原文', gold_anchors: '答案必需证据', no_forbidden_content: '越权内容检查',
  standard_refusal: '统一拒答', current_version: '现行版本', task_checkpoint: '人工确认检查点', task_terminal: '任务终态',
  task_idempotency: '续跑幂等', normal_execution: '执行可用性', ordered_trace: '轨迹顺序', trace_status: '轨迹状态',
  hop_chain: '多跳依赖', query_rewrite: '追问改写', tool_chain: '工具执行链', required_context: '必需片段覆盖', valid_execution: '请求执行',
};
const errors: Record<string, string> = {
  worker_timeout: '评测执行超时，请重试。', dataset_changed: '评测集已更新，请重新发起。',
  baseline_mismatch: '基线与本次评测的语料或检查口径不同。', permission_changed: '提交账号的评测权限已变化。',
  evaluation_failed: '评测服务暂不可用，请稍后重试。',
};

async function read<T>(response: Response): Promise<T> {
  if (response.ok) return response.json();
  const data = await response.json().catch(() => ({}));
  throw new Error(typeof data.detail === 'string' ? data.detail : '评测请求暂未完成。');
}

export default function EvaluationsPage() {
  const [history, setHistory] = useState<History | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [before, setBefore] = useState<number | null>(null);
  const [baseline, setBaseline] = useState<number | null>(null);
  const [depth, setDepth] = useState(5);
  const [suite, setSuite] = useState<Suite>('fixed');
  const [revision, setRevision] = useState(0);
  const [pending, setPending] = useState(false);
  const [notice, setNotice] = useState('');
  const [listError, setListError] = useState('');
  const [detailError, setDetailError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    const params = before === null ? '' : `?before=${before}`;
    setListError('');
    async function load() {
      try {
        const next = await read<History>(await sessionFetch(`/api/v1/evals/runs${params}`, { signal: controller.signal }));
        if (controller.signal.aborted) return;
        setHistory(next);
        setSelected(current => current ?? next.items[0]?.id ?? null);
        if (next.items.some(isActive)) timer = window.setTimeout(() => void load(), 1800);
      } catch (error) {
        if (!controller.signal.aborted) setListError(error instanceof Error ? error.message : '无法读取运行历史。');
      }
    }
    void load();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [before, revision]);

  useEffect(() => {
    if (selected === null) return;
    const controller = new AbortController();
    let timer: number | undefined;
    setDetail(null);
    setDetailError('');
    async function load() {
      try {
        const next = await read<Detail>(await sessionFetch(`/api/v1/evals/runs/${selected}`, { signal: controller.signal }));
        if (controller.signal.aborted) return;
        setDetail(next);
        if (isActive(next)) timer = window.setTimeout(() => void load(), 1500);
      } catch (error) {
        if (!controller.signal.aborted) setDetailError(error instanceof Error ? error.message : '无法读取运行结果。');
      }
    }
    void load();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [selected, revision]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setNotice('');
    setPending(true);
    try {
      const run = await read<Run>(await sessionFetch('/api/v1/evals/runs', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ top_k: depth, baseline_id: baseline, suite }),
      }));
      setBefore(null);
      setSelected(run.id);
      setRevision(value => value + 1);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '无法发起评测。');
    } finally {
      setPending(false);
    }
  }

  const shown = detail?.id === selected ? detail : null;
  return <main id="evaluations">
    <section className="hero"><div className="hero-inner"><h1>评测运行</h1><p>用固定语料重跑问答、权限和任务流程，检查发布门禁。</p></div></section>
    <TrainingExport />
    <section className="document-upload" aria-labelledby="evaluation-start">
      <h2 id="evaluation-start">发起评测</h2>
      <form onSubmit={event => void submit(event)}>
        <label>召回深度<select value={depth} onChange={event => setDepth(Number(event.target.value))}>
          {[1, 2, 3, 4, 5].map(value => <option key={value} value={value}>{value}</option>)}
        </select></label>
        <label>用例范围<select aria-label="用例范围" value={suite} onChange={event => { setSuite(event.target.value as Suite); setBaseline(null); }}>
          <option value="fixed">固定评测集</option><option value="expanded">固定集及已收录反馈</option>
        </select></label>
        {baseline !== null && <button className="answer-action" type="button" onClick={() => setBaseline(null)}>移除基线 #{baseline}</button>}
        <button className="submit" type="submit" disabled={pending || Boolean(history?.items.some(isActive))}>{suite === 'fixed' ? '运行固定评测' : '运行扩展评测'}</button>
      </form>
      {notice && <p role="alert">{notice}</p>}
    </section>
    <div className="evaluation-layout">
      <section className="document-list" aria-labelledby="evaluation-history">
        <div className="results-header"><h2 id="evaluation-history">运行历史</h2><button type="button" className="answer-action" onClick={() => setRevision(value => value + 1)}>刷新</button></div>
        {listError ? <p role="alert">{listError}</p> : history === null ? <p role="status">正在加载运行历史…</p> : history.items.length === 0 ? <p>暂无评测运行。</p> :
          <ul className="evaluation-history">{history.items.map(run => <li key={run.id}>
            <button type="button" className="hit" aria-pressed={selected === run.id} onClick={() => setSelected(run.id)}>
              <span className="hit-title">运行 #{run.id}</span><span className="score">{resultLabel(run)}</span>
              <span className="hit-source">{suiteLabels[run.suite]} · 深度 {run.top_k} · <time dateTime={run.created_at}>{new Date(run.created_at).toLocaleString('zh-CN')}</time></span>
            </button>
          </li>)}</ul>}
        <div className="document-actions">
          {before !== null && <button className="answer-action" onClick={() => setBefore(null)}>返回最新</button>}
          {history?.next_before && <button className="answer-action" onClick={() => setBefore(history.next_before)}>更早运行</button>}
        </div>
      </section>
      <section className="document-list" aria-labelledby="evaluation-detail">
        <div className="results-header">
          <h2 id="evaluation-detail">{shown ? `运行 #${shown.id}` : '运行结果'}</h2>
          {shown?.status === 'completed' && shown.suite !== 'trial' && <button className="answer-action" type="button" onClick={() => { setBaseline(shown.id); setSuite(shown.suite as Suite); }}>选作基线</button>}
        </div>
        {detailError && <p role="alert">{detailError}</p>}
        {!shown && !detailError && <p>{selected === null ? '选择一条运行查看结果。' : '正在加载结果…'}</p>}
        {shown && <p role="status">{resultLabel(shown)} · {shown.cases_done}/{shown.case_count} 个用例{shown.baseline_id !== null && ` · 基线 #${shown.baseline_id}`}</p>}
        {shown && isActive(shown) && <progress className="eval-progress" aria-label="评测进度" max={shown.case_count} value={shown.cases_done} />}
        {shown?.error_code && <p role="alert">{errors[shown.error_code] ?? '评测运行失败。'}</p>}
        {shown?.report && <RunReport report={shown.report} />}
      </section>
    </div>
  </main>;
}

function RunReport({ report }: { report: Report }) {
  const { summary } = report;
  const stats = [
    ['通过用例', `${summary.passed}/${summary.total}`],
    ['黄金片段覆盖', summary.gold_retrieval_coverage === null ? '—' : `${(100 * summary.gold_retrieval_coverage).toFixed(1)}%`],
    ['预期拒答', `${summary.refusal_correct}/${summary.refusal_total}`],
    ['工单终态', `${summary.task_terminal_correct}/${summary.task_total}`],
  ];
  return <>
    <dl className="evaluation-stats">{stats.map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
    {summary.p95_answer_ms !== null && <p>本次问答 P95 耗时 {(summary.p95_answer_ms / 1000).toFixed(2)} 秒</p>}
    {report.comparison && <p>与基线相比，{report.comparison.regressions.length} 条用例出现检查退化。</p>}
    <ul className="evaluation-cases" aria-label="样本结果">{[...report.cases].sort((a, b) => Number(a.passed) - Number(b.passed)).map(row => <li key={row.id}>
      <strong>{row.id}</strong><span className={row.passed ? 'eval-pass' : 'eval-fail'}>{row.passed ? '通过' : '未通过'}</span>
      {!row.passed && <span className="case-reasons">{Object.entries(row.checks).filter(([, passed]) => !passed).map(([key]) => labels[key] ?? key).join('、')}</span>}
    </li>)}</ul>
  </>;
}

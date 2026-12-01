import { useEffect, useState } from 'react';
import { sessionFetch } from './session';
import EvalCandidate from './EvalCandidate';

const labels = {
  execution_failed: '执行失败',
  invalid_model_output: '模型输出格式异常',
  invalid_citations: '引用校验失败',
  retrieval_slow: '检索超过 800 ms',
  answer_slow: '问答超过 8 秒',
  output_changed: '相同输入的证据选择不同',
};
type Sample = {
  run_id: number; created_at: string; harness_version: string; reviewed_at: string | null;
  signals: (keyof typeof labels)[]; retrieval_ms: number | null; answer_ms: number | null; related_run_id: number | null;
};
type Queue = { items: Sample[]; next_before: number | null };

export default function ExecutionReview() {
  const [queue, setQueue] = useState<Queue | null>(null);
  const [error, setError] = useState('');
  const [includeReviewed, setIncludeReviewed] = useState(false);
  const [before, setBefore] = useState<number | null>(null);
  const [revision, setRevision] = useState(0);
  const [pending, setPending] = useState<number | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    setError('');
    setQueue(null);
    async function load() {
      const params = new URLSearchParams({ include_reviewed: String(includeReviewed) });
      if (before !== null) params.set('before', String(before));
      try {
        const response = await sessionFetch(`/api/v1/execution-review?${params}`, { signal: abort.signal });
        if (!response.ok) throw new Error('暂时无法读取执行异常。');
        const next: Queue = await response.json();
        if (!abort.signal.aborted) setQueue(next);
      } catch {
        if (!abort.signal.aborted) setError('暂时无法读取执行异常。');
      }
    }
    void load();
    return () => abort.abort();
  }, [before, includeReviewed, revision]);

  async function markReviewed(runId: number) {
    setPending(runId);
    setError('');
    try {
      const response = await sessionFetch(`/api/v1/execution-review/${runId}`, { method: 'PUT' });
      if (!response.ok) throw new Error('暂时无法保存复核状态。');
      setIncludeReviewed(true);
      setRevision(value => value + 1);
    } catch {
      setError('暂时无法保存复核状态。');
    } finally {
      setPending(null);
    }
  }

  return <section className="document-list" aria-labelledby="execution-review">
    <div className="results-header">
      <h2 id="execution-review">执行异常</h2>
      <button type="button" className="answer-action" onClick={() => setRevision(value => value + 1)}>刷新异常</button>
    </div>
    <p className="evidence-path">近 30 天的运行信号，帮助定位需要复核的执行记录。</p>
    <label><input type="checkbox" checked={includeReviewed} onChange={event => {
      setBefore(null);
      setIncludeReviewed(event.target.checked);
    }} /> 显示已复核异常</label>
    {error && <p role="alert">{error}</p>}
    {!error && !queue && <p role="status">正在读取执行异常…</p>}
    {queue && (queue.items.length ? <ul>{queue.items.map(item => <li key={item.run_id} className="document-line">
      <div className="document-meta">
        <h3>运行 #{item.run_id}</h3>
        <p>{item.signals.map(signal => labels[signal]).join(' · ')}</p>
        <p>{new Date(item.created_at).toLocaleString('zh-CN')} · Harness {item.harness_version}
          {item.retrieval_ms !== null && ` · 检索 ${item.retrieval_ms} ms`}
          {item.answer_ms !== null && ` · 问答 ${item.answer_ms} ms`}
          {item.related_run_id !== null && ` · 对照运行 #${item.related_run_id}`}</p>
        {item.reviewed_at && <EvalCandidate path={`/api/v1/execution-review/${item.run_id}/eval-case`} />}
      </div>
      {item.reviewed_at ? <span className="document-state">已复核</span> :
        <button type="button" className="answer-action" disabled={pending !== null}
          onClick={() => void markReviewed(item.run_id)}>标记已复核</button>}
    </li>)}</ul> : <p>{includeReviewed ? '近期没有执行异常。' : '当前没有待复核的执行异常。'}</p>)}
    <div className="document-actions">
      {before !== null && <button type="button" className="answer-action" onClick={() => setBefore(null)}>返回最新异常</button>}
      {queue?.next_before && <button type="button" className="answer-action" onClick={() => setBefore(queue.next_before)}>更早异常</button>}
    </div>
  </section>;
}

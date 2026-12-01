import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { sessionFetch } from './session';

type Approval = { case_revision: number; distractor_anchor: string; approved_at: string; revoked_at: string | null };

async function check(response: Response): Promise<Response> {
  if (response.ok) return response;
  const error = await response.json().catch(() => ({}));
  throw new Error(typeof error.detail === 'string' ? error.detail : '训练样本操作未完成。');
}

export default function TrainingExample({ caseId, revision }: { caseId: number; revision: number }) {
  const [approval, setApproval] = useState<Approval | null>(null);
  const [anchor, setAnchor] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [pending, setPending] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const path = `/api/v1/evals/cases/${caseId}/training-example`;
  const active = Boolean(approval && !approval.revoked_at);

  useEffect(() => {
    const controller = new AbortController();
    void sessionFetch(path, { signal: controller.signal }).then(check).then(response => response.json()).then((next: Approval | null) => {
      if (controller.signal.aborted) return;
      setApproval(next);
      setAnchor(next?.distractor_anchor ?? '');
    }).catch(problem => { if (!controller.signal.aborted) setError(problem.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [path, revision]);

  async function update(method: 'PUT' | 'DELETE') {
    setPending(true);
    setError('');
    try {
      const request = method === 'DELETE' ? { method } : {
        method, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ case_revision: revision, distractor_anchor: anchor.trim(), confirm_reviewed: confirmed }),
      };
      const response = await check(await sessionFetch(path, request));
      setApproval(await response.json());
      setConfirmed(false);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : '训练样本操作未完成。');
    } finally {
      setPending(false);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void update('PUT');
  }

  return <section className="draft-card" aria-label="训练样本">
    <h3>训练样本</h3>
    <p>批准后，同题及派生用例将从后续扩展评测中排除。撤销后可停止导出。</p>
    <form className="feedback-form" onSubmit={submit}>
      <label className="feedback-context">公开干扰短语<input value={anchor} maxLength={160} onChange={event => setAnchor(event.target.value)} required /></label>
      <label><input type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} /> 已核实复现问题已脱敏，且干扰原文不能直接回答问题</label>
      <button type="submit" className="answer-action" disabled={loading || pending || !confirmed || anchor.trim().length < 2}>批准训练导出</button>
      {active && <button type="button" className="answer-action" disabled={pending} onClick={() => void update('DELETE')}>撤销训练导出</button>}
    </form>
    {approval && <p role="status">{active ? '已批准训练导出' : '已撤销训练导出'}</p>}
    {error && <p role="alert">{error}</p>}
  </section>;
}

export function TrainingExport() {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  async function download() {
    setPending(true);
    setError('');
    setNotice('');
    try {
      const response = await check(await sessionFetch('/api/v1/evals/training-examples.jsonl'));
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await response.blob());
      link.download = 'knowforge-training.jsonl';
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      setNotice(`已下载 ${response.headers.get('X-Sample-Count')} 条训练样本。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : '训练样本暂未下载。');
    } finally {
      setPending(false);
    }
  }

  return <section className="document-list" aria-labelledby="training-export">
    <div className="results-header">
      <h2 id="training-export">训练样本导出</h2>
      <button type="button" className="answer-action" disabled={pending} onClick={() => void download()}>下载 JSONL</button>
    </div>
    <p>导出已复核的证据筛选样本及公开来源。</p>
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
  </section>;
}

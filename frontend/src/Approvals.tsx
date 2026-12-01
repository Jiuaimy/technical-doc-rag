import { useEffect, useState } from 'react';
import { sessionFetch } from './session';

export type Approval = {
  id: string;
  run_id: number;
  summary: string;
  status: 'pending' | 'approved' | 'rejected' | 'saved';
  checkpoint_seq: number;
  draft_id: number | null;
};

const statusLabels = { pending: '待确认', approved: '已确认，待保存', rejected: '已取消', saved: '已保存' };

async function read<T>(response: Response): Promise<T> {
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  throw new Error(typeof body.detail === 'string' ? body.detail : '操作未完成，请重试。');
}

async function post(path: string, body: Record<string, string | number>): Promise<Approval> {
  return read(await sessionFetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }));
}

export function ApprovalCard({ initial, onSettled }: { initial: Approval; onSettled?: () => void }) {
  const [approval, setApproval] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function act(decision?: 'approve' | 'reject') {
    setBusy(true);
    setError('');
    try {
      let next = approval;
      if (decision) {
        next = await post(`/api/v1/approvals/${approval.id}:decide`, { decision });
        setApproval(next);
      }
      if (next.status === 'approved') {
        next = await post(`/api/v1/agent-runs/${next.run_id}:resume`, { seq: next.checkpoint_seq });
        setApproval(next);
      }
      onSettled?.();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : '操作未完成，请重试。');
    } finally {
      setBusy(false);
    }
  }

  return <section className="draft-card" aria-label={`工单草稿 · 运行 ${approval.run_id}`}>
    <h3>现场排障工单草稿</h3>
    <p className="draft-summary">{approval.summary}</p>
    <p className="draft-status" role="status">{statusLabels[approval.status]}{approval.draft_id !== null && ` · 草稿 #${approval.draft_id}`}</p>
    {(approval.status === 'pending' || approval.status === 'approved') && <div className="document-actions">
      <button type="button" className="submit" disabled={busy} onClick={() => void act(approval.status === 'pending' ? 'approve' : undefined)}>
        {approval.status === 'pending' ? '确认保存草稿' : '继续保存草稿'}
      </button>
      {approval.status === 'pending' && <button type="button" className="answer-action" disabled={busy} onClick={() => void act('reject')}>取消草稿</button>}
    </div>}
    {error && <p className="document-error" role="alert">{error}</p>}
  </section>;
}

export default function ApprovalsPage() {
  const [items, setItems] = useState<Approval[] | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    const query = cursor === null ? '' : `?before=${cursor}`;
    setError('');
    setItems(null);
    void sessionFetch(`/api/v1/approvals${query}`, { signal: controller.signal })
      .then(response => read<Approval[]>(response))
      .then(rows => { if (!controller.signal.aborted) setItems(rows); })
      .catch(failure => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [cursor]);

  return <main id="tasks">
    <section className="hero"><div className="hero-inner"><h1>任务草稿</h1><p>确认、恢复和查看当前账号的现场排障工单草稿。</p></div></section>
    <section className="document-list" aria-label="我的任务草稿">
      {error ? <p role="alert">{error}</p> : items === null ? <p role="status">正在读取草稿…</p> : items.length === 0 ? <p>当前没有任务草稿。</p> :
        items.map(item => <ApprovalCard key={item.id} initial={item} />)}
      <div className="document-actions">
        {cursor !== null && <button type="button" className="answer-action" onClick={() => setCursor(null)}>返回最新</button>}
        {items?.length === 20 && <button type="button" className="answer-action" onClick={() => setCursor(items[items.length - 1].run_id)}>更早草稿</button>}
      </div>
    </section>
  </main>;
}

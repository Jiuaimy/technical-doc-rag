import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { sessionFetch } from './session';
import TrainingExample from './TrainingExample';

type Expect = 'answer' | 'refuse';
type Candidate = {
  id: number; revision: number; question: string; expect: Expect; gold_anchor: string | null; accepted_at: string | null; source_current: boolean;
  trial_id: number | null; trial_status: 'queued' | 'running' | 'completed' | 'failed' | null; trial_passed: boolean | null;
};

async function read<T>(response: Response): Promise<T> {
  if (response.ok) return response.json();
  const data = await response.json().catch(() => ({}));
  throw new Error(typeof data.detail === 'string' ? data.detail : '候选用例操作未完成。');
}

export default function EvalCandidate({ path, feedbackRevision }: { path: string; feedbackRevision?: number }) {
  const [open, setOpen] = useState(false);
  const [candidate, setCandidate] = useState<Candidate | null>(null);
  const [question, setQuestion] = useState('');
  const [expect, setExpect] = useState<Expect>('answer');
  const [anchor, setAnchor] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setLoading(true);
    setError('');
    void sessionFetch(path, { signal: controller.signal }).then(response => read<Candidate | null>(response)).then(saved => {
      if (controller.signal.aborted) return;
      setCandidate(saved);
      setQuestion(saved?.question ?? '');
      setExpect(saved?.expect ?? 'answer');
      setAnchor(saved?.gold_anchor ?? '');
      setRunning(saved?.trial_status === 'queued' || saved?.trial_status === 'running');
    }).catch(failure => { if (!controller.signal.aborted) setError(failure.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [open, path, feedbackRevision]);

  useEffect(() => {
    if (!open || !running) return;
    const controller = new AbortController();
    let timer: number | undefined;
    async function poll() {
      try {
        const saved = await read<Candidate | null>(await sessionFetch(path, { signal: controller.signal }));
        if (controller.signal.aborted) return;
        setCandidate(saved);
        if (saved?.trial_status === 'queued' || saved?.trial_status === 'running') timer = window.setTimeout(() => void poll(), 1400);
        else setRunning(false);
      } catch (failure) {
        if (!controller.signal.aborted) {
          setError(failure instanceof Error ? failure.message : '请重新打开候选用例查看状态。');
          setRunning(false);
        }
      }
    }
    void poll();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [open, running, path]);

  async function act(work: () => Promise<void>) {
    setError('');
    setBusy(true);
    try {
      await work();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : '候选用例操作未完成。');
    } finally {
      setBusy(false);
    }
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void act(async () => {
      const saved = await read<Candidate>(await sessionFetch(path, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...(feedbackRevision === undefined ? {} : { feedback_revision: feedbackRevision }), question: question.trim(), expect,
          gold_anchor: expect === 'answer' ? anchor.trim() : null }),
      }));
      setCandidate(saved);
    });
  }

  const dirty = candidate?.question !== question.trim() || candidate?.expect !== expect ||
    (candidate?.gold_anchor ?? '') !== (expect === 'answer' ? anchor.trim() : '');
  const trialLabel = candidate?.trial_status === 'completed' ? (candidate.trial_passed ? '单例试跑通过' : '单例试跑未通过') :
    candidate?.trial_status === 'failed' ? '单例执行失败' : running ? '单例试跑中…' : '待试跑';
  return <details className="case-editor" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>评测用例回流</summary>
    {open && <>
      <p>从复核结论重新填写可共享的问题。回答型用例需匹配固定评测语料中的现行公开证据。</p>
      <form className="feedback-form" onSubmit={save}>
        <label className="feedback-context">脱敏复现问题<textarea aria-label="脱敏复现问题" value={question} maxLength={500} rows={2} onChange={event => setQuestion(event.target.value)} required /></label>
        <label>预期结果<select aria-label="预期结果" value={expect} onChange={event => setExpect(event.target.value as Expect)}>
          <option value="answer">带证据回答</option><option value="refuse">拒答</option>
        </select></label>
        {expect === 'answer' && <label className="feedback-context">证据关键短语<input value={anchor} maxLength={160} onChange={event => setAnchor(event.target.value)} required /></label>}
        <button type="submit" className="answer-action" disabled={busy || loading || running || !question.trim() || (expect === 'answer' && anchor.trim().length < 2)}>保存候选用例</button>
      </form>
      {candidate && <>
        <p role="status">{candidate.accepted_at ? (candidate.source_current ? '已收录' : '来源变化，已暂停使用') : trialLabel}{candidate.trial_id !== null && ` · 运行 #${candidate.trial_id}`}</p>
        {!candidate.source_current && <p>用例来源已变化，请按当前复核结论保存后再试跑。</p>}
        <div className="document-actions">
          <button type="button" className="answer-action" disabled={busy || running || dirty || !candidate.source_current || Boolean(candidate.accepted_at)} onClick={() => void act(async () => {
            await read(await sessionFetch('/api/v1/evals/runs', { method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ case_id: candidate.id }) }));
            setRunning(true);
          })}>试跑候选用例</button>
          <button type="button" className="answer-action" disabled={busy || running || dirty || !candidate.trial_passed || !candidate.source_current || Boolean(candidate.accepted_at)} onClick={() => void act(async () => {
            setCandidate(await read<Candidate>(await sessionFetch(`/api/v1/evals/cases/${candidate.id}:accept`, { method: 'POST' })));
          })}>收录到扩展评测集</button>
        </div>
        {candidate.accepted_at && candidate.source_current && <TrainingExample key={candidate.revision} caseId={candidate.id} revision={candidate.revision} />}
      </>}
      {error && <p role="alert">{error}</p>}
    </>}
  </details>;
}

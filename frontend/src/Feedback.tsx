import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import EvalCandidate from './EvalCandidate';
import { sessionFetch } from './session';
import type { SourceResolution } from './sourcePriority';
import ExecutionReview from './ExecutionReview';

const verdicts = { useful: '有用', useless: '未解决问题', wrong_citation: '引用错误', stale: '内容过时' };
type Verdict = keyof typeof verdicts;
type Feedback = { verdict: Verdict; review_context: string | null; revision: number };
type Citation = { cmark: string; snippet: string };
type Message = { id: number; question: string; citations: Citation[]; partial_citations: Citation[];
  withheld: boolean; refusal: { user_message: string } | null; source_resolution: SourceResolution | null;
  feedback: Feedback | null; created_at: string };
type History = { items: Message[]; next_before: number | null };

async function read<T>(response: Response): Promise<T> {
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  throw new Error(typeof body.detail === 'string' ? body.detail : '反馈服务暂不可用。');
}

export function FeedbackForm({ messageId, initial = null, onSaved }: { messageId: number; initial?: Feedback | null; onSaved?: () => void }) {
  const [verdict, setVerdict] = useState<Verdict | ''>(initial?.verdict ?? '');
  const [context, setContext] = useState(initial?.review_context ?? '');
  const [result, setResult] = useState<Feedback | null>(initial);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!verdict) return;
    setPending(true);
    setError('');
    try {
      const saved = await read<Feedback>(await sessionFetch(`/api/v1/messages/${messageId}/feedback`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ verdict, review_context: verdict === 'useful' ? null : context.trim() || null }),
      }));
      setResult(saved);
      onSaved?.();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : '反馈暂未提交。');
    } finally {
      setPending(false);
    }
  }

  return <form className="feedback-form" aria-label="反馈回答" onSubmit={event => void submit(event)}>
    <label>评价<select aria-label="评价" value={verdict} onChange={event => setVerdict(event.target.value as Verdict | '')}>
      <option value="">选择评价</option>{Object.entries(verdicts).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
    </select></label>
    {verdict && verdict !== 'useful' && <label className="feedback-context">供管理员复核的摘要
      <textarea value={context} onChange={event => setContext(event.target.value)} maxLength={300} rows={2} placeholder="可选，填写可共享的复现信息" />
    </label>}
    <button type="submit" className="answer-action" disabled={!verdict || pending}>提交反馈</button>
    {result && <span role="status">已记录 · {verdicts[result.verdict]}</span>}
    {error && <span role="alert">{error}</span>}
  </form>;
}

export function ConversationHistory({ sessionId, revision }: { sessionId: string; revision: number }) {
  const [open, setOpen] = useState(false);
  const [page, setPage] = useState<History | null>(null);
  const [before, setBefore] = useState<number | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setPage(null);
    setError('');
    const params = before === null ? '' : `?before=${before}`;
    void sessionFetch(`/api/v1/conversations/${sessionId}/messages${params}`, { signal: controller.signal })
      .then(response => read<History>(response))
      .then(next => { if (!controller.signal.aborted) setPage(next); })
      .catch(failure => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [open, sessionId, before, revision]);

  return <details className="document-list" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>当前对话历史</summary>
    {error ? <p role="alert">{error}</p> : page === null ? <p role="status">正在加载…</p> : page.items.length === 0 ? <p>当前对话没有已保存的问答。</p> :
      <ul className="conversation-history">{page.items.map(message => <li key={message.id}>
        <strong>{message.question}</strong>
        {message.withheld ? <p>当前权限或文档版本已变化，原引文暂不可查看。</p> : <>
          {message.refusal && <p>{message.refusal.user_message}</p>}
          {message.source_resolution && <p>当时按优先级采用文档 {message.source_resolution.document_id}。</p>}
          {message.citations.map(item => <blockquote key={item.cmark}>{item.snippet}</blockquote>)}
          {message.source_resolution && <p>其他来源的冲突原文</p>}
          {message.partial_citations.map(item => <blockquote key={item.cmark}>{item.snippet}</blockquote>)}
        </>}
        <FeedbackForm messageId={message.id} initial={message.feedback} />
      </li>)}</ul>}
    <div className="document-actions">
      {before !== null && <button type="button" className="answer-action" onClick={() => setBefore(null)}>返回最新</button>}
      {page?.next_before && <button type="button" className="answer-action" onClick={() => setBefore(page.next_before)}>更早消息</button>}
    </div>
  </details>;
}

const qualities = { excellent: '优秀', acceptable: '合格', poor: '较差', severe: '严重问题' };
const issues = { unsupported: '证据不支持', logic: '逻辑错误', off_topic: '答非所问', format: '格式错误', verbose: '内容冗长' };
type ReviewCase = { message_id: number; run_id: number; verdict: Verdict; review_context: string | null; revision: number;
  quality: keyof typeof qualities | null; issue: keyof typeof issues | null };
type ReviewPage = { items: ReviewCase[]; next_before: number | null; useful: number; total: number };

export default function FeedbackReviewPage() {
  const [page, setPage] = useState<ReviewPage | null>(null);
  const [before, setBefore] = useState<number | null>(null);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setError('');
    setPage(null);
    const params = before === null ? '' : `?before=${before}`;
    void sessionFetch(`/api/v1/feedback/review${params}`, { signal: controller.signal })
      .then(response => read<ReviewPage>(response))
      .then(items => { if (!controller.signal.aborted) setPage(items); })
      .catch(failure => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [before, revision]);

  return <main id="feedback">
    <section className="hero"><div className="hero-inner"><h1>反馈复核</h1><p>核查同企业的用户反馈与执行异常。</p></div></section>
    <section className="document-list" aria-labelledby="feedback-queue">
      <div className="results-header"><h2 id="feedback-queue">负反馈样本</h2><button type="button" className="answer-action" onClick={() => setRevision(value => value + 1)}>刷新</button></div>
      {error ? <p role="alert">{error}</p> : page === null ? <p role="status">正在加载反馈…</p> : <>
        <p>有依据回答采纳率 {page.total ? `${(100 * page.useful / page.total).toFixed(1)}%（${page.useful}/${page.total} 份评价）` : '暂无评价'}</p>
        {page.items.length === 0 ? <p>当前没有负反馈。</p> : page.items.map(item => <ReviewForm key={`${item.message_id}-${item.revision}`} initial={item} />)}
      </>}
      <div className="document-actions">
        {before !== null && <button type="button" className="answer-action" onClick={() => setBefore(null)}>返回最新</button>}
        {page?.next_before && <button type="button" className="answer-action" onClick={() => setBefore(page.next_before)}>更早样本</button>}
      </div>
    </section>
    <ExecutionReview />
  </main>;
}

function ReviewForm({ initial }: { initial: ReviewCase }) {
  const [item, setItem] = useState(initial);
  const [quality, setQuality] = useState(item.quality ?? '');
  const [issue, setIssue] = useState(item.issue ?? '');
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      setItem(await read<ReviewCase>(await sessionFetch(`/api/v1/feedback/${item.message_id}/review`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision: item.revision, quality, issue }),
      })));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : '复核未完成。');
    } finally {
      setPending(false);
    }
  }

  return <section className="draft-card" aria-label={`反馈样本 #${item.message_id}`}>
    <h3>运行 #{item.run_id} · {verdicts[item.verdict]}</h3>
    {item.review_context && <p className="draft-summary">{item.review_context}</p>}
    <p className="draft-status" role="status">{item.quality && item.issue ? `已复核 · ${qualities[item.quality]} · ${issues[item.issue]}` : '待复核'}</p>
    <form className="feedback-form" onSubmit={event => void submit(event)}>
      <label>质量等级<select value={quality} onChange={event => setQuality(event.target.value as typeof quality)}><option value="">请选择</option>
        {Object.entries(qualities).map(([key, label]) => <option value={key} key={key}>{label}</option>)}
      </select></label>
      <label>问题类型<select value={issue} onChange={event => setIssue(event.target.value as typeof issue)}><option value="">请选择</option>
        {Object.entries(issues).map(([key, label]) => <option value={key} key={key}>{label}</option>)}
      </select></label>
      <button type="submit" className="answer-action" disabled={!quality || !issue || pending}>保存复核</button>
    </form>
    {error && <p role="alert">{error}</p>}
    {item.quality && <EvalCandidate path={`/api/v1/feedback/${item.message_id}/eval-case`} feedbackRevision={item.revision} />}
  </section>;
}

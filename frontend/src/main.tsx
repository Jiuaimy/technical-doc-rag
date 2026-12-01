import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import AnswerPanel from './AnswerPanel';
import DocumentsPage from './DocumentsPage';
import SignIn from './SignIn';
import { endSession, sessionFetch } from './session';
import type { User } from './session';
import './styles.css';

type Mode = 'keyword' | 'vector' | 'hybrid' | 'bm25';
type Hit = {
  chunk_id: number;
  document_id: number;
  ordinal: number;
  heading_path: string[];
  content: string;
  score: number;
  rerank_score?: number | null;
  page: number | null;
  source_uri: string | null;
  keyword_rank: number | null;
  vector_rank: number | null;
};
type View = { status: 'loading' } | { status: 'ready'; hits: Hit[] } | { status: 'error'; message: string };

const repairExamples = [
  { label: 'E17 联网故障', query: 'E17 联网故障怎么处理？' },
  { label: '网关拿不到地址', query: '网关一直拿不到地址怎么办' },
];

const modes = { hybrid: '混合', keyword: '关键词', vector: '向量', bm25: 'BM25' } as const;
const scoreLabels = { hybrid: 'RRF 融合分', keyword: '关键词相似度', vector: '余弦相似度', bm25: 'BM25 相关度' } as const;

function App({ user, onLogout }: { user: User; onLogout: () => void }) {
  const [logoutError, setLogoutError] = useState('');
  const [logoutPending, setLogoutPending] = useState(false);
  const [hash, setHash] = useState(window.location.hash);

  useEffect(() => {
    const change = () => setHash(window.location.hash);
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);

  async function logout() {
    setLogoutPending(true);
    setLogoutError('');
    try {
      await endSession();
      onLogout();
    } catch (error) {
      setLogoutError(error instanceof Error ? error.message : '退出登录失败。');
      setLogoutPending(false);
    }
  }

  const documentView = hash === '#documents';
  const pageTitle = documentView ? '文档库' : '知识检索';
  return <div className="shell">
    <aside className="rail">
      <a className="brand" href="#workspace" aria-label="KnowForge 工作台">
        <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
        <span>KnowForge<small>个人知识库</small></span>
      </a>
      <nav aria-label="工作台导航">
        <a className="nav-link" href="#workspace" aria-current={!documentView ? 'page' : undefined}><span className="lens" aria-hidden="true" />知识检索</a>
        <a className="nav-link" href="#documents" aria-current={documentView ? 'page' : undefined}><span className="nav-doc" aria-hidden="true">≡</span>文档库</a>
      </nav>
      <div className="rail-footer"><span className="rail-dot" />本地知识库</div>
    </aside>
    <div className="workspace" id="workspace">
      <header className="topbar">
        <span>工作台 <b>/</b> <strong>{pageTitle}</strong></span>
        <div className="account"><span>{user.username}</span><button className="answer-action" type="button" disabled={logoutPending} onClick={() => void logout()}>退出</button></div>
      </header>
      {logoutError && <p role="alert" className="logout-error">{logoutError}</p>}
      {documentView ? <DocumentsPage user={user} /> : <KnowledgePage />}
    </div>
  </div>;
}

function KnowledgePage() {
  const examples = repairExamples;
  const [asking, setAsking] = useState(false);
  const [query, setQuery] = useState(examples[0].query);
  const [request, setRequest] = useState<{ query: string; mode: Mode }>({ query: examples[0].query, mode: 'hybrid' });
  const [view, setView] = useState<View>({ status: 'loading' });
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [ask, setAsk] = useState<{ question: string; id: number } | null>(null);

  function search(text: string, mode: Mode) {
    if (!text.trim()) return;
    setView({ status: 'loading' });
    setAsk(null);
    setAsking(false);
    setSelectedId(null);
    setRequest({ query: text.trim(), mode });
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    search(query, request.mode);
  }

  function askQuestion() {
    setAsking(true);
    setAsk({ question: query.trim(), id: performance.now() });
  }

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({ q: request.query, mode: request.mode });

    async function load() {
      try {
        const response = await sessionFetch(`/api/v1/search/retrieve?${params}`, { signal: controller.signal });
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(typeof error.detail === 'string' ? error.detail : '检索失败，请重试。');
        }
        const hits: Hit[] = await response.json();
        if (!controller.signal.aborted) setView({ status: 'ready', hits });
      } catch (error) {
        if (!controller.signal.aborted) {
          setView({ status: 'error', message: error instanceof TypeError ? '暂时无法连接 KnowForge，请检查本地服务。' : error instanceof Error ? error.message : '检索失败，请重试。' });
        }
      }
    }

    void load();
    return () => controller.abort();
  }, [request]);

  const hits = view.status === 'ready' ? view.hits : [];
  const active = hits.find(hit => hit.chunk_id === selectedId) ?? hits[0];
  const scoreDigits = request.mode === 'hybrid' ? 5 : 3;
  const resultStatus = {
    loading: '正在检索…',
    ready: hits.length ? `命中 ${hits.length} 个片段` : '证据不足',
    error: '检索暂不可用',
  }[view.status];

  return (
        <main>
          <section className="hero" aria-labelledby="page-title">
            <div className="hero-inner">
              <h1 id="page-title">知识检索</h1>
              <p>检索已发布文档，查看带原文引用的回答。</p>
              <form className="search" onSubmit={submit}>
                <span className="lens" aria-hidden="true" />
                <input aria-label="检索问题" value={query} onChange={event => setQuery(event.target.value)} maxLength={500} placeholder="输入问题或故障码" required />
                <button className="submit" type="submit" disabled={!query.trim()}>检索 <span aria-hidden="true">↗</span></button>
                <button className="answer-action ask-action" type="button" disabled={!query.trim() || asking} onClick={askQuestion}>问答</button>
              </form>
              <div className="examples">
                <span>试试</span>
                {examples.map(example => <button type="button" key={example.label} onClick={() => { setQuery(example.query); search(example.query, request.mode); }}>{example.label} <span aria-hidden="true">↗</span></button>)}
              </div>
            </div>
          </section>

          {ask && <AnswerPanel key={ask.id} question={ask.question} setAsking={setAsking} />}

          <div className="results-layout">
            <section aria-labelledby="results-heading" className="results">
              <div className="results-header">
                <div>
                  <h2 id="results-heading">检索结果</h2>
                  <p role="status">{resultStatus}</p>
                </div>
                <div className="modes" role="group" aria-label="检索模式">
                  {(Object.keys(modes) as Mode[]).map(mode => (
                    <button type="button" key={mode} aria-pressed={request.mode === mode} onClick={() => search(query.trim() || request.query, mode)}>{modes[mode]}</button>
                  ))}
                </div>
              </div>

              {view.status === 'loading' && <div className="notice">正在从知识库查找相关原文。</div>}
              {view.status === 'error' && <div className="notice" role="alert">{view.message}<button type="button" onClick={() => search(request.query, request.mode)}>重试</button></div>}
              {view.status === 'ready' && !hits.length && <div className="notice"><strong>当前知识库未找到足够相关的证据</strong><p>{request.mode === 'keyword' ? '可以输入故障码，或切换为混合检索。' : '试试补充设备型号或故障现象。'}</p></div>}

              {hits.length > 0 && (
                <ul className="hits">
                  {hits.map(hit => (
                    <li key={hit.chunk_id}>
                      <button className="hit" type="button" aria-pressed={active?.chunk_id === hit.chunk_id} onClick={() => setSelectedId(hit.chunk_id)}>
                        <span className="hit-title">{hit.heading_path.at(-1) || '正文片段'}</span>
                        <span className="score" title={typeof hit.rerank_score === 'number' ? '交叉编码相关性分' : scoreLabels[request.mode]}>{typeof hit.rerank_score === 'number' ? hit.rerank_score.toFixed(3) : hit.score.toFixed(scoreDigits)}</span>
                        <span className="hit-source">{hit.heading_path[0] || `文档 ${hit.document_id}`} · 块 {hit.ordinal}</span>
                        <span className="hit-preview">{hit.content}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <aside className="evidence" aria-labelledby="evidence-heading" aria-live="polite">
              <div className="evidence-top"><span className="document-icon" aria-hidden="true">≡</span><h2 id="evidence-heading">原文证据</h2></div>
              {active ? (
                <>
                  <p className="evidence-path">{active.heading_path.join(' / ') || `文档 ${active.document_id}`}</p>
                  <blockquote>{active.content}</blockquote>
                  <dl>
                    <div><dt>来源</dt><dd>文档 {active.document_id} / 块 {active.ordinal}{active.page !== null && ` · 第 ${active.page} 页`}</dd></div>
                    {active.source_uri?.startsWith('https://') && <div><dt>上游原文</dt><dd><a className="source-link" href={active.source_uri} target="_blank" rel="noreferrer">查看原文 ↗</a></dd></div>}
                    {typeof active.rerank_score === 'number' && <div><dt>交叉编码相关性分</dt><dd>{active.rerank_score.toFixed(3)}</dd></div>}
                    <div><dt>{scoreLabels[request.mode]}</dt><dd>{active.score.toFixed(scoreDigits)}</dd></div>
                    {request.mode === 'hybrid' && <>
                      <div><dt>关键词排名</dt><dd>{active.keyword_rank ?? '未召回'}</dd></div>
                      <div><dt>向量排名</dt><dd>{active.vector_rank ?? '未召回'}</dd></div>
                    </>}
                  </dl>
                </>
              ) : <p className="evidence-path">选中检索结果后，可在这里查看完整片段。</p>}
            </aside>
          </div>
        </main>
  );
}

function AuthGate() {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    function onExpired() { setUser(null); }
    window.addEventListener('knowforge-login-required', onExpired);
    void sessionFetch('/api/v1/auth/me', { signal: controller.signal })
      .then(async response => {
        if (response.ok) setUser(await response.json());
        else if (response.status !== 401) setError('暂时无法加载登录状态。');
      })
      .catch(() => { if (!controller.signal.aborted) setError('无法连接 KnowForge 服务。'); })
      .finally(() => { if (!controller.signal.aborted) setReady(true); });
    return () => {
      controller.abort();
      window.removeEventListener('knowforge-login-required', onExpired);
    };
  }, []);

  if (!ready) return <main role="status">正在加载工作台…</main>;
  return user ? <App key={`${user.tenant_code}/${user.id}`} user={user} onLogout={() => setUser(null)} />
    : <SignIn onLogin={setUser} initialError={error} />;
}

createRoot(document.getElementById('root')!).render(<AuthGate />);

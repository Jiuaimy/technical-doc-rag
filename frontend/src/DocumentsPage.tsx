import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { sessionFetch } from './session';
import type { User } from './session';

type Lifecycle = 'draft' | 'active' | 'archived' | 'abolished';
type Ingestion = 'queued' | 'processing' | 'ready' | 'failed';
type DocumentRow = {
  id: number; title: string; source_name: string | null; source_uri: string | null; owner_dept: string | null;
  version: string | null; series_key: string | null; superseded: boolean;
  status: Lifecycle; effective_at: string | null; expire_at: string | null;
  lifecycle_version: number; ingestion_status: Ingestion; error_code: string | null; chunk_count: number; can_manage: boolean;
  source_priority: number;
};
type Receipt = { document_id: number; task_id: string; ingestion_status: Ingestion; duplicate: boolean };
type DocumentPage = { items: DocumentRow[]; page: number; has_more: boolean };

const stages: Record<Lifecycle, string> = { draft: '草稿', active: '已发布', archived: '已归档', abolished: '已废止' };
const ingestionLabels: Record<Ingestion, string> = { queued: '等待处理', processing: '正在建立索引', ready: '索引就绪', failed: '处理失败' };
const failureLabels: Record<string, string> = {
  invalid_markdown: '未解析到可用 Markdown 正文', invalid_html: '未解析到可用 HTML 正文',
  invalid_pdf: 'PDF 无法解析或需要密码', pdf_no_text: 'PDF 未识别出文字',
  invalid_docx: 'DOCX 无法解析或没有正文', docx_package_too_large: 'DOCX 解压后超过大小限制',
  too_many_pdf_pages: 'PDF 超过 100 页，请拆分后上传', too_many_ocr_pages: '扫描页超过 20 页，请拆分后上传',
  too_many_chunks: '文档过长，请拆分后上传', worker_timeout: '处理超时', processing_failed: '索引构建失败',
};

async function check(response: Response): Promise<Response> {
  if (response.ok) return response;
  const body = await response.json().catch(() => ({}));
  throw new Error(typeof body.detail === 'string' ? body.detail : '请求未完成，请稍后重试。');
}

export default function DocumentsPage({ user }: { user: User }) {
  const [page, setPage] = useState(1);
  const [revision, setRevision] = useState(0);
  const [data, setData] = useState<DocumentPage | null>(null);
  const [listError, setListError] = useState('');
  const [notice, setNotice] = useState('');
  const [actionError, setActionError] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    setListError('');
    setData(null);

    async function load() {
      try {
        const response = await check(await sessionFetch(`/api/v1/documents?page=${page}`, { signal: controller.signal }));
        const next: DocumentPage = await response.json();
        if (controller.signal.aborted) return;
        setData(next);
        if (next.items.some(doc => doc.ingestion_status === 'queued' || doc.ingestion_status === 'processing')) {
          timer = window.setTimeout(() => void load(), 1400);
        }
      } catch (error) {
        if (!controller.signal.aborted) setListError(error instanceof Error ? error.message : '无法读取文档。');
      }
    }

    void load();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [page, revision]);

  async function action(work: () => Promise<string>) {
    setBusy(true);
    setNotice('');
    setActionError('');
    try {
      setNotice(await work());
      setRevision(value => value + 1);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : '操作未完成。');
    } finally {
      setBusy(false);
    }
  }

  function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const body = new FormData(form);
    const files = body.getAll('files').filter((file): file is File => file instanceof File && !!file.name);
    if (files.length < 1 || files.length > 5) {
      setActionError('请一次选择 1 至 5 个文件。');
      return;
    }
    if (files.length === 1) {
      body.delete('files');
      body.append('file', files[0]);
    }
    void action(async () => {
      const suffix = files.length > 1 ? ':batch_ingest' : '';
      const response = await check(await sessionFetch(`/api/v1/documents${suffix}`, { method: 'POST', body }));
      const result: Receipt | Receipt[] = await response.json();
      const receipts = Array.isArray(result) ? result : [result];
      const duplicates = receipts.filter(receipt => receipt.duplicate).length;
      form.reset();
      setPage(1);
      return duplicates ? `提交 ${receipts.length - duplicates} 份，复用 ${duplicates} 份相同文件。` : `已提交 ${receipts.length} 份文件，索引就绪后可发布。`;
    });
  }

  function changeStage(doc: DocumentRow, status: Exclude<Lifecycle, 'draft'>) {
    if (status === 'abolished' && !window.confirm(`废止「${doc.title}」后将无法重新发布。确认废止？`)) return;
    void action(async () => {
      await check(await sessionFetch(`/api/v1/documents/${doc.id}/status`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status, lifecycle_version: doc.lifecycle_version }),
      }));
      return `「${doc.title}」${stages[status]}。`;
    });
  }

  function retry(doc: DocumentRow) {
    void action(async () => {
      await check(await sessionFetch(`/api/v1/documents/${doc.id}/retry`, { method: 'POST' }));
      return '已重新提交处理任务。';
    });
  }

  return <main id="documents">
    <section className="hero"><div className="hero-inner">
      <h1>文档库</h1><p>上传、发布和管理你的知识资料。</p>
    </div></section>
    {user.role === 'dept_admin' && <section className="document-upload" aria-labelledby="upload-title">
      <h2 id="upload-title">上传文档</h2>
      <p>支持 PDF 和 DOCX。每批最多 5 个文件，每个最多 2 MiB。</p>
      <form onSubmit={upload}>
        <label className="upload-file">选择文件<input type="file" name="files" accept=".pdf,.docx" multiple required /></label>
        <button className="submit" type="submit" disabled={busy}>提交上传</button>
      </form>
    </section>}
    {notice && <p className="document-notice" role="status">{notice}</p>}
    {actionError && <p className="document-error" role="alert">{actionError}</p>}

    <section className="document-list" aria-labelledby="document-list-title">
      <div className="results-header"><h2 id="document-list-title">文档</h2><button className="answer-action" type="button" onClick={() => setRevision(value => value + 1)}>刷新</button></div>
      {listError ? <p role="alert">{listError}</p> : !data ? <p role="status">正在读取文档…</p> : !data.items.length ? <p>当前没有可查看的文档。</p> : (
        <ul>{data.items.map(doc => <li key={doc.id} className="document-line">
          <div className="document-meta">
            <h3>{doc.title}</h3>
            <p>{doc.source_name ?? '示例资料'}{doc.version && ` · ${doc.version}`} · {doc.chunk_count} 个片段</p>
            {doc.series_key && <p>系列 {doc.series_key}</p>}
            {doc.source_uri?.startsWith('https://') && <a className="source-link" href={doc.source_uri} target="_blank" rel="noreferrer">上游原文 ↗</a>}
            {(doc.effective_at || doc.expire_at) && <p>有效期 {doc.effective_at ?? '立即生效'} 至 {doc.expire_at ?? '长期有效'}</p>}
            <p className="document-state">{doc.superseded ? '已被新版取代' : stages[doc.status]} · {ingestionLabels[doc.ingestion_status]}{doc.error_code && ` · ${failureLabels[doc.error_code] ?? '稍后重试'}`}</p>
          </div>
          {doc.can_manage && <div className="document-actions">
            {doc.ingestion_status === 'ready' && ['draft', 'archived'].includes(doc.status) && <button type="button" className="answer-action" disabled={busy} onClick={() => changeStage(doc, 'active')}>发布</button>}
            {doc.status === 'active' && <button type="button" className="answer-action" disabled={busy} onClick={() => changeStage(doc, 'archived')}>归档</button>}
            {doc.status === 'archived' && <button type="button" className="answer-action" disabled={busy} onClick={() => changeStage(doc, 'abolished')}>废止</button>}
            {doc.status === 'draft' && doc.ingestion_status === 'failed' && ['processing_failed', 'worker_timeout'].includes(doc.error_code ?? '') && <button type="button" className="answer-action" disabled={busy} onClick={() => retry(doc)}>重试</button>}
          </div>}
        </li>)}</ul>
      )}
      {(page > 1 || data?.has_more) && <div className="document-actions">
        <button className="answer-action" type="button" disabled={page === 1} onClick={() => setPage(value => value - 1)}>上一页</button>
        <button className="answer-action" type="button" disabled={!data?.has_more} onClick={() => setPage(value => value + 1)}>下一页</button>
      </div>}
    </section>
  </main>;
}

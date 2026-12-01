import { useState } from 'react';
import type { FormEvent } from 'react';
import { sessionFetch } from './session';

type AuditTrace = {
  run_id: number;
  status: string;
  harness_version: string;
  steps: { seq: number; step_type: string; latency_ms: number | null; details: Record<string, unknown> }[];
};

export default function AuditPage() {
  const [runId, setRunId] = useState('');
  const [trace, setTrace] = useState<AuditTrace | null>(null);
  const [notice, setNotice] = useState('');
  const [pending, setPending] = useState(false);

  async function replay(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setTrace(null);
    setNotice('');
    setPending(true);
    try {
      const response = await sessionFetch(`/api/v1/agent-runs/${runId}/trace`);
      if (!response.ok) throw new Error(response.status === 404 ? '没有找到该执行记录。' : '暂时无法加载审计轨迹。');
      setTrace(await response.json());
    } catch (error) {
      setNotice(error instanceof Error ? error.message : '暂时无法加载审计轨迹。');
    } finally {
      setPending(false);
    }
  }

  return <main>
    <section className="hero"><div className="hero-inner">
      <h1>审计轨迹</h1>
      <p>按运行编号查看本企业的执行步骤。</p>
      <form className="search" onSubmit={event => void replay(event)}>
        <input aria-label="运行编号" placeholder="输入运行编号" inputMode="numeric" pattern="[0-9]+" maxLength={19} value={runId} onChange={event => setRunId(event.target.value)} required />
        <button type="submit" className="submit" disabled={pending}>查看轨迹</button>
      </form>
    </div></section>
    {notice && <p className="answer-panel" role="status">{notice}</p>}
    {trace && <section className="answer-panel" aria-label="运行记录">
      <h2>运行 #{trace.run_id}</h2>
      <p className="evidence-path">{trace.status} · Harness {trace.harness_version}</p>
      <ol className="audit-steps">{trace.steps.map(step => <li key={step.seq}><strong>{step.step_type}</strong>{step.latency_ms !== null && ` · ${step.latency_ms} ms`}<pre>{JSON.stringify(step.details, null, 2)}</pre></li>)}</ol>
    </section>}
  </main>;
}

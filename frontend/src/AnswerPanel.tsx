import { useEffect, useState } from 'react';
import { sessionFetch } from './session';
import { sourcePriorityLabels } from './sourcePriority';
import type { SourceResolution } from './sourcePriority';

type Citation = { cmark: string; chunk_id: number; document_id: number; ordinal: number; heading_path: string[]; snippet: string; page: number | null; source_uri: string | null };
type Step = { seq: number; step_type: string; details: Record<string, unknown>; latency_ms: number | null };
type VersionNote = { document_id: number; version: string; effective_at: string; has_previous: boolean };
type Answer = { citations: Citation[]; partial_citations?: Citation[]; refusal: { code: string; user_message: string } | null; version_notes?: VersionNote[]; source_resolution?: SourceResolution | null };

const stepLabels: Record<string, string> = {
  run_intake: '记录问答请求',
  query_rewrite: '解析追问上下文',
  query_plan: '模型规划检索',
  multi_hop_plan: '拆分子问题',
  multi_hop_lookup: '检索子问题',
  retrieval: '检索知识库',
  llm_call: '模型筛选证据',
  evidence_relevance: '核验证据相关性',
  source_conflict: '检查资料冲突',
  guardrail: '校验引用',
  approval: '等待草稿确认',
  approval_decision: '记录审批决定',
  tool_call: '保存工单草稿',
  tool_unavailable: '工单草稿暂不可用',
  error: '执行中断',
};
const tierLabels: Record<string, string> = { economy: '经济档', balanced: '均衡档', performance: '性能档' };

export default function AnswerPanel({ question, setAsking }: {
  question: string; setAsking: (value: boolean) => void;
}) {
  const [runId, setRunId] = useState<number | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState('');
  const [active, setActive] = useState<Citation | null>(null);
  const pending = !answer && !error;
  const displayedCitations = answer?.citations.length ? answer.citations : answer?.partial_citations ?? [];

  useEffect(() => {
    const controller = new AbortController();

    async function streamAnswer() {
      try {
        const response = await sessionFetch('/api/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question }),
          signal: controller.signal,
        });
        if (!response.ok || !response.body) throw new Error('问答服务暂不可用，请稍后重试。');
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        let buffer = '';
        let completed = false;

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (controller.signal.aborted) return;
          buffer += value;
          const frames = buffer.split('\n\n');
          buffer = frames.pop() ?? '';
          for (const frame of frames) {
            const [type, raw] = frame.split('\n');
            if (!raw?.startsWith('data: ')) continue;
            const data = JSON.parse(raw.slice(6));
            switch (type) {
              case 'event: run_started': setRunId(data.run_id); break;
              case 'event: harness_step': setSteps(current => [...current, data as Step]); break;
              case 'event: answer_done': setAnswer(data); completed = true; break;
              case 'event: run_error': setError(data.message); completed = true; break;
            }
          }
        }
        if (!completed) throw new Error('问答连接已中断，请重试。');
      } catch (failure) {
        if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : '问答失败，请重试。');
      } finally {
        if (!controller.signal.aborted) setAsking(false);
      }
    }

    void streamAnswer();
    return () => controller.abort();
  }, [question, setAsking]);

  function citationList(citations: Citation[]) {
    return <ul className="answer-lines">
      {citations.map(citation => <li key={citation.cmark}>{citation.snippet} <button type="button" onClick={() => setActive(citation)} aria-label={`查看引用 ${citation.cmark}`} aria-pressed={active?.cmark === citation.cmark}>[{citation.cmark}]</button></li>)}
    </ul>;
  }

  return (
    <section className="answer-panel" aria-labelledby="answer-title">
      <div className="answer-header">
        <div><h2 id="answer-title">依据回答</h2><p>{question}</p></div>
      </div>
      {pending && <p className="answer-state" role="status">{steps.length ? `${stepLabels[steps.at(-1)!.step_type]}已完成，正在处理…` : '正在查找可引用的原文…'}</p>}
      {error && <p className="answer-state" role="alert">{error}</p>}
      {steps.some(step => step.details.model_fallback === true) &&
        <p className="answer-state" role="status">本次已切换至备用模型，响应可能较慢。</p>}
      {answer?.refusal && <p className="answer-state">{answer.refusal.user_message}</p>}
      {answer?.refusal?.code === 'source_conflict' && <h3>相互冲突的原文</h3>}
      {answer?.source_resolution && <p className="answer-state">
        按来源优先级采用「{answer.citations[0]?.heading_path[0] ?? `文档 ${answer.source_resolution.document_id}`}」，
        档位为{sourcePriorityLabels[answer.source_resolution.source_priority]}。
      </p>}
      {answer?.version_notes?.map(note => <p className="answer-state" key={note.document_id}>
        文档 {note.document_id} 采用 {note.version}，自 {note.effective_at} 生效。{note.has_previous && '同系列的较早版本已被取代。'}
      </p>)}
      {!!displayedCitations.length && citationList(displayedCitations)}
      {answer?.source_resolution && !!answer.partial_citations?.length && <>
        <h3>其他来源的冲突原文</h3>
        {citationList(answer.partial_citations)}
      </>}
      {active && <div className="answer-citation" aria-live="polite">
        <strong>{active.heading_path.join(' / ') || `文档 ${active.document_id}`}</strong>
        <p>文档 {active.document_id} · 块 {active.ordinal}{active.page !== null && ` · 第 ${active.page} 页`}</p>
        {active.source_uri?.startsWith('https://') && <a className="source-link" href={active.source_uri} target="_blank" rel="noreferrer">上游原文 ↗</a>}
        <blockquote>{active.snippet}</blockquote>
      </div>}
      {!!steps.length && (
        <details className="answer-trace">
          <summary>执行步骤 {runId !== null && <span>#{runId}</span>}</summary>
          <ol>{steps.map(step => <li key={step.seq}>{stepLabels[step.step_type] ?? step.step_type}
            {step.details.hop === 'owner' && ' · 负责团队'}
            {step.details.hop === 'process' && ' · 团队流程'}
            {step.details.hop === 'branch_1' && ' · 子问题一'}
            {step.details.hop === 'branch_2' && ' · 子问题二'}
            {typeof step.details.candidate_count === 'number' && ` · ${step.details.candidate_count} 个候选块`}
            {typeof step.details.classification_filtered === 'number' && step.details.classification_filtered > 0 && ' · 已按单一密级筛选'}
            {step.details.recall_cache === 'hit' && ' · 召回缓存命中'}
            {step.details.lexical === 'bm25' && ' · BM25'}
            {typeof step.details.citation_count === 'number' && ` · ${step.details.citation_count} 条引用`}
            {step.details.decision === 'source_priority_applied' && ' · 已按来源优先级选用'}
            {typeof step.details.model_tier === 'string' && ` · ${tierLabels[step.details.model_tier] ?? step.details.model_tier}`}
            {typeof step.details.prompt_version === 'string' && <>
              {' · '}<span title={typeof step.details.prompt_sha256 === 'string' ? step.details.prompt_sha256 : undefined}>{step.details.prompt_version}</span>
            </>}
            {step.details.model_fallback === true && ' · 备用模型'}
            {typeof step.details.supported_count === 'number' && ` · ${step.details.supported_count} 条通过`}
            {step.latency_ms !== null && ` · ${step.latency_ms} ms`}
          </li>)}</ol>
        </details>
      )}
    </section>
  );
}

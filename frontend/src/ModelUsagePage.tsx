import { useEffect, useState } from 'react';
import { sessionFetch } from './session';

type Usage = {
  calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  missing_usage: number;
  unpriced_calls: number;
  known_cost_usd: string;
};
type DailyUsage = Usage & { day: string; questions: number; cost_per_question_usd: string | null };
type UsageReport = {
  daily: DailyUsage[];
  steps: (Usage & { step_type: string })[];
};
const stages: Record<string, string> = {
  llm_call: '证据筛选',
  query_rewrite: '追问改写',
  query_plan: '检索规划',
  multi_hop_lookup: '多跳分支',
};
const number = new Intl.NumberFormat('zh-CN');
const dollars = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 10 });

function cost(value: string): string {
  const amount = Number(value);
  return amount > 0 && amount < 1e-10 ? '<$0.0000000001' : dollars.format(amount);
}

export default function ModelUsagePage() {
  const [days, setDays] = useState(7);
  const [report, setReport] = useState<UsageReport | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setReport(null);
    setError('');
    async function load() {
      try {
        const response = await sessionFetch(`/api/v1/model-usage?days=${days}`, { signal: controller.signal });
        if (!response.ok) throw new Error('暂时无法读取模型用量。');
        const data: UsageReport = await response.json();
        if (!controller.signal.aborted) setReport(data);
      } catch {
        if (!controller.signal.aborted) setError('暂时无法读取模型用量。');
      }
    }
    void load();
    return () => controller.abort();
  }, [days]);

  const maximum = Math.max(0, ...(report?.daily.map(day => Number(day.cost_per_question_usd)) ?? []));
  return <main>
    <section className="hero"><div className="hero-inner">
      <h1>模型用量</h1>
      <p>本企业问答的生成模型用量与费用估算。</p>
      <label className="usage-range">统计范围
        <select value={days} onChange={event => setDays(Number(event.target.value))}>
          <option value={7}>近 7 天</option>
          <option value={30}>近 30 天</option>
          <option value={90}>近 90 天</option>
        </select>
      </label>
    </div></section>
    {error && <p className="answer-panel" role="alert">{error}</p>}
    {!error && !report && <p className="answer-panel" role="status">正在加载…</p>}
    {report && <>
      <section className="answer-panel" aria-labelledby="daily-usage">
        <h2 id="daily-usage">每日用量</h2>
        <p className="evidence-path">按 UTC 日期归属。当天有调用缺少用量或单价时，完整每问费用待估。</p>
        <div className="usage-table"><table>
          <thead><tr><th scope="col">日期</th><th scope="col">问答请求</th><th scope="col">调用</th><th scope="col">已记录 token</th><th scope="col">估算费用 / 问答</th></tr></thead>
          <tbody>{report.daily.map(day => {
            const average = day.cost_per_question_usd;
            const width = !maximum || average === null ? 0 : Number(average) / maximum * 100;
            return <tr key={day.day}>
              <th scope="row">{day.day}</th><td>{number.format(day.questions)}</td><td>{number.format(day.calls)}</td>
              <td>{number.format(day.prompt_tokens + day.completion_tokens)}</td>
              <td>{average === null ? (day.questions ? '待估' : '—') : <div className="usage-average">
                <span>{cost(average)}</span>
                {width > 0 && <span className="usage-bar" aria-hidden="true"><i style={{ width: `${width}%` }} /></span>}
              </div>}</td>
            </tr>;
          })}</tbody>
        </table></div>
      </section>
      <section className="answer-panel" aria-labelledby="step-usage">
        <h2 id="step-usage">按执行步骤</h2>
        {report.steps.length ? <div className="usage-table"><table>
          <thead><tr><th scope="col">步骤</th><th scope="col">调用</th><th scope="col">输入 token</th><th scope="col">输出 token</th><th scope="col">缺用量</th><th scope="col">待估调用</th><th scope="col">已估费用</th></tr></thead>
          <tbody>{report.steps.map(step => <tr key={step.step_type}>
            <th scope="row">{stages[step.step_type] ?? step.step_type}</th>
            <td>{number.format(step.calls)}</td><td>{number.format(step.prompt_tokens)}</td><td>{number.format(step.completion_tokens)}</td>
            <td>{number.format(step.missing_usage)}</td><td>{number.format(step.unpriced_calls)}</td>
            <td>{step.unpriced_calls === step.calls ? '—' : cost(step.known_cost_usd)}</td>
          </tr>)}</tbody>
        </table></div> : <p className="evidence-path">所选范围内暂无模型调用。</p>}
      </section>
    </>}
  </main>;
}

import { useState } from 'react';
import type { FormEvent } from 'react';
import type { User } from './session';

export default function SignIn({ onLogin, initialError }: { onLogin: (user: User) => void; initialError: string }) {
  const [error, setError] = useState(initialError);
  const [pending, setPending] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setError('');
    setPending(true);
    try {
      const response = await fetch('/api/v1/auth/login', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(Object.fromEntries(form)),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(typeof error.detail === 'string' ? error.detail : '暂时无法登录。');
      }
      onLogin(await response.json());
    } catch (failure) {
      setError(failure instanceof Error && !(failure instanceof TypeError) ? failure.message : '无法连接 KnowForge 服务。');
    } finally {
      setPending(false);
    }
  }

  return <main className="login-layout">
    <section className="login-card" aria-labelledby="login-title">
      <div className="login-brand"><span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>KnowForge</div>
      <h1 id="login-title">登录工作台</h1>
      <p>登录你的本地知识库。</p>
      <form onSubmit={event => void submit(event)}>
        <label>账号<input name="username" defaultValue="admin" autoComplete="username" maxLength={100} required /></label>
        <label>密码<input name="password" type="password" autoComplete="current-password" maxLength={256} required /></label>
        {error && <p className="login-error" role="alert">{error}</p>}
        <button className="submit" type="submit" disabled={pending}>{pending ? '正在登录…' : '登录'}</button>
      </form>
    </section>
  </main>;
}

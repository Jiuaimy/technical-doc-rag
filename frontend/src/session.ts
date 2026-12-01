export type User = {
  id: number;
  username: string;
  role: 'staff' | 'hr' | 'dept_admin' | 'platform_admin' | 'auditor';
  tenant_code: string;
  dept_code: string | null;
};

export const roleLabels: Record<User['role'], string> = {
  staff: '售后员工', hr: '人事专员', dept_admin: '部门管理员', platform_admin: '平台管理员', auditor: '审计员',
};

let refreshing: Promise<boolean> | null = null;

export async function sessionFetch(url: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(url, options);
  if (response.status !== 401) return response;
  if (!refreshing) {
    refreshing = fetch('/api/v1/auth/refresh', { method: 'POST' })
      .then(result => result.ok)
      .finally(() => { refreshing = null; });
  }
  if (await refreshing) return fetch(url, options);
  window.dispatchEvent(new Event('knowforge-login-required'));
  return response;
}

export async function endSession(): Promise<void> {
  await refreshing?.catch(() => false);
  const response = await fetch('/api/v1/auth/logout', { method: 'POST' });
  if (!response.ok) throw new Error('退出登录暂不可用，请重试。');
}

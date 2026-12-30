import { render } from '@testing-library/react';
import type { ReactElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { vi } from 'vitest';
import { ToastProvider } from '../components/ui/feedback';
import { ThemeProvider } from '../lib/theme';

export type Handler = unknown | ((init: RequestInit | undefined, url: URL) => unknown);
export interface MockResponse { status: number; body: unknown }

/** Wrap a body in an explicit status (default responses are 200). */
export const respond = (status: number, body: unknown): MockResponse => ({ status, body });

/**
 * Install a fetch mock routed by "METHOD /path" (query string ignored). Unrouted requests fail the
 * test loudly with a 599, so a page calling an unexpected endpoint is noticed.
 */
export function mockApi(routes: Record<string, Handler>) {
  const calls: { method: string; path: string; body: unknown }[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), 'http://localhost');
    const method = (init?.method ?? 'GET').toUpperCase();
    const key = `${method} ${url.pathname}`;
    calls.push({ method, path: url.pathname + url.search, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (!(key in routes)) {
      return new Response(JSON.stringify({ error: { code: 'unrouted', message: `No mock for ${key}`, details: {} } }), { status: 599 });
    }
    const handler = routes[key];
    const result = typeof handler === 'function' ? await (handler as (i: RequestInit | undefined, u: URL) => unknown)(init, url) : handler;
    const { status, body } = result && typeof result === 'object' && 'status' in result && 'body' in result
      ? (result as MockResponse) : { status: 200, body: result };
    return new Response(body === undefined ? null : JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  });
  vi.stubGlobal('fetch', fetchMock);
  return { fetchMock, calls };
}

export function renderPage(ui: ReactElement, route = '/') {
  return render(
    <ThemeProvider>
      <ToastProvider>
        <MemoryRouter initialEntries={[route]}>{ui}</MemoryRouter>
      </ToastProvider>
    </ThemeProvider>,
  );
}

export const health = { status: 'ok', version: '1.0.0', database: 'sqlite', sdv_available: true, gemini_configured: false };

export const settings = {
  version: '1.0.0',
  llm: { provider: 'gemini', configured: false, model: 'gemini-2.5-flash', timeout_seconds: 30, data_sent: 'Aggregate metrics only.' },
  limits: { max_upload_mb: 50, max_rows: 1000000 },
  generation: { sdv_available: true, sdv_version: '2.2.1' },
  storage: { database: 'sqlite' },
};

export function dataset(overrides: Record<string, unknown> = {}) {
  return {
    id: 'real1', name: 'customers', original_filename: 'customers.csv', role: 'real', source: 'upload', n_rows: 4000,
    n_columns: 10, size_bytes: 250000, description: '', parent_dataset_id: null, created_at: '2026-12-01T10:00:00Z', ...overrides,
  };
}

import { describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../api/client';
import { mockApi, respond } from './utils';

describe('API client', () => {
  it('returns parsed JSON for successful requests', async () => {
    mockApi({ 'GET /api/health': { status: 'ok', version: '1.0.0' } });
    await expect(api.health()).resolves.toMatchObject({ status: 'ok' });
  });

  it('returns a degraded health report (503) instead of treating it as unreachable', async () => {
    mockApi({ 'GET /api/health': respond(503, { status: 'degraded', version: '1.0.0', database: 'ok', storage: 'not writable' }) });
    await expect(api.health()).resolves.toMatchObject({ status: 'degraded', storage: 'not writable' });
    mockApi({ 'GET /api/datasets': respond(503, { status: 'degraded' }) });
    await expect(api.datasets()).rejects.toBeInstanceOf(ApiError);
  });

  it('sends JSON bodies with the right method and content type', async () => {
    const { fetchMock, calls } = mockApi({ 'POST /api/analyses/an1/insights': { source: 'deterministic' } });
    await api.generateInsights('an1', true);
    expect(calls[0]).toMatchObject({ method: 'POST', path: '/api/analyses/an1/insights', body: { use_llm: true } });
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect((init.headers as Record<string, string>)['Content-Type']).toBe('application/json');
  });

  it('turns structured API errors into ApiError with code and message', async () => {
    mockApi({ 'GET /api/datasets/x': respond(404, { error: { code: 'not_found', message: 'Dataset not found.', details: {} } }) });
    const error = await api.dataset('x').catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404, code: 'not_found', message: 'Dataset not found.' });
  });

  it('appends field-level validation issues to the message', async () => {
    mockApi({
      'POST /api/analyses': respond(422, {
        error: { code: 'validation_error', message: 'Invalid request.', details: { issues: [{ location: 'body.test_size', message: 'must be ≤ 0.5' }] } },
      }),
    });
    await expect(api.createAnalysis({ real_dataset_id: 'r', synthetic_dataset_id: 's' })).rejects.toThrow('Invalid request. test_size: must be ≤ 0.5');
  });

  it('reports network failures with a helpful message', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    await expect(api.health()).rejects.toMatchObject({ code: 'network_error' });
  });

  it('handles non-JSON error bodies (e.g. a proxy error page)', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html>Bad gateway</html>', { status: 502 })));
    await expect(api.health()).rejects.toMatchObject({ status: 502, code: 'http_502' });
  });
});

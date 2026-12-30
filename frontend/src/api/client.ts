import type {
  AnalysisConfig,
  AnalysisDetail,
  AnalysisSummary,
  ApiErrorBody,
  AppSettings,
  DashboardSummary,
  Dataset,
  DatasetPreview,
  DatasetProfile,
  DatasetRole,
  DeleteResponse,
  GenerationJob,
  GenerationRequest,
  GenerationSuggestion,
  GeneratorCatalogue,
  Health,
  Insights,
  Readiness,
  SchemaMatch,
  UploadResponse,
  VersionComparison,
} from './types';

export const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? '';

/** An error returned by the API (structured) or by the network layer. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;

  constructor(status: number, code: string, message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

function toApiError(status: number, body: unknown): ApiError {
  const error = (body as ApiErrorBody | null)?.error;
  if (error?.message) {
    let message = error.message;
    const issues = (error.details?.issues as { location: string; message: string }[] | undefined) ?? [];
    if (issues.length) message += ' ' + issues.map((i) => `${i.location.replace(/^body\.?/, '')}: ${i.message}`).join('; ');
    return new ApiError(status, error.code, message, error.details ?? {});
  }
  return new ApiError(status, `http_${status}`, `Request failed with status ${status}.`);
}

/** Parse a JSON body, tolerating empty or non-JSON responses (e.g. a proxy error page). */
function parseJson(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** `accept` lists error statuses whose JSON body is still a valid result (e.g. a degraded health report). */
async function request<T>(path: string, init: RequestInit = {}, accept: number[] = []): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: init.body && !(init.body instanceof FormData) ? { 'Content-Type': 'application/json', ...init.headers } : init.headers,
    });
  } catch {
    throw new ApiError(0, 'network_error', 'Cannot reach the Chasm API. Is the backend running on port 8000?');
  }
  if (response.status === 204) return undefined as T;
  const body = parseJson(await response.text());
  if (!response.ok && !(accept.includes(response.status) && body)) throw toApiError(response.status, body);
  return body as T;
}

const json = (data: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(data) });

/** Upload with progress reporting (fetch cannot report upload progress). */
export function uploadDataset(
  file: File,
  role: DatasetRole,
  name: string | undefined,
  onProgress?: (fraction: number) => void,
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    form.append('role', role);
    if (name) form.append('name', name);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/api/datasets/upload`);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
    };
    xhr.onerror = () => reject(new ApiError(0, 'network_error', 'Upload failed: cannot reach the Chasm API.'));
    xhr.onload = () => {
      const body = parseJson(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as UploadResponse);
      else reject(toApiError(xhr.status, body));
    };
    xhr.send(form);
  });
}

export const api = {
  // 503 carries a health report (database or storage unusable), not a transport failure.
  health: () => request<Health>('/api/health', {}, [503]),
  dashboard: () => request<DashboardSummary>('/api/dashboard'),
  settings: () => request<AppSettings>('/api/settings'),
  testLlm: () => request<{ ok: boolean; latency_ms?: number; kind?: string; message?: string; model?: string }>(
    '/api/settings/llm/test', { method: 'POST' }),

  datasets: (role?: DatasetRole) => request<Dataset[]>(`/api/datasets${role ? `?role=${role}` : ''}`),
  dataset: (id: string) => request<Dataset>(`/api/datasets/${id}`),
  profile: (id: string) => request<{ dataset: Dataset; profile: DatasetProfile }>(`/api/datasets/${id}/profile`),
  preview: (id: string, rows = 20) => request<DatasetPreview>(`/api/datasets/${id}/preview?rows=${rows}`),
  deletionImpact: (id: string) => request<{ derived_datasets: number; analyses: number }>(
    `/api/datasets/${id}/deletion-impact`),
  deleteDataset: (id: string) => request<DeleteResponse>(`/api/datasets/${id}`, { method: 'DELETE' }),
  loadSamples: () => request<Dataset[]>('/api/datasets/samples', { method: 'POST' }),
  schemaMatch: (realId: string, syntheticId: string) =>
    request<SchemaMatch>('/api/datasets/schema-match', json({ real_dataset_id: realId, synthetic_dataset_id: syntheticId })),

  analyses: (status?: string) => request<AnalysisSummary[]>(`/api/analyses${status ? `?status=${status}` : ''}`),
  analysis: (id: string) => request<AnalysisDetail>(`/api/analyses/${id}`),
  analysisStatus: (id: string) => request<AnalysisSummary>(`/api/analyses/${id}/status`),
  readiness: (id: string) => request<Readiness>(`/api/analyses/${id}/readiness`),
  createAnalysis: (config: AnalysisConfig) => request<AnalysisSummary>('/api/analyses', json(config)),
  deleteAnalysis: (id: string) => request<void>(`/api/analyses/${id}`, { method: 'DELETE' }),
  generateInsights: (id: string, useLlm: boolean) =>
    request<Insights>(`/api/analyses/${id}/insights`, json({ use_llm: useLlm })),

  generators: () => request<GeneratorCatalogue>('/api/generation/generators'),
  generationJobs: (realDatasetId?: string) =>
    request<GenerationJob[]>(`/api/generation/jobs${realDatasetId ? `?real_dataset_id=${realDatasetId}` : ''}`),
  generationJob: (id: string) => request<GenerationJob>(`/api/generation/jobs/${id}`),
  createGenerationJob: (body: GenerationRequest) => request<GenerationJob>('/api/generation/jobs', json(body)),
  suggestions: (id: string) =>
    request<{ job_id: string; suggestions: GenerationSuggestion[]; note: string }>(`/api/generation/jobs/${id}/suggestions`),
  compareJobs: (id: string, otherId?: string) =>
    request<VersionComparison>(`/api/generation/jobs/${id}/compare${otherId ? `?other_job_id=${otherId}` : ''}`),
};

export const urls = {
  report: (id: string) => `${API_BASE}/api/analyses/${id}/report?format=pdf`,
  csv: (id: string, kind: string) => `${API_BASE}/api/analyses/${id}/report?format=csv&kind=${kind}`,
  profileCsv: (id: string) => `${API_BASE}/api/datasets/${id}/profile?format=csv`,
  datasetDownload: (id: string) => `${API_BASE}/api/datasets/${id}/download`,
  docs: `${API_BASE}/docs`,
};

/**
 * Download a file from the API, surfacing structured errors instead of navigating to a JSON error page.
 */
export async function downloadFile(url: string, fallbackName: string): Promise<void> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch {
    throw new ApiError(0, 'network_error', 'Cannot reach the Chasm API.');
  }
  if (!response.ok) {
    throw toApiError(response.status, parseJson(await response.text()));
  }
  const blob = await response.blob();
  const disposition = response.headers.get('content-disposition') ?? '';
  const match = /filename="?([^";]+)"?/i.exec(disposition);
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = match?.[1] ?? fallbackName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

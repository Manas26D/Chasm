import clsx from 'clsx';
import { AlertOctagon, CircleDashed, ListChecks, Plus } from 'lucide-react';
import { useEffect, type ReactNode } from 'react';
import { Link, NavLink, useSearchParams } from 'react-router-dom';
import { api } from '../api/client';
import type { AnalysisDetail, AnalysisResults as Results, ModuleKey } from '../api/types';
import { dateTime } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { usePolling } from '../lib/usePolling';
import { Callout, EmptyState, ErrorState, LinkButton, PageHeader, ProgressBar, Select, Spinner } from './ui/primitives';

const LAST_KEY = 'chasm.lastAnalysis';

/** Selected analysis: ?analysis= → last used → most recent completed. */
export function useSelectedAnalysisId(): [string | undefined, (id: string) => void, ReturnType<typeof useAsync<Awaited<ReturnType<typeof api.analyses>>>>] {
  const [params, setParams] = useSearchParams();
  const list = useAsync(() => api.analyses(), []);
  const fromUrl = params.get('analysis') ?? undefined;
  let stored: string | undefined;
  try {
    stored = localStorage.getItem(LAST_KEY) ?? undefined;
  } catch {
    stored = undefined;
  }
  const analyses = list.data ?? [];
  const candidate = fromUrl ?? (stored && analyses.some((a) => a.id === stored) ? stored : undefined)
    ?? analyses.find((a) => a.status === 'completed')?.id ?? analyses[0]?.id;
  const select = (id: string) => {
    const next = new URLSearchParams(params);
    next.set('analysis', id);
    setParams(next, { replace: true });
  };
  useEffect(() => {
    if (candidate) {
      try {
        localStorage.setItem(LAST_KEY, candidate);
      } catch {
        /* storage unavailable */
      }
    }
  }, [candidate]);
  return [candidate, select, list];
}

export function AnalysisPicker({ value, onChange, analyses }: {
  value?: string; onChange: (id: string) => void; analyses: { id: string; name: string; status: string; created_at: string }[];
}) {
  return (
    <div className="flex items-center gap-2">
      <label htmlFor="analysis-picker" className="text-xs font-medium whitespace-nowrap text-[var(--text-secondary)]">Analysis</label>
      <Select id="analysis-picker" value={value ?? ''} onChange={(e) => onChange(e.target.value)} className="w-72 max-w-[60vw]">
        {analyses.map((a) => (
          <option key={a.id} value={a.id}>{a.name} · {a.status === 'completed' ? dateTime(a.created_at) : a.status}</option>
        ))}
      </Select>
    </div>
  );
}

const RESULT_TABS: { to: string; label: string; module?: ModuleKey }[] = [
  { to: '/readiness', label: 'Readiness' },
  { to: '/statistics', label: 'Statistics', module: 'statistics' },
  { to: '/coverage', label: 'Coverage', module: 'coverage' },
  { to: '/ml-utility', label: 'ML utility', module: 'ml_utility' },
  { to: '/privacy', label: 'Privacy', module: 'privacy' },
  { to: '/fairness', label: 'Fairness', module: 'fairness' },
  { to: '/insights', label: 'Insights' },
  { to: '/reports', label: 'Reports' },
];

/** One-click switching between the result views of the selected analysis; skipped or failed modules are marked. */
export function ResultsNav({ analysisId, results }: { analysisId: string; results: Results }) {
  return (
    <nav aria-label="Result views" className="-mt-2 mb-6 overflow-x-auto">
      <ul className="flex w-max gap-1 rounded-xl border border-[var(--border)] bg-[var(--surface-1)] p-1 shadow-[var(--shadow-card)]">
        {RESULT_TABS.map((tab) => {
          const state = tab.module ? results.module_status[tab.module]?.status : 'completed';
          const off = state !== 'completed';
          return (
            <li key={tab.to}>
              <NavLink to={{ pathname: tab.to, search: `?analysis=${analysisId}` }}
                className={({ isActive }) => clsx('focus-ring flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm whitespace-nowrap transition-colors',
                  isActive ? 'bg-[var(--accent)] font-medium text-white'
                    : off ? 'text-[var(--text-muted)] hover:bg-[var(--surface-2)]' : 'text-[var(--text-secondary)] hover:bg-[var(--surface-2)] hover:text-[var(--text-primary)]')}>
                {tab.label}
                {state === 'failed' && <AlertOctagon className="size-3.5" style={{ color: 'var(--status-critical)' }} aria-label="module failed" role="img" />}
                {state === 'skipped' && <CircleDashed className="size-3.5" aria-label="not evaluated" role="img" />}
              </NavLink>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

/**
 * Shared frame for every results page: picks an analysis, polls while it runs, and only renders
 * `children` with completed results. Module failures and skips are shown explicitly.
 */
export function AnalysisResultsPage({ title, description, module, children }: {
  title: string; description: string; module?: ModuleKey;
  children: (results: Results, analysis: AnalysisDetail, reload: () => Promise<void>) => ReactNode;
}) {
  const [selectedId, select, list] = useSelectedAnalysisId();
  const detail = useAsync(() => api.analysis(selectedId!), [selectedId], Boolean(selectedId));
  const running = detail.data?.status === 'pending' || detail.data?.status === 'running';
  usePolling(async () => {
    if (!selectedId) return;
    const status = await api.analysisStatus(selectedId);
    if (status.status === 'completed' || status.status === 'failed') await detail.reload();
    else if (detail.data) detail.setData({ ...detail.data, ...status });
  }, running);

  const header = (
    <PageHeader title={title} description={description}
      actions={list.data?.length ? <AnalysisPicker value={selectedId} onChange={select} analyses={list.data} /> : undefined} />
  );

  if (list.loading) return <>{header}<Spinner /></>;
  if (list.error) return <>{header}<ErrorState message={list.error.message} onRetry={list.reload} /></>;
  if (!list.data?.length) {
    return (
      <>
        {header}
        <EmptyState icon={ListChecks} title="No analyses yet"
          description="Upload a real and a synthetic dataset (or load the sample data), then run an analysis to see results here."
          action={<LinkButton to="/analyses/new" variant="primary" icon={Plus}>New analysis</LinkButton>} />
      </>
    );
  }
  if (detail.loading && !detail.data) return <>{header}<Spinner /></>;
  if (detail.error) return <>{header}<ErrorState message={detail.error.message} onRetry={detail.reload} /></>;
  const analysis = detail.data;
  if (!analysis) return header;
  if (analysis.status === 'failed') {
    return <>{header}<ErrorState title="This analysis failed" message={analysis.error ?? 'Unknown error.'} /></>;
  }
  if (running || !analysis.results) {
    return (
      <>
        {header}
        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-1)] p-6 shadow-[var(--shadow-card)]">
          <p className="mb-3 text-sm font-medium">Analysis in progress</p>
          <ProgressBar value={analysis.progress} label={`${analysis.stage} · ${Math.round(analysis.progress)}%`} />
        </div>
      </>
    );
  }
  const status = module ? analysis.results.module_status[module] : undefined;
  return (
    <>
      {header}
      <ResultsNav analysisId={analysis.id} results={analysis.results} />
      {status && status.status !== 'completed' ? (
        status.status === 'failed'
          ? <ErrorState title="This module failed" message={status.error ?? 'Unknown error.'} />
          : <Callout title="Not evaluated in this analysis">{status.reason} <Link className="underline" to="/analyses/new">Configure a new analysis</Link> to include it.</Callout>
      ) : (
        children(analysis.results, analysis, detail.reload)
      )}
    </>
  );
}

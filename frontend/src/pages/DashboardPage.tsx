import clsx from 'clsx';
import { BadgeCheck, BarChart3, BrainCircuit, CheckCircle2, Database, Layers, ListChecks, Plus, ShieldCheck, Sparkles, Upload } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import type { DashboardSummary } from '../api/types';
import { HorizontalBars, Meter } from '../components/charts/charts';
import { ScoreSummary } from '../components/ScoreSummary';
import { useToast } from '../components/ui/feedback';
import {
  Button, Callout, Card, ErrorState, LinkButton, PageHeader, ProgressBar, RiskBadge, SeverityBadge, Spinner, StatTile, StatusPill, Table, VerdictBadge,
} from '../components/ui/primitives';
import { int, relativeTime, score } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { usePolling } from '../lib/usePolling';

const STEPS = [
  { key: 'data', title: 'Add data', text: 'Upload a real table and its synthetic version, or load the samples.', to: '/datasets' },
  { key: 'analyse', title: 'Run an analysis', text: 'Statistics, coverage, ML utility, privacy and fairness in one run.', to: '/analyses/new' },
  { key: 'readiness', title: 'Review readiness', text: 'See which uses the data is fit for, and why.', to: '/readiness' },
  { key: 'improve', title: 'Fix and regenerate', text: 'Act on the fixes, regenerate, and compare versions.', to: '/generator' },
] as const;

/** Four-step guide; completion is derived from what exists, never assumed. */
function GettingStarted({ data }: { data: DashboardSummary }) {
  const done: Record<(typeof STEPS)[number]['key'], boolean> = {
    data: data.totals.real_datasets > 0 && data.totals.synthetic_datasets > 0,
    analyse: data.totals.completed_analyses > 0,
    readiness: data.totals.completed_analyses > 0,
    improve: data.totals.generation_jobs > 0,
  };
  const next = STEPS.find((step) => !done[step.key]);
  if (!next) return null;
  return (
    <Card title="Getting started" description={`Step ${STEPS.indexOf(next) + 1} of ${STEPS.length}: ${next.title.toLowerCase()}.`}>
      <ol className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {STEPS.map((step, i) => {
          const isNext = step.key === next.key;
          return (
            <li key={step.key}>
              <Link to={step.to}
                className={clsx('focus-ring flex h-full gap-3 rounded-xl border p-3 transition-colors hover:bg-[var(--surface-2)]',
                  isNext ? 'border-[var(--accent)] bg-[var(--accent-soft)]' : 'border-[var(--border)]')}>
                <span className={clsx('grid size-7 shrink-0 place-items-center rounded-full text-xs font-semibold',
                  done[step.key] ? 'bg-[var(--surface-2)]' : isNext ? 'bg-[var(--accent)] text-white' : 'bg-[var(--surface-2)] text-[var(--text-muted)]')}>
                  {done[step.key] ? <CheckCircle2 className="size-4" style={{ color: 'var(--status-good)' }} aria-label="Done" role="img" /> : i + 1}
                </span>
                <span className="min-w-0">
                  <span className="block text-sm font-medium">{step.title}</span>
                  <span className="mt-0.5 block text-xs text-[var(--text-secondary)]">{step.text}</span>
                </span>
              </Link>
            </li>
          );
        })}
      </ol>
    </Card>
  );
}

function LatestHero({ data }: { data: DashboardSummary }) {
  const latest = data.latest_analysis;
  if (!latest) return null;
  const readiness = data.latest_readiness;
  return (
    <section className="hero-surface animate-rise overflow-hidden rounded-2xl border border-[var(--border)] p-5 shadow-[var(--shadow-card)] sm:p-6">
      <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0 flex-1">
          <p className="text-xs font-semibold tracking-wide text-[var(--accent-text)] uppercase">Latest analysis</p>
          <h2 className="mt-1 truncate text-lg font-semibold" title={latest.name}>{latest.name}</h2>
          <p className="truncate text-xs text-[var(--text-muted)]">{latest.synthetic_dataset ?? '—'} vs {latest.real_dataset ?? '—'} · {relativeTime(latest.created_at)}</p>
          {readiness && (
            <>
              <p className="mt-3 text-sm text-[var(--text-primary)]">{readiness.headline}</p>
              <ul className="mt-3 flex flex-wrap gap-2" aria-label="Readiness per use">
                {readiness.use_cases.map((u) => (
                  <li key={u.id} className="flex items-center gap-2 rounded-full border border-[var(--border)] bg-[var(--surface-1)] py-1 pr-1 pl-3 text-xs">
                    <span className="text-[var(--text-secondary)]">{u.title}</span>
                    <VerdictBadge verdict={u.verdict} />
                  </li>
                ))}
              </ul>
            </>
          )}
          <div className="mt-4 flex flex-wrap gap-2">
            <LinkButton to={`/readiness?analysis=${latest.id}`} variant="primary" icon={BadgeCheck}>Open readiness report</LinkButton>
            <LinkButton to={`/statistics?analysis=${latest.id}`} icon={BarChart3}>Explore results</LinkButton>
          </div>
        </div>
        <ScoreSummary fidelity={latest.fidelity_score} coverage={latest.coverage_score} utility={latest.utility_score} privacy={latest.privacy_risk}
          captions={{ fidelity: `avg ${score(data.averages.fidelity)}`, coverage: `avg ${score(data.averages.coverage)}`, utility: `avg ${score(data.averages.utility)}` }} />
      </div>
    </section>
  );
}

function Overview({ data }: { data: DashboardSummary }) {
  return (
    <div className="space-y-5">
      {data.uses_sample_data && (
        <Callout title="Sample data mode">
          Some results on this dashboard come from the bundled sample datasets (a simulated customer table with good and deliberately flawed synthetic versions).
          They demonstrate the workflow and are not measurements of your data.
        </Callout>
      )}
      <LatestHero data={data} />
      <GettingStarted data={data} />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile icon={Database} label="Datasets" value={data.totals.datasets} hint={`${data.totals.real_datasets} real · ${data.totals.synthetic_datasets} synthetic`} />
        <StatTile icon={ListChecks} label="Analyses" value={data.totals.analyses} hint={`${data.totals.completed_analyses} completed · ${data.totals.running_analyses} running · ${data.totals.failed_analyses} failed`} />
        <StatTile icon={Layers} label="Coverage gaps · latest" value={int(data.coverage_gaps.latest)} hint={`${int(data.coverage_gaps.total)} across all completed analyses`} />
        <StatTile icon={ShieldCheck} label="Privacy across analyses" value={data.privacy.counts.high + data.privacy.counts.medium + data.privacy.counts.low}
          unit="rated" hint={`${data.privacy.counts.high} high · ${data.privacy.counts.medium} medium · ${data.privacy.counts.low} low risk`} />
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.4fr_1fr]">
        <Card title="Compare recent analyses" bodyClassName="p-0"
          description="Completed analyses side by side; open one for its readiness report.">
          {data.comparison.length ? (
            <Table>
              <thead><tr><th>Analysis</th><th>Fidelity</th><th>Coverage</th><th>ML utility</th><th>Privacy</th></tr></thead>
              <tbody>{data.comparison.map((a) => (
                <tr key={a.id}>
                  <td className="max-w-[14rem]"><Link className="focus-ring block truncate rounded font-medium hover:underline" to={`/readiness?analysis=${a.id}`} title={a.name}>{a.name}</Link>
                    <p className="truncate text-xs text-[var(--text-muted)]">{a.synthetic_dataset ?? '—'} vs {a.real_dataset ?? '—'}</p></td>
                  <td><Meter value={a.fidelity_score} label="Fidelity" /></td>
                  <td><Meter value={a.coverage_score} label="Coverage" /></td>
                  <td><Meter value={a.utility_score} label="ML utility" /></td>
                  <td><RiskBadge level={a.privacy_risk} /></td>
                </tr>
              ))}</tbody>
            </Table>
          ) : <p className="p-4 text-sm text-[var(--text-secondary)]">No completed analyses yet.</p>}
        </Card>
        <Card title="Feature similarity · latest analysis" description="1 − KS or 1 − TVD; lowest first.">
          {data.feature_quality.length ? (
            <HorizontalBars data={[...data.feature_quality].sort((a, b) => (a.similarity ?? 0) - (b.similarity ?? 0)).slice(0, 12)
              .map((f) => ({ label: f.column, value: f.similarity ?? 0 }))} />
          ) : <p className="text-sm text-[var(--text-secondary)]">Run an analysis with the statistics module to see feature quality.</p>}
        </Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Recent recommendations">
          {data.recent_recommendations.length ? (
            <ul className="divide-y divide-[var(--border)]">
              {data.recent_recommendations.slice(0, 6).map((r) => (
                <li key={`${r.analysis_id}-${r.id}`} className="py-2.5 first:pt-0 last:pb-0">
                  <div className="flex items-center gap-2"><SeverityBadge severity={r.severity} /><p className="truncate text-sm font-medium">{r.title}</p></div>
                  <p className="mt-0.5 line-clamp-2 text-xs text-[var(--text-secondary)]">{r.action}</p>
                  <Link to={`/insights?analysis=${r.analysis_id}`} className="text-xs text-[var(--text-muted)] hover:underline">{r.analysis_name}</Link>
                </li>
              ))}
            </ul>
          ) : <p className="text-sm text-[var(--text-secondary)]">No recommendations yet.</p>}
        </Card>
        <Card title="Recent analyses" actions={<LinkButton size="sm" variant="ghost" to="/analyses">View all</LinkButton>}>
          {data.recent_analyses.length ? (
            <ul className="divide-y divide-[var(--border)]">
              {data.recent_analyses.map((a) => (
                <li key={a.id} className="flex items-center justify-between gap-4 py-2.5 first:pt-0 last:pb-0">
                  <div className="min-w-0">
                    <Link to={a.status === 'completed' ? `/readiness?analysis=${a.id}` : '/analyses'} className="block truncate text-sm font-medium hover:underline">{a.name}</Link>
                    <p className="text-xs text-[var(--text-muted)]">{relativeTime(a.created_at)}</p>
                  </div>
                  <div className="w-36 shrink-0">{a.status === 'running' || a.status === 'pending' ? <ProgressBar value={a.progress} /> : <StatusPill status={a.status} />}</div>
                </li>
              ))}
            </ul>
          ) : <p className="text-sm text-[var(--text-secondary)]">No analyses yet.</p>}
        </Card>
      </div>
    </div>
  );
}

const VALUE_POINTS = [
  { icon: BadgeCheck, title: 'Readiness verdicts', text: 'Ready, caution or not ready for ML, analytics, testing and sharing.' },
  { icon: Layers, title: 'Coverage gaps', text: 'Missing categories, ranges and rare combinations, ranked.' },
  { icon: BrainCircuit, title: 'ML utility', text: 'Train on synthetic, test on real, with no leakage.' },
  { icon: ShieldCheck, title: 'Privacy indicators', text: 'Exact copies, distance to closest record and membership inference.' },
];

function Welcome({ data, loadingSamples, onLoadSamples }: { data: DashboardSummary; loadingSamples: boolean; onLoadSamples: () => void }) {
  const noData = data.totals.datasets === 0;
  return (
    <div className="space-y-5">
      <section className="hero-surface animate-rise overflow-hidden rounded-2xl border border-[var(--border)] p-6 shadow-[var(--shadow-card)] sm:p-8">
        <p className="text-xs font-semibold tracking-wide text-[var(--accent-text)] uppercase">{noData ? 'Get started' : 'Next step'}</p>
        <h2 className="mt-1.5 text-2xl font-semibold tracking-tight">{noData ? 'Welcome to Chasm' : 'Ready for your first analysis'}</h2>
        <p className="mt-2 max-w-2xl text-sm text-[var(--text-secondary)]">
          {noData
            ? 'Find out whether your synthetic data is fit for purpose: where it matches the real data, where it falls short, and what to fix. Upload a real dataset and a synthetic version of it, or load the bundled sample data to explore every feature.'
            : `${data.totals.real_datasets} real and ${data.totals.synthetic_datasets} synthetic dataset(s) available. Run an analysis to get readiness verdicts.`}
        </p>
        <div className="mt-5 flex flex-wrap gap-2">
          {noData ? (
            <>
              <Button variant="primary" icon={Sparkles} loading={loadingSamples} onClick={onLoadSamples}>Load sample data</Button>
              <LinkButton to="/datasets" icon={Upload}>Upload datasets</LinkButton>
            </>
          ) : <LinkButton to="/analyses/new" variant="primary" icon={Plus}>New analysis</LinkButton>}
        </div>
        <ul className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {VALUE_POINTS.map(({ icon: Icon, title, text }) => (
            <li key={title} className="flex gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface-1)] p-3">
              <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-[var(--accent-soft)]"><Icon className="size-4 text-[var(--accent-text)]" aria-hidden /></span>
              <span className="min-w-0"><span className="block text-sm font-medium">{title}</span><span className="block text-xs text-[var(--text-secondary)]">{text}</span></span>
            </li>
          ))}
        </ul>
      </section>
      <GettingStarted data={data} />
    </div>
  );
}

export function DashboardPage() {
  const toast = useToast();
  const summary = useAsync(() => api.dashboard(), []);
  const [loadingSamples, setLoadingSamples] = useState(false);
  usePolling(() => summary.reload(), (summary.data?.totals.running_analyses ?? 0) > 0, 3000);

  const loadSamples = async () => {
    setLoadingSamples(true);
    try {
      await api.loadSamples();
      toast.push('success', 'Sample datasets loaded', 'One real and two synthetic customer tables are ready to analyse.');
      await summary.reload();
    } catch (err) {
      toast.push('error', 'Could not load the samples', (err as Error).message);
    } finally {
      setLoadingSamples(false);
    }
  };

  const actions = (
    <>
      <LinkButton to="/datasets" icon={Upload}>Upload data</LinkButton>
      <LinkButton to="/analyses/new" variant="primary" icon={Plus}>New analysis</LinkButton>
    </>
  );
  return (
    <>
      <PageHeader title="Dashboard" description="Is your synthetic data fit for purpose? How closely it matches the real data, where it falls short, and what to do next." actions={actions} />
      {summary.loading && !summary.data ? <Spinner /> : summary.error && !summary.data ? <ErrorState message={summary.error.message} onRetry={summary.reload} />
        : summary.data && summary.data.totals.analyses === 0 ? (
          <Welcome data={summary.data} loadingSamples={loadingSamples} onLoadSamples={loadSamples} />
        ) : summary.data && <Overview data={summary.data} />}
    </>
  );
}

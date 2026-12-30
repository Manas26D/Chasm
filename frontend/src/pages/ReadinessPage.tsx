import { BarChart3, BrainCircuit, FlaskConical, Share2, TestTube2, Wrench, type LucideIcon } from 'lucide-react';
import { api } from '../api/client';
import type { AnalysisDetail, AnalysisResults, Readiness, ReadinessUseCase, UseCaseId } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { ScoreSummary } from '../components/ScoreSummary';
import {
  Callout, Card, CheckIcon, ErrorState, LinkButton, Spinner, Tag, VerdictBadge, checkStyle, verdictStyle,
} from '../components/ui/primitives';
import { useAsync } from '../lib/useAsync';

const USE_CASE_ICONS: Record<UseCaseId, LucideIcon> = {
  ml_training: BrainCircuit,
  analytics: BarChart3,
  testing: TestTube2,
  sharing: Share2,
};

function ReadinessHero({ readiness, results }: { readiness: Readiness; results: AnalysisResults }) {
  const scores = results.scores;
  return (
    <section className="hero-surface animate-rise mb-6 overflow-hidden rounded-2xl border border-[var(--border)] p-5 shadow-[var(--shadow-card)] sm:p-6">
      <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0 flex-1">
          <p className="text-xs font-semibold tracking-wide text-[var(--accent-text)] uppercase">Fitness for purpose</p>
          <h2 className="mt-1.5 text-lg leading-snug font-semibold text-[var(--text-primary)] sm:text-xl">{readiness.headline}</h2>
          <ul className="mt-4 flex flex-wrap gap-2" aria-label="Verdict per use">
            {readiness.use_cases.map((u) => (
              <li key={u.id} className="flex items-center gap-2 rounded-full border border-[var(--border)] bg-[var(--surface-1)] py-1 pr-1 pl-3 text-sm">
                <span className="text-[var(--text-secondary)]">{u.title}</span>
                <VerdictBadge verdict={u.verdict} />
              </li>
            ))}
          </ul>
        </div>
        <ScoreSummary fidelity={scores.fidelity} coverage={scores.coverage} utility={scores.utility} privacy={scores.privacy_risk} />
      </div>
    </section>
  );
}

function UseCaseCard({ useCase }: { useCase: ReadinessUseCase }) {
  const Icon = USE_CASE_ICONS[useCase.id] ?? BarChart3;
  const style = verdictStyle[useCase.verdict];
  return (
    <section className="animate-rise flex flex-col overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface-1)] shadow-[var(--shadow-card)]"
      aria-labelledby={`uc-${useCase.id}`}>
      <div className="h-1" style={{ background: style.color }} aria-hidden />
      <header className="flex items-start gap-3 border-b border-[var(--border)] px-4 py-3.5">
        <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-[var(--accent-soft)]">
          <Icon className="size-5 text-[var(--accent-text)]" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 id={`uc-${useCase.id}`} className="text-sm font-semibold">{useCase.title}</h3>
            <VerdictBadge verdict={useCase.verdict} size="md" />
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">{useCase.question}</p>
          <p className="mt-2 text-sm text-[var(--text-secondary)]">{useCase.summary}</p>
        </div>
      </header>
      {useCase.criteria.length > 0 && (
        <ul className="divide-y divide-[var(--border)]">
          {useCase.criteria.map((c) => (
            <li key={c.id} className="px-4 py-2.5">
              <div className="flex items-start gap-2.5">
                <CheckIcon status={c.status} className="mt-0.5" />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                    <p className="text-sm font-medium">
                      {c.label}
                      <span className="sr-only"> — {checkStyle[c.status].text}</span>
                    </p>
                    <p className="text-sm font-semibold tabular">{c.display}</p>
                  </div>
                  <p className="text-xs text-[var(--text-muted)]">{c.evidence} <span className="whitespace-nowrap">({c.threshold})</span></p>
                  {c.action && (
                    <p className="mt-1.5 rounded-md bg-[var(--surface-2)] px-2 py-1.5 text-xs text-[var(--text-secondary)]">
                      <Wrench className="mr-1 inline size-3 align-[-1px]" aria-hidden />{c.action}
                    </p>
                  )}
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function FixFirst({ readiness }: { readiness: Readiness }) {
  if (!readiness.fix_first.length) {
    return (
      <Card title="Fix first">
        <p className="text-sm text-[var(--text-secondary)]">Nothing to fix: every assessed check passed.</p>
      </Card>
    );
  }
  return (
    <Card title="Fix first" description="The changes that unblock the most uses, most severe first."
      actions={<LinkButton to="/generator" size="sm" icon={FlaskConical}>Regenerate data</LinkButton>}>
      <ol className="space-y-3">
        {readiness.fix_first.map((f, i) => (
          <li key={f.label} className="flex gap-3">
            <span className="grid size-6 shrink-0 place-items-center rounded-full bg-[var(--accent-soft)] text-xs font-semibold text-[var(--accent-text)]">{i + 1}</span>
            <div className="min-w-0">
              <p className="flex items-center gap-1.5 text-sm font-medium">
                <CheckIcon status={f.status} />
                {f.label}
              </p>
              <p className="mt-0.5 text-sm text-[var(--text-secondary)]">{f.action}</p>
              <p className="mt-1 flex flex-wrap gap-1">{f.use_cases.map((u) => <Tag key={u}>{u}</Tag>)}</p>
            </div>
          </li>
        ))}
      </ol>
    </Card>
  );
}

function ReadinessView({ analysis, results }: { analysis: AnalysisDetail; results: AnalysisResults }) {
  const readiness = useAsync(() => api.readiness(analysis.id), [analysis.id]);
  if (readiness.loading && !readiness.data) return <Spinner label="Assessing readiness…" />;
  if (readiness.error) return <ErrorState message={readiness.error.message} onRetry={readiness.reload} />;
  const data = readiness.data;
  if (!data) return null;
  return (
    <>
      <ReadinessHero readiness={data} results={results} />
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="grid content-start gap-5 md:grid-cols-2">
          {data.use_cases.map((u) => <UseCaseCard key={u.id} useCase={u} />)}
        </div>
        <div className="space-y-5">
          <FixFirst readiness={data} />
          <Callout title="How verdicts are made">{data.method}</Callout>
        </div>
      </div>
    </>
  );
}

export function ReadinessPage() {
  return (
    <AnalysisResultsPage title="Readiness"
      description="Can this synthetic data be used for what you need? Each verdict is backed by measured checks with published thresholds.">
      {(results, analysis) => <ReadinessView analysis={analysis} results={results} />}
    </AnalysisResultsPage>
  );
}

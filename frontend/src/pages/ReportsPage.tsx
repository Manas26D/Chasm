import { FileDown, FileSpreadsheet, FileText } from 'lucide-react';
import { useState } from 'react';
import { downloadFile, urls } from '../api/client';
import type { AnalysisDetail, AnalysisResults, ModuleKey } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { useToast } from '../components/ui/feedback';
import { Button, Card, KeyValue, RiskBadge, StatusPill } from '../components/ui/primitives';
import { dateTime, int, score } from '../lib/format';

const CSV_KINDS: { kind: string; label: string; description: string; module?: ModuleKey }[] = [
  { kind: 'summary', label: 'Summary', description: 'Headline scores, datasets and configuration.' },
  { kind: 'readiness', label: 'Readiness verdicts', description: 'Verdict per use with every check, value and threshold.' },
  { kind: 'features', label: 'Feature comparison', description: 'Every statistical metric per feature.', module: 'statistics' },
  { kind: 'coverage', label: 'Coverage gaps', description: 'Every flagged segment with real and synthetic shares.', module: 'coverage' },
  { kind: 'ml', label: 'ML utility', description: 'Metrics per model and experiment.', module: 'ml_utility' },
  { kind: 'privacy', label: 'Privacy', description: 'Exact matches, DCR quantiles and risk indicators.', module: 'privacy' },
  { kind: 'fairness', label: 'Fairness', description: 'Representation and performance by subgroup.', module: 'fairness' },
];

function ReportsView({ results, analysis }: { results: AnalysisResults; analysis: AnalysisDetail }) {
  const toast = useToast();
  const [busy, setBusy] = useState<string | null>(null);
  const download = async (key: string, url: string, fallback: string) => {
    setBusy(key);
    try {
      await downloadFile(url, fallback);
      toast.push('success', 'Download started', fallback);
    } catch (err) {
      toast.push('error', 'Download failed', (err as Error).message);
    } finally {
      setBusy(null);
    }
  };
  const moduleRan = (m?: ModuleKey) => !m || results.module_status[m]?.status === 'completed';

  return (
    <div className="grid gap-4 xl:grid-cols-[1.2fr_1fr]">
      <div className="space-y-4">
        <Card title="PDF report" description="Executive summary, methodology, every module's findings with charts, recommendations and limitations.">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <FileText className="size-8 text-[var(--text-muted)]" strokeWidth={1.5} aria-hidden />
              <div>
                <p className="text-sm font-medium">{analysis.name}</p>
                <p className="text-xs text-[var(--text-muted)]">{analysis.insights ? `Includes the ${analysis.insights.source === 'gemini' ? 'AI-written' : 'deterministic'} explanation` : 'Includes the deterministic explanation'}</p>
              </div>
            </div>
            <Button variant="primary" icon={FileDown} loading={busy === 'pdf'} disabled={busy !== null}
              onClick={() => download('pdf', urls.report(analysis.id), 'chasm-report.pdf')}>Download PDF</Button>
          </div>
        </Card>
        <Card title="CSV exports" description="Machine-readable tables for further analysis. Cells are protected against spreadsheet formula injection." bodyClassName="p-0">
          <ul className="divide-y divide-[var(--border)]">
            {CSV_KINDS.map((c) => {
              const available = moduleRan(c.module);
              return (
                <li key={c.kind} className="flex items-center justify-between gap-4 px-4 py-3">
                  <div className="flex items-start gap-3">
                    <FileSpreadsheet className="mt-0.5 size-4 shrink-0 text-[var(--text-muted)]" aria-hidden />
                    <div>
                      <p className="text-sm font-medium">{c.label}</p>
                      <p className="text-xs text-[var(--text-muted)]">{available ? c.description : 'Module not completed in this analysis.'}</p>
                    </div>
                  </div>
                  <Button size="sm" icon={FileDown} loading={busy === c.kind} disabled={!available || busy !== null}
                    onClick={() => download(c.kind, urls.csv(analysis.id, c.kind), `chasm-${c.kind}.csv`)}>CSV</Button>
                </li>
              );
            })}
          </ul>
        </Card>
      </div>
      <Card title="Analysis summary">
        <KeyValue items={[
          { label: 'Real dataset', value: results.overview.datasets.real },
          { label: 'Synthetic dataset', value: results.overview.datasets.synthetic },
          { label: 'Holdout', value: results.overview.datasets.holdout ?? '—' },
          { label: 'Rows (real / synthetic)', value: `${int(results.overview.real_rows)} / ${int(results.overview.synthetic_rows)}` },
          { label: 'Columns analysed', value: results.overview.n_columns_analysed },
          { label: 'Fidelity', value: score(results.scores.fidelity) },
          { label: 'Coverage', value: score(results.scores.coverage) },
          { label: 'ML utility', value: score(results.scores.utility) },
          { label: 'Privacy', value: <RiskBadge level={results.scores.privacy_risk} /> },
          { label: 'Completed', value: dateTime(analysis.completed_at) },
        ]} />
        <div className="mt-4 space-y-1.5">
          <p className="text-xs font-medium text-[var(--text-secondary)]">Modules</p>
          {Object.entries(results.module_status).map(([module, status]) => (
            <div key={module} className="flex items-center justify-between text-sm">
              <span className="capitalize">{module.replace('_', ' ')}</span>
              <span className="flex items-center gap-2">
                {status?.duration_seconds !== undefined && <span className="text-xs text-[var(--text-muted)] tabular">{status.duration_seconds.toFixed(1)} s</span>}
                <StatusPill status={status?.status ?? 'pending'} />
              </span>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

export function ReportsPage() {
  return (
    <AnalysisResultsPage title="Reports" description="Download the evaluation as a PDF report or as CSV tables.">
      {(results, analysis) => <ReportsView results={results} analysis={analysis} />}
    </AnalysisResultsPage>
  );
}

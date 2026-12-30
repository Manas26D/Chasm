import { CheckCircle2 } from 'lucide-react';
import { useState } from 'react';
import type { ExperimentKey, FairnessResult, GroupPerformance } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { GroupedColumns } from '../components/charts/charts';
import { Callout, Card, SeverityBadge, Table, Tabs, Tag, WarningList } from '../components/ui/primitives';
import { fmt, int, pct, share } from '../lib/format';

const STATUS: Record<FairnessResult['representation'][number]['status'], { severity: string; label: string }> = {
  ok: { severity: 'none', label: 'Proportional' },
  under: { severity: 'medium', label: 'Under-represented' },
  over: { severity: 'low', label: 'Over-represented' },
  missing: { severity: 'high', label: 'Missing' },
};
const EXP_LABEL: Record<ExperimentKey, string> = { trtr: 'Trained on real', tstr: 'Trained on synthetic', combined: 'Real + synthetic' };

function PerformanceTable({ groups, task }: { groups: GroupPerformance[]; task: string }) {
  const cols: (keyof GroupPerformance)[] = task === 'classification' ? ['accuracy', 'precision', 'recall', 'f1', 'selection_rate', 'base_rate'] : ['mae', 'rmse'];
  return (
    <Table>
      <thead><tr><th>Group</th><th className="text-right">Test rows</th>{cols.map((c) => <th key={c} className="text-right capitalize">{String(c).replace('_', ' ')}</th>)}</tr></thead>
      <tbody>{groups.map((g) => (
        <tr key={g.group} className={g.reliable ? undefined : 'text-[var(--text-muted)]'}>
          <td>{g.group}{!g.reliable && <span className="ml-1.5"><Tag tone="outline">small sample</Tag></span>}</td>
          <td className="text-right tabular">{int(g.n)}</td>
          {cols.map((c) => <td key={c} className="text-right tabular">{fmt((g[c] as number | null | undefined) ?? null)}</td>)}
        </tr>
      ))}</tbody>
    </Table>
  );
}

function FairnessView({ fairness }: { fairness: FairnessResult }) {
  const experiments = (Object.keys(fairness.performance?.experiments ?? {}) as ExperimentKey[]);
  const [exp, setExp] = useState<ExperimentKey>(experiments.includes('tstr') ? 'tstr' : experiments[0] ?? 'trtr');
  const current = fairness.performance?.experiments[exp];
  const binary = fairness.target_by_group.some((r) => r.real_positive_rate !== undefined);

  return (
    <div className="space-y-4">
      <Callout title="Diagnostic only">{fairness.disclaimer}</Callout>
      <Card title={`Findings · subgroup "${fairness.subgroup_column}"`}>
        {fairness.findings.length ? (
          <ul className="list-disc space-y-1.5 pl-5 text-sm">{fairness.findings.map((f) => <li key={f}>{f}</li>)}</ul>
        ) : (
          <p className="flex items-center gap-2 text-sm text-[var(--text-secondary)]">
            <CheckCircle2 className="size-4" style={{ color: 'var(--status-good)' }} aria-hidden />
            No material subgroup differences were found by these checks.
          </p>
        )}
      </Card>
      <WarningList warnings={fairness.warnings} />
      <Card title="Representation by group" description="Share of rows per group. Groups whose synthetic share is below 0.8× or above 1.25× the real share are flagged.">
        <GroupedColumns rows={fairness.representation.map((r) => ({ label: r.group, real: r.real_pct ?? 0, synthetic: r.synthetic_pct ?? 0 }))} />
        <Table className="mt-4">
          <thead><tr><th>Group</th><th className="text-right">Real rows</th><th className="text-right">Real</th><th className="text-right">Synthetic</th><th className="text-right">Ratio</th><th>Status</th></tr></thead>
          <tbody>{fairness.representation.map((r) => (
            <tr key={r.group}><td>{r.group}</td><td className="text-right tabular">{int(r.real_count)}</td>
              <td className="text-right tabular">{pct(r.real_pct)}</td><td className="text-right tabular">{pct(r.synthetic_pct)}</td>
              <td className="text-right tabular">{fmt(r.ratio, 2)}</td>
              <td><SeverityBadge severity={STATUS[r.status].severity} label={STATUS[r.status].label} /></td></tr>
          ))}</tbody>
        </Table>
      </Card>

      {fairness.target_by_group.length > 0 && (
        <Card title={`Target "${fairness.target}" by group`} description={binary ? 'Positive-class rate in each group.' : 'Mean target value in each group.'}>
          <GroupedColumns format={binary ? (v) => `${(v * 100).toFixed(1)}%` : (v) => fmt(v)}
            rows={fairness.target_by_group.map((r) => ({ label: r.group, real: (binary ? r.real_positive_rate : r.real_mean) ?? 0, synthetic: (binary ? r.synthetic_positive_rate : r.synthetic_mean) ?? 0 }))} />
          <Table className="mt-4">
            <thead><tr><th>Group</th><th className="text-right">Real rows</th><th className="text-right">Synthetic rows</th><th className="text-right">Real</th><th className="text-right">Synthetic</th><th className="text-right">Target TVD</th></tr></thead>
            <tbody>{fairness.target_by_group.map((r) => (
              <tr key={r.group} className={r.reliable ? undefined : 'text-[var(--text-muted)]'}>
                <td>{r.group}{!r.reliable && <span className="ml-1.5"><Tag tone="outline">small sample</Tag></span>}</td>
                <td className="text-right tabular">{int(r.n_real)}</td><td className="text-right tabular">{int(r.n_synthetic)}</td>
                <td className="text-right tabular">{binary ? share(r.real_positive_rate) : fmt(r.real_mean ?? null)}</td>
                <td className="text-right tabular">{binary ? share(r.synthetic_positive_rate) : fmt(r.synthetic_mean ?? null)}</td>
                <td className="text-right tabular">{fmt(r.target_tvd ?? null)}</td>
              </tr>
            ))}</tbody>
          </Table>
        </Card>
      )}

      <Card title="Fidelity within each group" description="Mean feature similarity (1 − KS / 1 − TVD) computed inside each group." bodyClassName="p-0">
        <Table>
          <thead><tr><th>Group</th><th className="text-right">Mean similarity</th><th>Least similar feature</th><th className="text-right">Its similarity</th></tr></thead>
          <tbody>{fairness.fidelity_by_group.map((r) => (
            <tr key={r.group} className={r.reliable ? undefined : 'text-[var(--text-muted)]'}>
              <td>{r.group}</td><td className="text-right tabular">{fmt(r.mean_similarity)}</td>
              <td>{r.least_similar_feature ?? r.reason ?? '—'}</td><td className="text-right tabular">{fmt(r.least_similarity ?? null)}</td>
            </tr>
          ))}</tbody>
        </Table>
      </Card>

      {fairness.performance ? (
        <Card title="Model performance by group" description={`Model: ${fairness.performance.model}. ${fairness.fairness_metrics_note}`}>
          <Tabs value={exp} onChange={setExp} tabs={experiments.map((e) => ({ value: e, label: EXP_LABEL[e] }))} />
          {current && (
            <>
              <PerformanceTable groups={current.groups} task={fairness.performance.task} />
              {Object.keys(current.disparities).length > 0 && (
                <div className="mt-4">
                  <p className="mb-2 text-xs font-medium text-[var(--text-secondary)]">Between-group disparities (reliable groups only)</p>
                  <Table>
                    <thead><tr><th>Metric</th><th className="text-right">Max − min</th><th className="text-right">Min ÷ max</th><th>Highest</th><th>Lowest</th></tr></thead>
                    <tbody>{Object.values(current.disparities).map((d) => (
                      <tr key={d.metric}><td className="capitalize">{d.metric.replace('_', ' ')}</td><td className="text-right tabular">{fmt(d.difference)}</td>
                        <td className="text-right tabular">{fmt(d.ratio)}</td><td>{d.best_group}</td><td>{d.worst_group}</td></tr>
                    ))}</tbody>
                  </Table>
                </div>
              )}
            </>
          )}
        </Card>
      ) : <Callout>Per-group model performance needs a target column and a completed ML utility module.</Callout>}
    </div>
  );
}

export function FairnessPage() {
  return (
    <AnalysisResultsPage module="fairness" title="Fairness diagnostics"
      description="How a subgroup you choose is represented in the synthetic data, and whether models trained on it behave differently across groups.">
      {(results) => <FairnessView fairness={results.fairness!} />}
    </AnalysisResultsPage>
  );
}

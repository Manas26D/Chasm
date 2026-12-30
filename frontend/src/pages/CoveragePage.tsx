import { useMemo, useState } from 'react';
import type { CoverageGap, CoverageResult } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { GroupedColumns, HorizontalBars, PairedPercentBars } from '../components/charts/charts';
import { Callout, Card, KeyValue, Select, SeverityBadge, StatTile, Table, Tabs, Tag, WarningList } from '../components/ui/primitives';
import { fmt, pct, score } from '../lib/format';

const TYPE_LABEL: Record<CoverageGap['type'], string> = {
  category: 'Category', numeric_range: 'Value range', tail: 'Distribution tail', minority_class: 'Target class',
  combination: 'Combination', cluster: 'Cluster', rare_cluster: 'Rare pocket',
};
const ORDER = { high: 0, medium: 1, low: 2 } as const;

function GapTable({ gaps }: { gaps: CoverageGap[] }) {
  if (!gaps.length) return <p className="p-4 text-sm text-[var(--text-secondary)]">No gaps match the filters.</p>;
  return (
    <Table>
      <thead><tr><th>Severity</th><th>Type</th><th>Segment</th><th className="text-right">Real</th><th className="text-right">Synthetic</th><th className="text-right">Ratio</th><th>Impact</th></tr></thead>
      <tbody>
        {gaps.map((g) => (
          <tr key={g.id}>
            <td><SeverityBadge severity={g.severity} /></td>
            <td className="whitespace-nowrap"><Tag>{TYPE_LABEL[g.type] ?? g.type}</Tag> <span className="text-xs text-[var(--text-muted)]">{g.direction === 'under' ? 'under' : 'over'}</span></td>
            <td className="max-w-[22rem] text-sm">{g.description}</td>
            <td className="text-right tabular">{pct(g.real_pct, 2)}</td>
            <td className="text-right tabular">{pct(g.synthetic_pct, 2)}</td>
            <td className="text-right font-medium tabular">{fmt(g.ratio, 2)}</td>
            <td className="max-w-[20rem] text-xs text-[var(--text-secondary)]">{g.impact}</td>
          </tr>
        ))}
      </tbody>
    </Table>
  );
}

function CoverageView({ coverage }: { coverage: CoverageResult }) {
  const [tab, setTab] = useState<'gaps' | 'features' | 'structure' | 'method'>('gaps');
  const [type, setType] = useState<'all' | CoverageGap['type']>('all');
  const [direction, setDirection] = useState<'all' | 'under' | 'over'>('all');
  const gaps = useMemo(() => coverage.gaps
    .filter((g) => (type === 'all' || g.type === type) && (direction === 'all' || g.direction === direction))
    .sort((a, b) => ORDER[a.severity] - ORDER[b.severity] || Math.abs(Math.log((b.ratio ?? 1) || 1e-3)) - Math.abs(Math.log((a.ratio ?? 1) || 1e-3))),
  [coverage.gaps, type, direction]);
  const types = [...new Set(coverage.gaps.map((g) => g.type))];
  const top = coverage.gaps.filter((g) => g.direction === 'under').sort((a, b) => ORDER[a.severity] - ORDER[b.severity]).slice(0, 10);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Coverage score" value={score(coverage.coverage_score)} unit="/ 100" hint="Mean overlap across checks" />
        <StatTile label="Coverage gaps" value={coverage.n_gaps} hint={`${coverage.severity_counts.high} high · ${coverage.severity_counts.medium} medium · ${coverage.severity_counts.low} low`} />
        <StatTile label="Supported combinations covered" value={pct(coverage.combinations.combination_coverage_pct)}
          hint={`${coverage.combinations.n_covered_combinations} of ${coverage.combinations.n_supported_combinations} feature-pair segments`} />
        <StatTile label="Rare real records uncovered" value={pct(coverage.anomalies?.rare_real_uncovered_pct)} hint="Anomalous real rows with no nearby synthetic row" />
      </div>
      <WarningList warnings={coverage.warnings} />
      <Tabs value={tab} onChange={setTab} tabs={[
        { value: 'gaps', label: 'Gaps', count: coverage.n_gaps },
        { value: 'features', label: 'By feature' },
        { value: 'structure', label: 'Clusters & rare patterns' },
        { value: 'method', label: 'Methodology' },
      ]} />

      {tab === 'gaps' && (
        <>
          {top.length > 0 && (
            <Card title="Most under-represented segments" description="Share of rows in each segment, real vs synthetic.">
              <PairedPercentBars rows={top.map((g) => ({ label: g.description, real: g.real_pct ?? 0, synthetic: g.synthetic_pct ?? 0 }))} />
            </Card>
          )}
          <Card title="All coverage gaps" bodyClassName="p-0" description="Only segments with real support (≥ 5 rows and ≥ 0.5% of data) are flagged."
            actions={
              <div className="flex flex-wrap gap-2">
                <Select aria-label="Gap type" value={type} onChange={(e) => setType(e.target.value as typeof type)} className="h-8 w-40">
                  <option value="all">All types</option>
                  {types.map((t) => <option key={t} value={t}>{TYPE_LABEL[t] ?? t}</option>)}
                </Select>
                <Select aria-label="Direction" value={direction} onChange={(e) => setDirection(e.target.value as typeof direction)} className="h-8 w-36">
                  <option value="all">Both directions</option><option value="under">Under-represented</option><option value="over">Over-represented</option>
                </Select>
              </div>
            }>
            <GapTable gaps={gaps} />
          </Card>
        </>
      )}

      {tab === 'features' && (
        <div className="grid gap-4 xl:grid-cols-2">
          <Card title="Categorical coverage" bodyClassName="p-0">
            {coverage.category_summary.length ? (
              <Table>
                <thead><tr><th>Column</th><th className="text-right">Categories covered</th><th className="text-right">Weighted</th><th className="text-right">Overlap</th></tr></thead>
                <tbody>{coverage.category_summary.map((c) => (
                  <tr key={c.column}><td>{c.column}</td><td className="text-right tabular">{c.n_covered} / {c.n_categories}</td>
                    <td className="text-right tabular">{pct(c.weighted_coverage_pct)}</td><td className="text-right tabular">{fmt(c.overlap)}</td></tr>
                ))}</tbody>
              </Table>
            ) : <p className="p-4 text-sm text-[var(--text-muted)]">No categorical columns.</p>}
          </Card>
          <Card title="Numerical range coverage" bodyClassName="p-0">
            {coverage.numeric_summary.length ? (
              <Table>
                <thead><tr><th>Column</th><th className="text-right">Real range</th><th className="text-right">Synthetic range</th><th className="text-right">Real rows in synth. range</th><th className="text-right">Decile overlap</th></tr></thead>
                <tbody>{coverage.numeric_summary.map((c) => (
                  <tr key={c.column}><td>{c.column}</td>
                    <td className="text-right tabular whitespace-nowrap">{fmt(c.real_min)} – {fmt(c.real_max)}</td>
                    <td className="text-right tabular whitespace-nowrap">{fmt(c.synthetic_min)} – {fmt(c.synthetic_max)}</td>
                    <td className="text-right tabular">{pct(c.real_within_synthetic_range_pct)}</td>
                    <td className="text-right tabular">{fmt(c.segment_overlap)}</td></tr>
                ))}</tbody>
              </Table>
            ) : <p className="p-4 text-sm text-[var(--text-muted)]">No numerical columns.</p>}
          </Card>
          {coverage.minority_class && (
            <Card title={`Target classes · ${coverage.minority_class.target}`} className="xl:col-span-2">
              <GroupedColumns rows={coverage.minority_class.classes.map((c) => ({ label: c.class, real: c.real_pct ?? 0, synthetic: c.synthetic_pct ?? 0 }))} />
            </Card>
          )}
          <Card title="Overlap by check" description="1.0 means real and synthetic shares match in every segment." className="xl:col-span-2">
            <HorizontalBars data={Object.entries(coverage.score_components).filter(([, v]) => v !== null)
              .map(([k, v]) => ({ label: k.replace(/_/g, ' '), value: v ?? 0 }))} />
          </Card>
        </div>
      )}

      {tab === 'structure' && (
        <div className="space-y-4">
          {coverage.clusters ? (
            <Card title={`Cluster coverage · k = ${coverage.clusters.k}`} description={`KMeans on real data (silhouette ${fmt(coverage.clusters.silhouette)}); synthetic rows assigned to the nearest centre. Overlap ${fmt(coverage.clusters.overlap)}.`}>
              <GroupedColumns rows={coverage.clusters.clusters.map((c) => ({ label: `Cluster ${c.cluster}`, real: c.real_pct ?? 0, synthetic: c.synthetic_pct ?? 0 }))} />
              <Table className="mt-4">
                <thead><tr><th>Cluster</th><th>Profile</th><th className="text-right">Real</th><th className="text-right">Synthetic</th><th className="text-right">Ratio</th></tr></thead>
                <tbody>{coverage.clusters.clusters.map((c) => (
                  <tr key={c.cluster}><td>{c.cluster}</td><td className="text-xs text-[var(--text-secondary)]">{c.description}</td>
                    <td className="text-right tabular">{pct(c.real_pct)}</td><td className="text-right tabular">{pct(c.synthetic_pct)}</td><td className="text-right tabular">{fmt(c.ratio, 2)}</td></tr>
                ))}</tbody>
              </Table>
            </Card>
          ) : <Callout>Clustering was not run (too few numerical features or rows).</Callout>}
          {coverage.density && (
            <Card title="Rare pockets (DBSCAN)" description={coverage.density.note}>
              <KeyValue items={[
                { label: 'Dense real regions found', value: coverage.density.n_clusters },
                { label: 'Real rows outside dense regions', value: pct(coverage.density.real_noise_pct) },
                { label: 'Synthetic rows outside real density', value: pct(coverage.density.synthetic_outside_density_pct) },
                { label: 'Sample size', value: coverage.density.sample_size.toLocaleString() },
              ]} />
              {coverage.density.rare_pockets.length > 0 && (
                <Table className="mt-4">
                  <thead><tr><th>Pocket</th><th>Profile</th><th className="text-right">Real</th><th className="text-right">Synthetic</th></tr></thead>
                  <tbody>{coverage.density.rare_pockets.map((p) => (
                    <tr key={p.cluster}><td>{p.cluster}</td><td className="text-xs text-[var(--text-secondary)]">{p.description}</td>
                      <td className="text-right tabular">{pct(p.real_pct, 2)}</td><td className="text-right tabular">{pct(p.synthetic_pct, 2)}</td></tr>
                  ))}</tbody>
                </Table>
              )}
            </Card>
          )}
          {coverage.anomalies && (
            <Card title="Anomaly rates" description={coverage.anomalies.note}>
              <Table>
                <thead><tr><th>Detector</th><th className="text-right">Unseen real rows flagged</th><th className="text-right">Synthetic rows flagged</th></tr></thead>
                <tbody>
                  <tr><td>Isolation Forest</td><td className="text-right tabular">{pct(coverage.anomalies.isolation_forest.real_holdout_rate_pct)}</td><td className="text-right tabular">{pct(coverage.anomalies.isolation_forest.synthetic_rate_pct)}</td></tr>
                  <tr><td>Local Outlier Factor</td><td className="text-right tabular">{pct(coverage.anomalies.local_outlier_factor.real_holdout_rate_pct)}</td><td className="text-right tabular">{pct(coverage.anomalies.local_outlier_factor.synthetic_rate_pct)}</td></tr>
                </tbody>
              </Table>
              {coverage.anomalies.interpretation.length > 0 && (
                <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-[var(--text-secondary)]">{coverage.anomalies.interpretation.map((i) => <li key={i}>{i}</li>)}</ul>
              )}
            </Card>
          )}
        </div>
      )}

      {tab === 'method' && (
        <Card title="Methodology">
          <dl className="space-y-3 text-sm">
            {Object.entries(coverage.methodology).map(([k, v]) => (
              <div key={k}><dt className="font-medium capitalize">{k.replace(/_/g, ' ')}</dt><dd className="text-[var(--text-secondary)]">{v}</dd></div>
            ))}
          </dl>
        </Card>
      )}
    </div>
  );
}

export function CoveragePage() {
  return (
    <AnalysisResultsPage module="coverage" title="Coverage gaps"
      description="Where the synthetic data under- or over-represents real segments, value ranges, combinations and rare patterns.">
      {(results) => <CoverageView coverage={results.coverage!} />}
    </AnalysisResultsPage>
  );
}

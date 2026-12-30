import { useMemo, useState } from 'react';
import type { FeatureComparison, MatrixComparison, Severity, StatisticsResult } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { BoxPlotChart, CategoryChart, DistributionChart, Heatmap, HorizontalBars } from '../components/charts/charts';
import {
  Callout, Card, Input, KeyValue, Select, SeverityBadge, StatTile, Table, Tabs, Tag, WarningList,
} from '../components/ui/primitives';
import { fmt, pct, pValue, score, share } from '../lib/format';

const SEVERITY_ORDER: Record<Severity, number> = { high: 0, medium: 1, low: 2, none: 3, unknown: 4 };

function metricRows(feature: FeatureComparison) {
  const m = feature.metrics as Record<string, number | null>;
  if (feature.kind === 'categorical') {
    return [
      { label: 'Total variation distance', value: fmt(m.tvd) },
      { label: 'Jensen–Shannon divergence', value: fmt(m.jsd) },
      { label: 'Chi-square statistic', value: fmt(m.chi2_statistic) },
      { label: 'Chi-square p-value', value: m.chi2_pvalue === null ? 'withheld' : pValue(m.chi2_pvalue) },
      { label: 'Category coverage', value: share(m.category_coverage) },
      { label: 'Weighted coverage', value: share(m.weighted_category_coverage) },
      { label: 'Categories (real / synthetic)', value: `${m.n_categories_real} / ${m.n_categories_synthetic}` },
      { label: 'Missing rate (real / synthetic)', value: `${share(feature.missing_rate_real)} / ${share(feature.missing_rate_synthetic)}` },
    ];
  }
  return [
    { label: 'KS statistic', value: fmt(m.ks_statistic) },
    { label: 'KS p-value', value: pValue(m.ks_pvalue) },
    { label: 'Wasserstein distance', value: fmt(m.wasserstein) },
    { label: 'Wasserstein (÷ real IQR)', value: fmt(m.wasserstein_normalized) },
    { label: 'Jensen–Shannon divergence', value: fmt(m.jsd) },
    { label: 'Mean (real / synthetic)', value: `${fmt(m.mean_real)} / ${fmt(m.mean_synthetic)}` },
    { label: 'Std. dev. (real / synthetic)', value: `${fmt(m.std_real)} / ${fmt(m.std_synthetic)}` },
    { label: 'Standardised mean difference', value: fmt(m.standardized_mean_difference) },
    { label: 'Synthetic outside real range', value: pct(m.synthetic_out_of_range_pct, 2) },
    { label: 'Missing rate (real / synthetic)', value: `${share(feature.missing_rate_real)} / ${share(feature.missing_rate_synthetic)}` },
  ];
}

function FeatureDetail({ feature }: { feature: FeatureComparison }) {
  const metrics = feature.metrics as Record<string, unknown>;
  const missing = (metrics.missing_categories as { category: string; real_pct: number }[] | undefined) ?? [];
  const unseen = (metrics.new_categories as { category: string; synthetic_pct: number }[] | undefined) ?? [];
  return (
    <Card title={<span className="flex items-center gap-2">{feature.column} <Tag>{feature.kind}</Tag> <SeverityBadge severity={feature.severity} /></span>}
      description={`Similarity ${fmt(feature.similarity)} · effect size ${fmt(feature.effect_size)}`}>
      <p className="mb-4 text-sm text-[var(--text-secondary)]">{feature.explanation}</p>
      <div className="grid gap-6 xl:grid-cols-[1.5fr_1fr]">
        <div className="space-y-6">
          {feature.distribution?.type === 'histogram' && <DistributionChart bins={feature.distribution.bins} />}
          {feature.distribution?.type === 'categorical' && <CategoryChart categories={feature.distribution.categories} />}
          {feature.box && <BoxPlotChart real={feature.box.real} synthetic={feature.box.synthetic} />}
          {!feature.distribution && <p className="text-sm text-[var(--text-muted)]">Not enough values to plot a distribution.</p>}
        </div>
        <div className="space-y-4">
          <KeyValue items={metricRows(feature)} />
          {missing.length > 0 && (
            <div>
              <p className="mb-1 text-xs font-medium text-[var(--text-secondary)]">Real categories absent from synthetic data</p>
              <div className="flex flex-wrap gap-1">{missing.map((m) => <Tag key={m.category}>{m.category} · {pct(m.real_pct)}</Tag>)}</div>
            </div>
          )}
          {unseen.length > 0 && (
            <div>
              <p className="mb-1 text-xs font-medium text-[var(--text-secondary)]">Synthetic categories never seen in real data</p>
              <div className="flex flex-wrap gap-1">{unseen.map((m) => <Tag key={m.category} tone="outline">{m.category} · {pct(m.synthetic_pct)}</Tag>)}</div>
            </div>
          )}
          <WarningList title="Reliability notes" warnings={feature.warnings} />
        </div>
      </div>
    </Card>
  );
}

function MatrixSection({ matrix, title }: { matrix: MatrixComparison; title: string }) {
  const [view, setView] = useState<'difference' | 'real' | 'synthetic'>('difference');
  return (
    <Card title={title} description={`Mean absolute difference ${fmt(matrix.mean_abs_difference)} · max ${fmt(matrix.max_abs_difference)}`}>
      <Tabs value={view} onChange={setView} tabs={[{ value: 'difference', label: 'Synthetic − real' }, { value: 'real', label: 'Real' }, { value: 'synthetic', label: 'Synthetic' }]} />
      <div className="grid gap-6 xl:grid-cols-[1.3fr_1fr]">
        <Heatmap columns={matrix.columns} matrix={matrix[view]} label={view} />
        <div>
          <p className="mb-2 text-xs font-medium text-[var(--text-secondary)]">Largest relationship changes</p>
          <Table>
            <thead><tr><th>Pair</th><th className="text-right">Real</th><th className="text-right">Synthetic</th><th className="text-right">Δ</th></tr></thead>
            <tbody>
              {matrix.top_pairs.slice(0, 8).map((p) => (
                <tr key={`${p.a}-${p.b}`}>
                  <td className="text-xs">{p.a} × {p.b}</td>
                  <td className="text-right tabular">{fmt(p.real)}</td>
                  <td className="text-right tabular">{fmt(p.synthetic)}</td>
                  <td className="text-right font-medium tabular">{fmt(p.difference)}</td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      </div>
      <WarningList warnings={matrix.warnings} />
    </Card>
  );
}

function StatisticsView({ stats }: { stats: StatisticsResult }) {
  const [selected, setSelected] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [severity, setSeverity] = useState<'all' | Severity>('all');
  const [kind, setKind] = useState<'all' | 'numerical' | 'categorical'>('all');
  const [tab, setTab] = useState<'features' | 'relationships' | 'missing' | 'method'>('features');

  const features = useMemo(() => [...stats.features]
    .filter((f) => (severity === 'all' || f.severity === severity) && (kind === 'all' || (kind === 'categorical' ? f.kind === 'categorical' : f.kind !== 'categorical'))
      && f.column.toLowerCase().includes(query.toLowerCase()))
    .sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity] || (b.effect_size ?? 0) - (a.effect_size ?? 0)), [stats.features, severity, kind, query]);
  const active = stats.features.find((f) => f.column === selected) ?? features[0] ?? stats.features[0];

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Fidelity score" value={score(stats.fidelity_score)} unit="/ 100" hint="70% marginal + 30% relationship similarity" />
        <StatTile label="Marginal similarity" value={fmt(stats.marginal_similarity)} hint="Mean of 1 − KS / 1 − TVD" />
        <StatTile label="Relationship similarity" value={fmt(stats.relationship_similarity)} hint="From correlation & association matrices" />
        <StatTile label="Material gaps" value={stats.n_gaps} hint={`${stats.severity_counts.high} high · ${stats.severity_counts.medium} medium`} />
      </div>
      <WarningList warnings={stats.warnings} />
      <Tabs value={tab} onChange={setTab} tabs={[
        { value: 'features', label: 'Features', count: stats.features.length },
        { value: 'relationships', label: 'Relationships' },
        { value: 'missing', label: 'Missing values' },
        { value: 'method', label: 'Methodology' },
      ]} />

      {tab === 'features' && (
        <>
          <Card title="Feature-level comparison" bodyClassName="p-0"
            actions={
              <div className="flex flex-wrap gap-2">
                <Input aria-label="Filter features" placeholder="Filter…" value={query} onChange={(e) => setQuery(e.target.value)} className="h-8 w-36" />
                <Select aria-label="Severity filter" value={severity} onChange={(e) => setSeverity(e.target.value as typeof severity)} className="h-8 w-40">
                  <option value="all">All severities</option><option value="high">High</option><option value="medium">Medium</option>
                  <option value="low">Low</option><option value="none">Negligible</option>
                </Select>
                <Select aria-label="Kind filter" value={kind} onChange={(e) => setKind(e.target.value as typeof kind)} className="h-8 w-32">
                  <option value="all">All kinds</option><option value="numerical">Numerical</option><option value="categorical">Categorical</option>
                </Select>
              </div>
            }>
            <Table>
              <thead><tr><th>Feature</th><th>Kind</th><th>Severity</th><th className="text-right">Effect size</th><th className="text-right">JSD</th><th className="text-right">Test p-value</th><th>Finding</th></tr></thead>
              <tbody>
                {features.map((f) => {
                  const m = f.metrics as Record<string, number | null>;
                  return (
                    <tr key={f.column} className={f.column === active?.column ? 'bg-[var(--surface-2)]' : undefined}>
                      <td><button type="button" className="focus-ring rounded font-medium hover:underline" onClick={() => setSelected(f.column)}>{f.column}</button></td>
                      <td><Tag>{f.kind}</Tag></td>
                      <td><SeverityBadge severity={f.severity} /></td>
                      <td className="text-right tabular">{fmt(f.effect_size)}</td>
                      <td className="text-right tabular">{fmt(m.jsd)}</td>
                      <td className="text-right tabular whitespace-nowrap">{pValue(m.ks_pvalue ?? m.chi2_pvalue)}</td>
                      <td className="max-w-[24rem] truncate text-xs text-[var(--text-secondary)]" title={f.explanation}>{f.explanation}</td>
                    </tr>
                  );
                })}
                {!features.length && <tr><td colSpan={7} className="py-6 text-center text-[var(--text-muted)]">No features match the filters.</td></tr>}
              </tbody>
            </Table>
          </Card>
          {active && <FeatureDetail feature={active} />}
          <Card title="Similarity by feature" description="1 − KS (numerical) or 1 − TVD (categorical). 1.0 means identical marginal distributions.">
            <HorizontalBars data={[...stats.features].filter((f) => f.similarity !== null).sort((a, b) => (a.similarity ?? 0) - (b.similarity ?? 0))
              .map((f) => ({ label: f.column, value: f.similarity ?? 0 }))} />
          </Card>
        </>
      )}

      {tab === 'relationships' && (
        <>
          {stats.correlation ? <MatrixSection matrix={stats.correlation} title="Numerical correlations (Pearson)" />
            : <Callout>Fewer than two numerical columns: no correlation matrix.</Callout>}
          {stats.association ? <MatrixSection matrix={stats.association} title="Categorical associations (bias-corrected Cramér's V)" />
            : <Callout>Fewer than two categorical columns with 2–50 levels: no association matrix.</Callout>}
        </>
      )}

      {tab === 'missing' && (
        <Card title="Missing-value patterns" description={`Pattern total variation distance ${fmt(stats.missingness.pattern_tvd)}`}>
          {!stats.missingness.has_missing_values ? <p className="text-sm text-[var(--text-secondary)]">Neither dataset contains missing values in the analysed columns.</p> : (
            <div className="grid gap-6 xl:grid-cols-2">
              <Table>
                <thead><tr><th>Column</th><th className="text-right">Real</th><th className="text-right">Synthetic</th><th className="text-right">Δ</th></tr></thead>
                <tbody>{stats.missingness.per_column.filter((c) => (c.real_rate ?? 0) > 0 || (c.synthetic_rate ?? 0) > 0).map((c) => (
                  <tr key={c.column}><td>{c.column}</td><td className="text-right tabular">{share(c.real_rate)}</td><td className="text-right tabular">{share(c.synthetic_rate)}</td><td className="text-right tabular">{share(c.difference)}</td></tr>
                ))}</tbody>
              </Table>
              <Table>
                <thead><tr><th>Missing together</th><th className="text-right">Real</th><th className="text-right">Synthetic</th></tr></thead>
                <tbody>{stats.missingness.patterns.map((p) => (
                  <tr key={p.pattern}><td className="text-xs">{p.pattern.replace(/\|/g, ' + ')}</td><td className="text-right tabular">{share(p.real_rate)}</td><td className="text-right tabular">{share(p.synthetic_rate)}</td></tr>
                ))}</tbody>
              </Table>
            </div>
          )}
        </Card>
      )}

      {tab === 'method' && (
        <Card title="Methodology">
          <dl className="space-y-3 text-sm">
            {Object.entries(stats.methodology).map(([key, value]) => (
              <div key={key}>
                <dt className="font-medium capitalize">{key.replace(/_/g, ' ')}</dt>
                <dd className="text-[var(--text-secondary)]">{typeof value === 'string' ? value : Object.entries(value).map(([k, v]) => `${k}: ${v}`).join(' · ')}</dd>
              </div>
            ))}
          </dl>
        </Card>
      )}
    </div>
  );
}

export function StatisticsPage() {
  return (
    <AnalysisResultsPage module="statistics" title="Statistical comparison"
      description="Per-feature distribution tests, divergences and relationship structure. Severity is judged by effect size, not by p-values.">
      {(results) => <StatisticsView stats={results.statistics!} />}
    </AnalysisResultsPage>
  );
}

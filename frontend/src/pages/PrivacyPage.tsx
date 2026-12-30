import { ShieldAlert } from 'lucide-react';
import type { DistanceSummary, PrivacyResult } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { DcrChart } from '../components/charts/charts';
import { Callout, Card, KeyValue, RiskBadge, StatTile, Table, WarningList } from '../components/ui/primitives';
import { fmt, int, pct, share } from '../lib/format';

const QUANTILES: (keyof DistanceSummary)[] = ['p1', 'p5', 'p25', 'median', 'p75', 'p95'];

function DistanceTable({ title, synthetic, baseline }: { title: string; synthetic: DistanceSummary; baseline: DistanceSummary }) {
  return (
    <div>
      <p className="mb-2 text-xs font-medium text-[var(--text-secondary)]">{title}</p>
      <Table>
        <thead><tr><th /><th className="text-right">p1</th><th className="text-right">p5</th><th className="text-right">p25</th><th className="text-right">Median</th><th className="text-right">p75</th><th className="text-right">p95</th></tr></thead>
        <tbody>
          <tr><td className="whitespace-nowrap">Synthetic → real</td>{QUANTILES.map((q) => <td key={q} className="text-right tabular">{fmt(synthetic[q] ?? null, 4)}</td>)}</tr>
          <tr><td className="whitespace-nowrap">Baseline</td>{QUANTILES.map((q) => <td key={q} className="text-right tabular">{fmt(baseline[q] ?? null, 4)}</td>)}</tr>
        </tbody>
      </Table>
    </div>
  );
}

function PrivacyView({ privacy }: { privacy: PrivacyResult }) {
  if (privacy.status === 'skipped') return <Callout title="Privacy not evaluated">{privacy.reason}</Callout>;
  const mia = privacy.membership_inference;
  return (
    <div className="space-y-4">
      <Callout tone="warning" title="These are empirical risk indicators, not guarantees">
        Chasm measures how close synthetic records sit to real ones. It does not provide differential privacy or any formal privacy guarantee.
      </Callout>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Overall risk" value={<RiskBadge level={privacy.risk_level} />} hint="Rule-based, see below" />
        <StatTile label="Exact copies of real rows" value={int(privacy.exact_matches)} hint={`${share(privacy.exact_match_rate, 2)} of synthetic rows`} />
        <StatTile label="Unusually close records" value={int(privacy.suspicious_records ?? null)} hint={`${pct(privacy.suspicious_rate_pct, 2)} closer than the baseline's 5th percentile`} />
        <StatTile label="Membership-inference AUC" value={mia?.status === 'completed' ? fmt(mia.auc) : '—'}
          hint={mia?.status === 'completed' ? `Attacker advantage ${fmt(mia.advantage)}` : mia?.reason ?? 'Not requested'} />
      </div>
      {privacy.risk_reasons && privacy.risk_reasons.length > 0 && (
        <Card title="Why this risk level">
          <ul className="list-disc space-y-1 pl-5 text-sm text-[var(--text-secondary)]">{privacy.risk_reasons.map((r) => <li key={r}>{r}</li>)}</ul>
        </Card>
      )}
      <WarningList warnings={privacy.warnings} />
      {privacy.dcr && (
        <Card title="Distance to closest record (DCR)"
          description={`Baseline: distance from ${privacy.baseline_source ?? 'unseen real rows'} to the reference real rows. Median ratio synthetic ÷ baseline = ${fmt(privacy.dcr.median_ratio)}.`}>
          <DcrChart histogram={privacy.dcr.histogram} threshold={privacy.dcr.threshold_p5} />
          <div className="mt-4 grid gap-6 xl:grid-cols-2">
            <DistanceTable title="DCR quantiles" synthetic={privacy.dcr.synthetic} baseline={privacy.dcr.baseline} />
            {privacy.nndr && <DistanceTable title="Nearest-neighbour distance ratio (NNDR)" synthetic={privacy.nndr.synthetic} baseline={privacy.nndr.baseline} />}
          </div>
          <p className="mt-3 text-sm text-[var(--text-secondary)]">
            {pct(privacy.dcr.share_below_p5_pct, 2)} of synthetic records are closer to a real record than the baseline's 5th percentile (expected ≈ {privacy.dcr.expected_share_below_p5_pct}% if the generator does not memorise).
          </p>
        </Card>
      )}
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Evaluation details">
          <KeyValue items={[
            { label: 'Synthetic rows evaluated', value: int(privacy.n_synthetic_evaluated ?? null) },
            { label: 'Real reference rows', value: int(privacy.n_reference ?? null) },
            { label: 'Baseline rows', value: int(privacy.n_baseline ?? null) },
            { label: 'Duplicates within synthetic', value: int(privacy.synthetic_internal_duplicates ?? null) },
          ]} />
          {privacy.distance && <p className="mt-3 text-xs text-[var(--text-muted)]">{privacy.distance}</p>}
          {privacy.suspicious_row_numbers && privacy.suspicious_row_numbers.length > 0 && (
            <div className="mt-3">
              <p className="text-xs font-medium text-[var(--text-secondary)]">Closest synthetic row numbers (0-based, for review in your own environment)</p>
              <p className="mt-1 font-mono text-xs break-words text-[var(--text-secondary)]">{privacy.suspicious_row_numbers.slice(0, 50).join(', ')}{privacy.suspicious_row_numbers.length > 50 ? ' …' : ''}</p>
            </div>
          )}
        </Card>
        <Card title="Membership inference">
          {mia?.status === 'completed' ? (
            <>
              <div className="mb-3 flex items-center gap-2"><ShieldAlert className="size-4 text-[var(--text-muted)]" aria-hidden /><RiskBadge level={mia.risk_level} /></div>
              <KeyValue items={[
                { label: 'Attack AUC', value: fmt(mia.auc) }, { label: 'Advantage (2·AUC − 1)', value: fmt(mia.advantage) },
                { label: 'Members (training rows)', value: int(mia.n_members ?? null) }, { label: 'Non-members (holdout rows)', value: int(mia.n_non_members ?? null) },
              ]} />
              <p className="mt-3 text-sm text-[var(--text-secondary)]">{mia.interpretation}</p>
              {mia.attack && <p className="mt-2 text-xs text-[var(--text-muted)]">{mia.attack}</p>}
            </>
          ) : <p className="text-sm text-[var(--text-secondary)]">{mia?.reason ?? 'Not requested. Enable it with a real holdout dataset when configuring the analysis.'}</p>}
        </Card>
      </div>
      {privacy.risk_rules && (
        <Card title="Risk rules">
          <dl className="space-y-2 text-sm">
            {(['high', 'medium', 'low'] as const).map((level) => (
              <div key={level} className="flex flex-wrap items-start gap-3">
                <dt className="w-28 shrink-0"><RiskBadge level={level} /></dt>
                <dd className="min-w-0 flex-1 text-[var(--text-secondary)]">{privacy.risk_rules![level]}</dd>
              </div>
            ))}
          </dl>
        </Card>
      )}
      <Card title="Limitations">
        <ul className="list-disc space-y-1 pl-5 text-sm text-[var(--text-secondary)]">{privacy.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
      </Card>
    </div>
  );
}

export function PrivacyPage() {
  return (
    <AnalysisResultsPage module="privacy" title="Privacy indicators"
      description="Exact copies, distance to closest record and membership inference. Indicators of memorisation risk, not formal guarantees.">
      {(results) => <PrivacyView privacy={results.privacy!} />}
    </AnalysisResultsPage>
  );
}

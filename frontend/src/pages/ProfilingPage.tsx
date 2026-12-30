import { Download, ScanSearch } from 'lucide-react';
import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api, downloadFile, urls } from '../api/client';
import type { ColumnProfile } from '../api/types';
import { HorizontalBars } from '../components/charts/charts';
import { useToast } from '../components/ui/feedback';
import {
  Button, Card, EmptyState, ErrorState, KeyValue, LinkButton, PageHeader, Select, Spinner, StatTile, Table, Tag, WarningList,
} from '../components/ui/primitives';
import { bytes, fmt, int, pct } from '../lib/format';
import { useAsync } from '../lib/useAsync';

function ColumnDetail({ column }: { column: ColumnProfile }) {
  if (column.numeric) {
    const n = column.numeric;
    const maxCount = Math.max(...n.histogram.map((b) => b.count), 1);
    return (
      <div className="grid gap-4 lg:grid-cols-[1fr_18rem]">
        <HorizontalBars max={maxCount} format={(v) => int(v)}
          data={n.histogram.map((b) => ({ label: `${fmt(b.start, 3)} – ${fmt(b.end, 3)}`, value: b.count }))} />
        <KeyValue items={[
          { label: 'Mean', value: fmt(n.mean) }, { label: 'Median', value: fmt(n.median) }, { label: 'Std. dev.', value: fmt(n.std) },
          { label: 'Min', value: fmt(n.min) }, { label: 'Max', value: fmt(n.max) }, { label: 'Skewness', value: fmt(n.skewness) },
          { label: 'IQR outliers', value: `${int(n.n_outliers)} (${pct(n.outlier_pct)})` }, { label: 'Zeros', value: int(n.n_zeros) },
        ]} />
      </div>
    );
  }
  if (column.categorical) {
    const c = column.categorical;
    return (
      <div className="space-y-2">
        <HorizontalBars max={Math.max(...c.top_categories.map((t) => t.count), 1)} format={(v) => int(v)}
          data={c.top_categories.map((t) => ({ label: t.value, value: t.count }))} />
        {c.other_count > 0 && <p className="text-xs text-[var(--text-muted)]">{int(c.other_count)} rows fall in {c.n_categories - c.top_categories.length} further categories.</p>}
      </div>
    );
  }
  return <p className="text-sm text-[var(--text-secondary)]">No distribution is shown for {column.kind} columns.</p>;
}

export function ProfilingPage() {
  const toast = useToast();
  const [params, setParams] = useSearchParams();
  const datasets = useAsync(() => api.datasets(), []);
  const selected = params.get('dataset') ?? datasets.data?.[0]?.id;
  const profile = useAsync(() => api.profile(selected!), [selected], Boolean(selected));
  const preview = useAsync(() => api.preview(selected!, 15), [selected], Boolean(selected));
  const [column, setColumn] = useState<string | null>(null);

  const header = (
    <PageHeader title="Dataset profiling" description="Column types, summary statistics, missing values, duplicates, outliers and class imbalance."
      actions={datasets.data?.length ? (
        <>
          <Select aria-label="Dataset" value={selected ?? ''} className="w-72" onChange={(e) => { setColumn(null); setParams({ dataset: e.target.value }); }}>
            {datasets.data.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.role})</option>)}
          </Select>
          {selected && <Button icon={Download} onClick={() => downloadFile(urls.profileCsv(selected), 'profile.csv').catch((e: Error) => toast.push('error', 'Export failed', e.message))}>Export CSV</Button>}
        </>
      ) : undefined} />
  );

  if (datasets.loading) return <>{header}<Spinner /></>;
  if (datasets.error) return <>{header}<ErrorState message={datasets.error.message} onRetry={datasets.reload} /></>;
  if (!datasets.data?.length) {
    return <>{header}<EmptyState icon={ScanSearch} title="No datasets to profile" description="Upload a dataset first."
      action={<LinkButton to="/datasets" variant="primary">Go to datasets</LinkButton>} /></>;
  }
  if (profile.loading) return <>{header}<Spinner /></>;
  if (profile.error) return <>{header}<ErrorState message={profile.error.message} onRetry={profile.reload} /></>;
  const p = profile.data?.profile;
  if (!p) return header;
  const active = p.columns.find((c) => c.name === column) ?? p.columns.find((c) => c.numeric || c.categorical) ?? p.columns[0];

  return (
    <>
      {header}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatTile label="Rows" value={int(p.n_rows)} hint={`${p.n_columns} columns · ${bytes(p.memory_bytes)} in memory`} />
        <StatTile label="Missing cells" value={pct(p.missing_pct)} hint={`${int(p.missing_cells)} cells`} />
        <StatTile label="Duplicate rows" value={int(p.n_duplicate_rows)} hint={pct(p.duplicate_pct)} />
        <StatTile label="Column kinds" value={Object.keys(p.kind_counts).length}
          hint={Object.entries(p.kind_counts).map(([k, v]) => `${v} ${k}`).join(' · ')} />
      </div>
      {p.warnings.length > 0 && <div className="mt-4"><WarningList warnings={p.warnings} /></div>}

      <div className="mt-6 grid gap-4 xl:grid-cols-[1.4fr_1fr]">
        <Card title="Columns" description="Select a column to inspect its distribution." bodyClassName="p-0">
          <Table>
            <thead><tr><th>Column</th><th>Kind</th><th className="text-right">Missing</th><th className="text-right">Unique</th><th className="text-right">Mean / top</th><th>Notes</th></tr></thead>
            <tbody>
              {p.columns.map((c) => (
                <tr key={c.name} className={c.name === active?.name ? 'bg-[var(--surface-2)]' : undefined}>
                  <td><button type="button" className="focus-ring rounded font-medium hover:underline" onClick={() => setColumn(c.name)}>{c.name}</button></td>
                  <td><Tag>{c.kind}</Tag></td>
                  <td className="text-right tabular">{pct(c.missing_pct)}</td>
                  <td className="text-right tabular">{int(c.n_unique)}</td>
                  <td className="max-w-[10rem] truncate text-right tabular">{c.numeric ? fmt(c.numeric.mean) : c.categorical?.top_categories[0]?.value ?? '—'}</td>
                  <td className="max-w-[16rem] text-xs text-[var(--text-muted)]">{c.warnings[0] ?? ''}</td>
                </tr>
              ))}
            </tbody>
          </Table>
        </Card>
        {active && (
          <Card title={active.name} description={`${active.kind} · ${active.dtype}`}>
            <ColumnDetail column={active} />
            {active.warnings.length > 0 && <div className="mt-3"><WarningList title="Column notes" warnings={active.warnings} /></div>}
          </Card>
        )}
      </div>

      <div className="mt-6 grid gap-4 xl:grid-cols-[1fr_1.4fr]">
        <Card title="Class balance" description="Categorical columns with 2–20 classes; potential prediction targets.">
          {p.class_balance.length === 0 ? <p className="text-sm text-[var(--text-secondary)]">No categorical columns with 2–20 classes.</p> : (
            <Table>
              <thead><tr><th>Column</th><th>Minority class</th><th className="text-right">Minority share</th><th className="text-right">Ratio</th><th>Status</th></tr></thead>
              <tbody>
                {p.class_balance.map((b) => (
                  <tr key={b.column}>
                    <td className="font-medium">{b.column}</td>
                    <td>{b.minority_class}</td>
                    <td className="text-right tabular">{pct(b.minority_pct)}</td>
                    <td className="text-right tabular">{fmt(b.imbalance_ratio, 2)}:1</td>
                    <td>{b.is_imbalanced ? <Tag>imbalanced</Tag> : <span className="text-xs text-[var(--text-muted)]">balanced</span>}</td>
                  </tr>
                ))}
              </tbody>
            </Table>
          )}
        </Card>
        <Card title="Preview" description={preview.data ? `First ${preview.data.rows.length} of ${int(preview.data.total_rows)} rows` : undefined} bodyClassName="p-0">
          {preview.loading ? <Spinner /> : preview.error ? <div className="p-4"><ErrorState message={preview.error.message} /></div> : preview.data && (
            <div className="max-h-96 overflow-auto">
              <Table>
                <thead><tr>{preview.data.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                <tbody>
                  {preview.data.rows.map((row, i) => (
                    <tr key={i}>{row.map((v, j) => <td key={j} className="whitespace-nowrap tabular">{v === null ? <span className="text-[var(--text-muted)]">null</span> : String(v)}</td>)}</tr>
                  ))}
                </tbody>
              </Table>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}

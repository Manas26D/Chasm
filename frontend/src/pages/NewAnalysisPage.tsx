import { Play } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { api, ApiError } from '../api/client';
import type { AnalysisConfig, ModelKey, ModuleKey, SchemaMatch } from '../api/types';
import { useToast } from '../components/ui/feedback';
import {
  Button, Callout, Card, Checkbox, EmptyState, ErrorState, Field, Input, LinkButton, PageHeader, Select, SeverityBadge, Spinner, Table, Tag,
} from '../components/ui/primitives';
import { int } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { validateAnalysisForm, type FormErrors } from '../lib/validation';

const MODELS: { key: ModelKey; label: string }[] = [
  { key: 'linear', label: 'Logistic / Ridge regression' },
  { key: 'random_forest', label: 'Random Forest' },
  { key: 'xgboost', label: 'XGBoost' },
  { key: 'lightgbm', label: 'LightGBM' },
];
const MODULES: { key: ModuleKey; label: string; description: string }[] = [
  { key: 'statistics', label: 'Statistical comparison', description: 'Distribution tests, divergences, correlations' },
  { key: 'coverage', label: 'Coverage gaps', description: 'Underrepresented segments and rare patterns' },
  { key: 'ml_utility', label: 'ML utility', description: 'TRTR / TSTR / combined experiments (needs a target)' },
  { key: 'privacy', label: 'Privacy indicators', description: 'Exact copies and distance to closest record' },
  { key: 'fairness', label: 'Fairness diagnostics', description: 'Subgroup representation and performance (needs a subgroup)' },
];
const ANALYSABLE = new Set(['numerical', 'categorical', 'datetime']);

interface Row { include: boolean; synthetic: string; kind: 'auto' | 'numerical' | 'categorical' }

export function NewAnalysisPage() {
  const toast = useToast();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const datasets = useAsync(() => api.datasets(), []);
  const [realId, setRealId] = useState(params.get('real') ?? '');
  const [syntheticId, setSyntheticId] = useState(params.get('synthetic') ?? '');
  const [holdoutId, setHoldoutId] = useState('');
  const [rows, setRows] = useState<Record<string, Row>>({});
  const [name, setName] = useState('');
  const [target, setTarget] = useState('');
  const [taskType, setTaskType] = useState<'auto' | 'classification' | 'regression'>('auto');
  const [subgroup, setSubgroup] = useState('');
  const [models, setModels] = useState<ModelKey[]>(['linear', 'random_forest', 'xgboost']);
  const [modules, setModules] = useState<Record<ModuleKey, boolean>>({ statistics: true, coverage: true, ml_utility: true, privacy: true, fairness: true });
  const [normalize, setNormalize] = useState(false);
  const [testSize, setTestSize] = useState(0.25);
  const [seed, setSeed] = useState(42);
  const [mia, setMia] = useState(false);
  const [shap, setShap] = useState(true);
  const [errors, setErrors] = useState<FormErrors>({});
  const [submitting, setSubmitting] = useState(false);

  const real = (datasets.data ?? []).filter((d) => d.role === 'real');
  const synthetic = (datasets.data ?? []).filter((d) => d.role === 'synthetic');

  // The schema comparison is keyed by the dataset pair, so "loading" and stale results are derived, not set.
  const pairKey = realId && syntheticId ? `${realId}:${syntheticId}` : '';
  const [schema, setSchema] = useState<{ key: string; match?: SchemaMatch; error?: string } | null>(null);
  useEffect(() => {
    if (!pairKey) return;
    let cancelled = false;
    api.schemaMatch(realId, syntheticId).then((result) => {
      if (cancelled) return;
      const next: Record<string, Row> = {};
      for (const col of result.columns) {
        next[col.real_column] = { include: col.include_by_default, synthetic: col.synthetic_column ?? '', kind: 'auto' };
      }
      setSchema({ key: pairKey, match: result });
      setRows(next);
      setNormalize(result.issues.some((i) => i.type === 'category_representation'));
      setTarget('');
      setSubgroup('');
    }).catch((err: ApiError) => {
      if (!cancelled) setSchema({ key: pairKey, error: err.message });
    });
    return () => { cancelled = true; };
  }, [pairKey, realId, syntheticId]);
  const current = pairKey && schema?.key === pairKey ? schema : null;
  const match = current?.match ?? null;
  const matchError = current?.error ?? null;
  const matching = Boolean(pairKey) && !current;

  const included = useMemo(() => Object.entries(rows).filter(([, r]) => r.include && r.synthetic).map(([c]) => c), [rows]);
  const update = (column: string, patch: Partial<Row>) => setRows((all) => ({ ...all, [column]: { ...all[column], ...patch } }));

  const submit = async () => {
    const found = validateAnalysisForm({ realId, syntheticId, holdoutId, included: included.length, modules, target, subgroup, models, testSize });
    setErrors(found);
    if (Object.keys(found).length) {
      toast.push('error', 'Check the form', Object.values(found)[0]);
      return;
    }
    const mapping: Record<string, string> = {};
    const kinds: Record<string, 'numerical' | 'categorical'> = {};
    for (const column of included) {
      mapping[column] = rows[column].synthetic;
      if (rows[column].kind !== 'auto') kinds[column] = rows[column].kind as 'numerical' | 'categorical';
    }
    const config: AnalysisConfig = {
      name: name.trim() || null, real_dataset_id: realId, synthetic_dataset_id: syntheticId, holdout_dataset_id: holdoutId || null,
      column_mapping: mapping, column_types: kinds, normalize_categories: normalize,
      target_column: modules.ml_utility || target ? target || null : null, task_type: taskType, models, test_size: testSize,
      random_state: seed, subgroup_column: subgroup || null, modules, run_membership_inference: mia, compute_shap: shap,
    };
    setSubmitting(true);
    try {
      const created = await api.createAnalysis(config);
      toast.push('success', 'Analysis started', 'Results appear as soon as each module finishes.');
      navigate(`/analyses?highlight=${created.id}`);
    } catch (err) {
      toast.push('error', 'Could not start the analysis', (err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  if (datasets.loading) return <><PageHeader title="New analysis" /><Spinner /></>;
  if (datasets.error) return <><PageHeader title="New analysis" /><ErrorState message={datasets.error.message} onRetry={datasets.reload} /></>;
  if (!real.length || !synthetic.length) {
    return (
      <>
        <PageHeader title="New analysis" />
        <EmptyState title="You need a real and a synthetic dataset" description="Upload both on the Datasets page, or load the bundled sample data."
          action={<LinkButton to="/datasets" variant="primary">Go to datasets</LinkButton>} />
      </>
    );
  }

  const mappedColumns = match?.columns.filter((c) => rows[c.real_column]?.include && rows[c.real_column]?.synthetic) ?? [];
  const synthColumns = match ? [...new Set([...match.columns.map((c) => c.synthetic_column).filter(Boolean) as string[], ...match.extra_synthetic_columns.map((c) => c.name)])] : [];

  return (
    <>
      <PageHeader title="New analysis" description="Choose the datasets, confirm how their columns correspond, and configure the evaluation." />
      <div className="space-y-4">
        <Card title="1 · Datasets">
          <div className="grid gap-4 md:grid-cols-3">
            <Field label="Real dataset" htmlFor="real" error={errors.real}>
              <Select id="real" value={realId} onChange={(e) => setRealId(e.target.value)}>
                <option value="">Select…</option>
                {real.map((d) => <option key={d.id} value={d.id}>{d.name} · {int(d.n_rows)} rows</option>)}
              </Select>
            </Field>
            <Field label="Synthetic dataset" htmlFor="synthetic" error={errors.synthetic}>
              <Select id="synthetic" value={syntheticId} onChange={(e) => setSyntheticId(e.target.value)}>
                <option value="">Select…</option>
                {synthetic.map((d) => <option key={d.id} value={d.id}>{d.name} · {int(d.n_rows)} rows</option>)}
              </Select>
            </Field>
            <Field label="Real holdout (optional)" htmlFor="holdout" error={errors.holdout}
              hint="Real rows the generator never saw. Used as the ML test set and privacy baseline; enables membership inference.">
              <Select id="holdout" value={holdoutId} onChange={(e) => { setHoldoutId(e.target.value); if (!e.target.value) setMia(false); }}>
                <option value="">None — split the real data</option>
                {real.filter((d) => d.id !== realId).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
              </Select>
            </Field>
          </div>
        </Card>

        <Card title="2 · Schema mapping" description="Every real column is listed. Unmapped or excluded columns are reported in the results, never silently ignored." bodyClassName="p-0">
          {!realId || !syntheticId ? <p className="p-4 text-sm text-[var(--text-secondary)]">Select both datasets to compare their schemas.</p>
            : matching ? <Spinner label="Comparing schemas…" /> : matchError ? <div className="p-4"><ErrorState message={matchError} /></div> : match && (
              <>
                {match.issues.length > 0 && (
                  <div className="space-y-1.5 border-b border-[var(--border)] p-4">
                    {match.issues.map((issue, i) => (
                      <div key={i} className="flex items-start gap-2 text-sm">
                        <SeverityBadge severity={issue.severity} />
                        <span className="text-[var(--text-secondary)]">{issue.message}</span>
                      </div>
                    ))}
                  </div>
                )}
                <Table>
                  <thead><tr><th>Include</th><th>Real column</th><th>Synthetic column</th><th>Detected kind</th><th>Analyse as</th><th>Notes</th></tr></thead>
                  <tbody>
                    {match.columns.map((col) => {
                      const row = rows[col.real_column];
                      if (!row) return null;
                      const analysable = ANALYSABLE.has(col.real_kind) || row.kind !== 'auto';
                      return (
                        <tr key={col.real_column}>
                          <td><input type="checkbox" aria-label={`Include ${col.real_column}`} className="size-4 accent-[var(--accent)]"
                            checked={row.include} disabled={!row.synthetic} onChange={(e) => update(col.real_column, { include: e.target.checked })} /></td>
                          <td className="font-medium">{col.real_column}</td>
                          <td>
                            <Select aria-label={`Synthetic column for ${col.real_column}`} value={row.synthetic} className="h-8 w-44"
                              onChange={(e) => update(col.real_column, { synthetic: e.target.value, include: Boolean(e.target.value) })}>
                              <option value="">— not mapped —</option>
                              {synthColumns.map((s) => <option key={s} value={s}>{s}</option>)}
                            </Select>
                          </td>
                          <td className="whitespace-nowrap"><Tag>{col.real_kind}</Tag>{col.synthetic_kind && col.synthetic_kind !== col.real_kind && <> → <Tag tone="outline">{col.synthetic_kind}</Tag></>}</td>
                          <td>
                            <Select aria-label={`Analyse ${col.real_column} as`} value={row.kind} className="h-8 w-36"
                              onChange={(e) => update(col.real_column, { kind: e.target.value as Row['kind'] })}>
                              <option value="auto">{analysable ? `auto (${col.real_kind})` : 'excluded'}</option>
                              <option value="numerical">numerical</option>
                              <option value="categorical">categorical</option>
                            </Select>
                          </td>
                          <td className="max-w-[20rem] text-xs text-[var(--text-muted)]">{col.notes.join(' ')}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </Table>
                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border)] p-4">
                  <Checkbox label="Normalise category labels" description="Case-fold and trim labels so 'Male' and 'male' are the same category."
                    checked={normalize} onChange={setNormalize} />
                  <p className="text-sm text-[var(--text-secondary)]">{included.length} of {match.n_real_columns} columns included</p>
                </div>
                {errors.mapping && <p className="px-4 pb-3 text-sm text-red-600" role="alert">{errors.mapping}</p>}
              </>
            )}
        </Card>

        <Card title="3 · Evaluation">
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="space-y-4">
              <Field label="Modules" error={errors.modules}>
                <div className="space-y-2.5">
                  {MODULES.map((m) => (
                    <Checkbox key={m.key} label={m.label} description={m.description} checked={modules[m.key]}
                      onChange={(v) => setModules((all) => ({ ...all, [m.key]: v }))} />
                  ))}
                </div>
              </Field>
              <Field label="Analysis name (optional)" htmlFor="name">
                <Input id="name" value={name} onChange={(e) => setName(e.target.value)} maxLength={120} placeholder="e.g. CTGAN v3 vs production sample" />
              </Field>
            </div>
            <div className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <Field label="Target column" htmlFor="target" error={errors.target} hint="Predicted in the ML experiments.">
                  <Select id="target" value={target} onChange={(e) => setTarget(e.target.value)} disabled={!mappedColumns.length}>
                    <option value="">None</option>
                    {mappedColumns.map((c) => <option key={c.real_column} value={c.real_column}>{c.real_column}</option>)}
                  </Select>
                </Field>
                <Field label="Task" htmlFor="task">
                  <Select id="task" value={taskType} onChange={(e) => setTaskType(e.target.value as typeof taskType)}>
                    <option value="auto">Auto-detect</option>
                    <option value="classification">Classification</option>
                    <option value="regression">Regression</option>
                  </Select>
                </Field>
                <Field label="Subgroup column" htmlFor="subgroup" error={errors.subgroup} hint="You choose it; Chasm never assumes which attributes are sensitive.">
                  <Select id="subgroup" value={subgroup} onChange={(e) => setSubgroup(e.target.value)} disabled={!mappedColumns.length}>
                    <option value="">None</option>
                    {mappedColumns.filter((c) => c.real_column !== target).map((c) => <option key={c.real_column} value={c.real_column}>{c.real_column}</option>)}
                  </Select>
                </Field>
                <Field label="Test size" htmlFor="testSize" error={errors.testSize} hint="Share of real rows held out (ignored with a holdout).">
                  <Input id="testSize" type="number" min={0.1} max={0.5} step={0.05} value={testSize} onChange={(e) => setTestSize(Number(e.target.value))} />
                </Field>
                <Field label="Random seed" htmlFor="seed">
                  <Input id="seed" type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
                </Field>
              </div>
              <Field label="Models" error={errors.models}>
                <div className="grid gap-2 sm:grid-cols-2">
                  {MODELS.map((m) => (
                    <Checkbox key={m.key} label={m.label} checked={models.includes(m.key)}
                      onChange={(v) => setModels((all) => (v ? [...all, m.key] : all.filter((k) => k !== m.key)))} />
                  ))}
                </div>
              </Field>
              <div className="space-y-2.5">
                <Checkbox label="SHAP explanations" description="TreeExplainer on the first tree model (slower)." checked={shap} onChange={setShap} />
                <Checkbox label="Membership-inference test" description={holdoutId ? 'Distance-based attack using the holdout as non-members.' : 'Requires a real holdout dataset.'}
                  checked={mia} disabled={!holdoutId} onChange={setMia} />
              </div>
            </div>
          </div>
        </Card>

        {!holdoutId && modules.ml_utility && (
          <Callout title="About test isolation">
            The real data is split into train and test before any model or preprocessing is fitted. If the synthetic data was generated from
            the full real dataset, its generator has seen the test rows; supply a holdout for a strictly isolated evaluation.
          </Callout>
        )}
        <div className="flex justify-end gap-2">
          <LinkButton to="/analyses">Cancel</LinkButton>
          <Button variant="primary" icon={Play} onClick={submit} loading={submitting}>Run analysis</Button>
        </div>
      </div>
    </>
  );
}

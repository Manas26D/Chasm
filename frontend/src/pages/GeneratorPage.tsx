import { ArrowRight, GitBranch, GitCompare, Lightbulb, Play, Wand2, X } from 'lucide-react';
import { useMemo, useState } from 'react';
import { api } from '../api/client';
import type {
  GenerationJob, GenerationRequest, GenerationSuggestion, GeneratorCatalogue, GeneratorKey, GeneratorParamSpec, ModelKey, VersionComparison,
} from '../api/types';
import { useToast } from '../components/ui/feedback';
import {
  Button, Callout, Card, Checkbox, EmptyState, ErrorState, Field, Input, LinkButton, PageHeader, ProgressBar, Select, Spinner,
  StatusPill, Table, Tag,
} from '../components/ui/primitives';
import { dateTime, fmt, int, label as formatLabel } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { usePolling } from '../lib/usePolling';
import { validateParams, type ParamValue } from '../lib/validation';

const MODELS: { key: ModelKey; label: string }[] = [
  { key: 'linear', label: 'Logistic / Ridge' }, { key: 'random_forest', label: 'Random Forest' },
  { key: 'xgboost', label: 'XGBoost' }, { key: 'lightgbm', label: 'LightGBM' },
];

function defaults(catalogue: GeneratorCatalogue, key: GeneratorKey): Record<string, ParamValue> {
  const spec = catalogue.generators.find((g) => g.key === key);
  return Object.fromEntries(Object.entries(spec?.params ?? {}).map(([name, p]) => [name, p.default]));
}

function ParamInput({ name, spec, value, onChange, error }: {
  name: string; spec: GeneratorParamSpec; value: ParamValue; onChange: (v: ParamValue) => void; error?: string;
}) {
  const id = `param-${name}`;
  const label = formatLabel(name);
  if (spec.type === 'bool') return <Checkbox id={id} label={label} checked={Boolean(value)} onChange={onChange} />;
  if (spec.type === 'choice') {
    return (
      <Field label={label} htmlFor={id}>
        <Select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>
          {spec.choices?.map((c) => <option key={c} value={c}>{c}</option>)}
        </Select>
      </Field>
    );
  }
  const hint = [spec.min !== undefined && `min ${spec.min}`, spec.max !== undefined && `max ${spec.max}`, spec.multiple_of && `multiple of ${spec.multiple_of}`].filter(Boolean).join(' · ');
  return (
    <Field label={label} htmlFor={id} error={error} hint={hint || undefined}>
      <Input id={id} type="number" value={Number.isNaN(value as number) ? '' : String(value)} min={spec.min} max={spec.max}
        step={spec.type === 'int' ? spec.multiple_of ?? 1 : 'any'} onChange={(e) => onChange(e.target.value === '' ? Number.NaN : Number(e.target.value))} />
    </Field>
  );
}

function Comparison({ data, onClose }: { data: VersionComparison; onClose: () => void }) {
  const verdictTone = (v: string) => (v === 'improved' ? 'var(--status-good)' : v === 'regressed' ? 'var(--status-critical)' : 'var(--text-muted)');
  const rows = [...data.metrics, ...data.features];
  return (
    <Card title={`Version ${data.version} vs version ${data.other_version}`} description={data.note}
      actions={<Button size="sm" variant="ghost" icon={X} aria-label="Close comparison" onClick={onClose} />}>
      <div className="mb-4 grid gap-4 md:grid-cols-2">
        <div>
          <p className="text-xs font-medium text-[var(--text-secondary)]">Confirmed improvements</p>
          {data.confirmed_improvements.length ? <ul className="mt-1 list-disc pl-5 text-sm">{data.confirmed_improvements.map((i) => <li key={i}>{i}</li>)}</ul>
            : <p className="mt-1 text-sm text-[var(--text-muted)]">None.</p>}
        </div>
        <div>
          <p className="text-xs font-medium text-[var(--text-secondary)]">Regressions</p>
          {data.regressions.length ? <ul className="mt-1 list-disc pl-5 text-sm">{data.regressions.map((i) => <li key={i}>{i}</li>)}</ul>
            : <p className="mt-1 text-sm text-[var(--text-muted)]">None.</p>}
        </div>
      </div>
      <Table>
        <thead><tr><th>Metric</th><th className="text-right">v{data.other_version}</th><th className="text-right">v{data.version}</th><th className="text-right">Δ</th><th>Verdict</th></tr></thead>
        <tbody>{rows.map((m) => (
          <tr key={m.metric}>
            <td>{m.metric}</td><td className="text-right tabular">{fmt(m.before)}</td><td className="text-right tabular">{fmt(m.after)}</td>
            <td className="text-right tabular">{m.delta !== null && m.delta > 0 ? '+' : ''}{fmt(m.delta)}</td>
            <td><span className="inline-flex items-center gap-1.5 text-xs font-medium capitalize"><span className="size-2 rounded-full" style={{ background: verdictTone(m.verdict) }} aria-hidden />{m.verdict}</span></td>
          </tr>
        ))}</tbody>
      </Table>
    </Card>
  );
}

export function GeneratorPage() {
  const toast = useToast();
  const catalogue = useAsync(() => api.generators(), []);
  const datasets = useAsync(() => api.datasets('real'), []);
  const jobs = useAsync(() => api.generationJobs(), []);
  const eligible = (datasets.data ?? []).filter((d) => d.source !== 'split');

  const [realChoice, setRealId] = useState('');
  const [generator, setGenerator] = useState<GeneratorKey>('gaussian_copula');
  const [params, setParams] = useState<Record<string, ParamValue>>({});
  const [numRows, setNumRows] = useState('');
  const [holdout, setHoldout] = useState(0.2);
  const [target, setTarget] = useState('');
  const [subgroup, setSubgroup] = useState('');
  const [models, setModels] = useState<ModelKey[]>(['linear', 'random_forest']);
  const [seed, setSeed] = useState(42);
  const [autoEvaluate, setAutoEvaluate] = useState(true);
  const [parent, setParent] = useState<GenerationJob | null>(null);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [submitting, setSubmitting] = useState(false);
  const [suggestions, setSuggestions] = useState<{ job: GenerationJob; items: GenerationSuggestion[]; note: string } | null>(null);
  const [comparison, setComparison] = useState<VersionComparison | null>(null);

  // Default to the first eligible dataset without an effect; an explicit choice wins.
  const realId = realChoice || eligible[0]?.id || '';
  const columns = useAsync(() => api.preview(realId, 1).then((p) => p.columns), [realId], Boolean(realId));
  const spec = catalogue.data?.generators.find((g) => g.key === generator);


  const active = jobs.data?.some((j) => j.status === 'pending' || j.status === 'running') ?? false;
  usePolling(async () => {
    try {
      jobs.setData(await api.generationJobs());
    } catch {
      /* next tick retries */
    }
  }, active, 2000);

  const lineages = useMemo(() => {
    const groups = new Map<string, GenerationJob[]>();
    for (const job of jobs.data ?? []) groups.set(job.lineage_id, [...(groups.get(job.lineage_id) ?? []), job]);
    return [...groups.values()].map((list) => list.sort((a, b) => b.version - a.version));
  }, [jobs.data]);
  const datasetName = (id: string) => datasets.data?.find((d) => d.id === id)?.name ?? 'Deleted dataset';

  const startVersion = (job: GenerationJob, suggestion?: GenerationSuggestion) => {
    setParent(job);
    setRealId(job.real_dataset_id);
    setGenerator(suggestion?.generator ?? job.generator);
    setParams({ ...(catalogue.data ? defaults(catalogue.data, suggestion?.generator ?? job.generator) : {}), ...(suggestion?.params ?? job.params.params) });
    setTarget(job.params.target_column ?? '');
    setSubgroup(job.params.subgroup_column ?? '');
    setModels(job.params.models ?? ['linear', 'random_forest']);
    setNumRows(job.params.num_rows ? String(job.params.num_rows) : '');
    setSeed(job.params.random_state ?? 42);
    setHoldout(job.params.holdout_fraction ?? 0.2);
    setSuggestions(null);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const showSuggestions = async (job: GenerationJob) => {
    try {
      const result = await api.suggestions(job.id);
      setSuggestions({ job, items: result.suggestions, note: result.note });
    } catch (err) {
      toast.push('error', 'Could not load suggestions', (err as Error).message);
    }
  };
  const compare = async (job: GenerationJob) => {
    try {
      setComparison(await api.compareJobs(job.id));
    } catch (err) {
      toast.push('error', 'Comparison unavailable', (err as Error).message);
    }
  };

  const submit = async () => {
    const found: Record<string, string> = spec ? validateParams(spec.params, params) : {};
    if (!realId) found.real = 'Select a real dataset.';
    const rows = numRows ? Number(numRows) : null;
    if (rows !== null && (!Number.isInteger(rows) || rows < 10 || rows > (catalogue.data?.limits.max_rows ?? Infinity))) {
      found.numRows = `Enter a whole number between 10 and ${int(catalogue.data?.limits.max_rows)}.`;
    }
    if (autoEvaluate && target && models.length === 0) found.models = 'Select at least one model.';
    if (target && target === subgroup) found.subgroup = 'The subgroup must differ from the target.';
    setErrors(found);
    if (Object.keys(found).length) return;
    const body: GenerationRequest = {
      real_dataset_id: realId, generator, params: { ...defaults(catalogue.data!, generator), ...params }, num_rows: rows, holdout_fraction: holdout, target_column: target || null,
      subgroup_column: subgroup || null, models, random_state: seed, parent_job_id: parent?.id ?? null, auto_evaluate: autoEvaluate,
    };
    setSubmitting(true);
    try {
      const job = await api.createGenerationJob(body);
      toast.push('success', `Generation v${job.version} started`, 'Training runs in the background; this page updates automatically.');
      setParent(null);
      await jobs.reload();
    } catch (err) {
      toast.push('error', 'Could not start generation', (err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const header = <PageHeader title="Synthetic data generator" description="Train an SDV generator on a training split of your real data, evaluate it against an isolated holdout, and iterate on versions." />;
  if (catalogue.loading || datasets.loading) return <>{header}<Spinner /></>;
  if (catalogue.error) return <>{header}<ErrorState message={catalogue.error.message} onRetry={catalogue.reload} /></>;
  if (datasets.error) return <>{header}<ErrorState message={datasets.error.message} onRetry={datasets.reload} /></>;
  const cat = catalogue.data!;

  return (
    <>
      {header}
      <div className="space-y-4">
        {!cat.available && (
          <Callout tone="warning" title="SDV is not installed on the server">{cat.install_hint ?? 'Install the generation requirements to enable this page.'}</Callout>
        )}
        {!eligible.length ? (
          <EmptyState icon={Wand2} title="No real dataset" description="Upload a real dataset (or load the sample data) to train a generator."
            action={<LinkButton to="/datasets" variant="primary">Go to datasets</LinkButton>} />
        ) : (
          <Card title={parent ? `New version of v${parent.version} (${parent.generator})` : 'New generation'}
            description={parent ? 'Reuses the same train/holdout split as the parent, so the versions are directly comparable.' : `SDV ${cat.sdv_version ?? '—'} · up to ${int(cat.limits.max_rows)} rows, ${cat.limits.max_epochs} epochs`}
            actions={parent && <Button size="sm" variant="ghost" icon={X} onClick={() => setParent(null)}>Cancel version</Button>}>
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="space-y-4">
                <Field label="Real dataset" htmlFor="gen-real" error={errors.real}>
                  <Select id="gen-real" value={realId} disabled={Boolean(parent)} onChange={(e) => { setRealId(e.target.value); setTarget(''); setSubgroup(''); }}>
                    {eligible.map((d) => <option key={d.id} value={d.id}>{d.name} · {int(d.n_rows)} rows</option>)}
                  </Select>
                </Field>
                <Field label="Generator" htmlFor="gen-type" hint={spec?.description}>
                  <Select id="gen-type" value={generator} onChange={(e) => { const key = e.target.value as GeneratorKey; setGenerator(key); setParams(defaults(cat, key)); }}>
                    {cat.generators.map((g) => <option key={g.key} value={g.key}>{g.label} · {g.kind}</option>)}
                  </Select>
                </Field>
                {spec && (
                  <div className="grid gap-4 sm:grid-cols-2">
                    {Object.entries(spec.params).map(([name, p]) => (
                      <ParamInput key={name} name={name} spec={p} value={params[name] ?? p.default} error={errors[name]}
                        onChange={(v) => setParams((all) => ({ ...all, [name]: v }))} />
                    ))}
                  </div>
                )}
              </div>
              <div className="space-y-4">
                <div className="grid gap-4 sm:grid-cols-2">
                  <Field label="Rows to generate" htmlFor="gen-rows" error={errors.numRows} hint="Default: same as the training split.">
                    <Input id="gen-rows" type="number" min={10} value={numRows} onChange={(e) => setNumRows(e.target.value)} placeholder="auto" />
                  </Field>
                  <Field label="Holdout fraction" htmlFor="gen-holdout" hint="Real rows the generator never sees.">
                    <Input id="gen-holdout" type="number" min={0.1} max={0.5} step={0.05} value={holdout} disabled={Boolean(parent)}
                      onChange={(e) => setHoldout(Math.min(0.5, Math.max(0.1, Number(e.target.value) || 0.2)))} />
                  </Field>
                  <Field label="Target column (evaluation)" htmlFor="gen-target">
                    <Select id="gen-target" value={target} onChange={(e) => setTarget(e.target.value)} disabled={!columns.data}>
                      <option value="">None</option>
                      {columns.data?.map((c) => <option key={c} value={c}>{c}</option>)}
                    </Select>
                  </Field>
                  <Field label="Subgroup column (evaluation)" htmlFor="gen-subgroup" error={errors.subgroup}>
                    <Select id="gen-subgroup" value={subgroup} onChange={(e) => setSubgroup(e.target.value)} disabled={!columns.data}>
                      <option value="">None</option>
                      {columns.data?.filter((c) => c !== target).map((c) => <option key={c} value={c}>{c}</option>)}
                    </Select>
                  </Field>
                  <Field label="Random seed" htmlFor="gen-seed">
                    <Input id="gen-seed" type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
                  </Field>
                </div>
                <Field label="Evaluation models" error={errors.models}>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {MODELS.map((m) => <Checkbox key={m.key} label={m.label} checked={models.includes(m.key)}
                      onChange={(v) => setModels((all) => (v ? [...all, m.key] : all.filter((k) => k !== m.key)))} />)}
                  </div>
                </Field>
                <Checkbox label="Evaluate automatically" description="Run a full analysis against the isolated holdout when generation finishes."
                  checked={autoEvaluate} onChange={setAutoEvaluate} />
              </div>
            </div>
            <div className="mt-6 flex justify-end">
              <Button variant="primary" icon={Play} loading={submitting} disabled={!cat.available} onClick={submit}>
                {parent ? `Generate v${parent.version + 1}` : 'Generate'}
              </Button>
            </div>
          </Card>
        )}

        {suggestions && (
          <Card title={`Suggestions for v${suggestions.job.version}`} description={suggestions.note}
            actions={<Button size="sm" variant="ghost" icon={X} aria-label="Close suggestions" onClick={() => setSuggestions(null)} />}>
            {suggestions.items.length ? (
              <ul className="divide-y divide-[var(--border)]">
                {suggestions.items.map((s, i) => (
                  <li key={`${s.generator}-${i}`} className="flex flex-wrap items-start justify-between gap-3 py-3 first:pt-0 last:pb-0">
                    <div className="max-w-2xl">
                      <p className="text-sm font-medium">{s.label}</p>
                      <p className="mt-0.5 text-sm text-[var(--text-secondary)]">{s.rationale}</p>
                      <p className="mt-1 flex flex-wrap gap-1">{Object.entries(s.params).map(([k, v]) => <Tag key={k}>{k} = {String(v)}</Tag>)}</p>
                    </div>
                    <Button size="sm" icon={ArrowRight} onClick={() => startVersion(suggestions.job, s)}>Use for next version</Button>
                  </li>
                ))}
              </ul>
            ) : <p className="text-sm text-[var(--text-secondary)]">No adjustments suggested: the evaluation found no material gaps.</p>}
          </Card>
        )}
        {comparison && <Comparison data={comparison} onClose={() => setComparison(null)} />}

        <Card title="Generation history" bodyClassName="p-0">
          {jobs.loading && !jobs.data ? <Spinner /> : jobs.error ? <div className="p-4"><ErrorState message={jobs.error.message} onRetry={jobs.reload} /></div>
            : !lineages.length ? <p className="p-4 text-sm text-[var(--text-secondary)]">No generation jobs yet.</p> : (
              <div className="divide-y divide-[var(--border)]">
                {lineages.map((list) => (
                  <div key={list[0].lineage_id}>
                    <p className="flex items-center gap-1.5 bg-[var(--surface-2)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)]">
                      <GitBranch className="size-3.5" aria-hidden /> {datasetName(list[0].real_dataset_id)} · {list.length} version{list.length === 1 ? '' : 's'}
                    </p>
                    <Table>
                      <thead><tr><th>Version</th><th>Generator</th><th>Status</th><th>Duration</th><th>Created</th><th /></tr></thead>
                      <tbody>
                        {list.map((job) => (
                          <tr key={job.id}>
                            <td className="font-medium">v{job.version}</td>
                            <td><Tag>{job.generator}</Tag></td>
                            <td className="min-w-[10rem]">
                              {job.status === 'running' || job.status === 'pending' ? <ProgressBar value={job.progress} label={job.stage} />
                                : job.status === 'failed' ? <div><StatusPill status="failed" /><p className="mt-0.5 max-w-[18rem] truncate text-xs text-[var(--text-muted)]" title={job.error ?? ''}>{job.error}</p></div>
                                  : <StatusPill status={job.status} />}
                            </td>
                            <td className="tabular">{job.duration_seconds !== null ? `${fmt(job.duration_seconds, 1)} s` : '—'}</td>
                            <td className="whitespace-nowrap text-[var(--text-secondary)]">{dateTime(job.created_at)}</td>
                            <td>
                              <div className="flex flex-wrap justify-end gap-1">
                                {job.analysis_id && <LinkButton size="sm" variant="ghost" to={`/readiness?analysis=${job.analysis_id}`}>Evaluation</LinkButton>}
                                {job.output_dataset_id && <LinkButton size="sm" variant="ghost" to={`/profiling?dataset=${job.output_dataset_id}`}>Output</LinkButton>}
                                {job.status === 'completed' && job.analysis_id && <Button size="sm" variant="ghost" icon={Lightbulb} onClick={() => showSuggestions(job)}>Suggest</Button>}
                                {job.status === 'completed' && job.parent_job_id && job.analysis_id && <Button size="sm" variant="ghost" icon={GitCompare} onClick={() => compare(job)}>Compare</Button>}
                                {job.status === 'completed' && <Button size="sm" variant="ghost" icon={GitBranch} disabled={!cat.available} onClick={() => startVersion(job)}>New version</Button>}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </Table>
                  </div>
                ))}
              </div>
            )}
        </Card>
      </div>
    </>
  );
}

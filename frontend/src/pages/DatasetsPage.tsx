import clsx from 'clsx';
import { Database, Download, FileUp, FlaskConical, ScanSearch, Trash2, UploadCloud } from 'lucide-react';
import { useRef, useState, type DragEvent } from 'react';
import { api, downloadFile, uploadDataset, urls, ApiError } from '../api/client';
import type { Dataset, DatasetRole } from '../api/types';
import { ConfirmDialog, useToast } from '../components/ui/feedback';
import {
  Button, Card, EmptyState, ErrorState, Input, LinkButton, PageHeader, ProgressBar, Spinner, Table, Tag, WarningList,
} from '../components/ui/primitives';
import { bytes, dateTime, int, plural } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { validateFile } from '../lib/validation';

const MAX_MB_FALLBACK = 50;

function UploadZone({ role, maxMb, onUploaded }: { role: DatasetRole; maxMb: number; onUploaded: () => void }) {
  const toast = useToast();
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);

  const choose = (selected: File | undefined) => {
    setWarnings([]);
    if (!selected) return;
    const problem = validateFile(selected, maxMb);
    setError(problem);
    setFile(problem ? null : selected);
    if (!problem && !name) setName(selected.name.replace(/\.csv$/i, ''));
  };

  const submit = async () => {
    if (!file) {
      setError('Choose a CSV file first.');
      return;
    }
    setProgress(0);
    setError(null);
    try {
      const result = await uploadDataset(file, role, name.trim() || undefined, setProgress);
      setWarnings(result.warnings);
      toast.push('success', `${role === 'real' ? 'Real' : 'Synthetic'} dataset uploaded`,
        `${result.dataset.name}: ${int(result.dataset.n_rows)} rows × ${result.dataset.n_columns} columns`);
      setFile(null);
      setName('');
      if (input.current) input.current.value = '';
      onUploaded();
    } catch (err) {
      const message = err instanceof ApiError ? err.message : 'Upload failed.';
      setError(message);
      toast.push('error', 'Upload failed', message);
    } finally {
      setProgress(null);
    }
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    choose(event.dataTransfer.files[0]);
  };

  const title = role === 'real' ? 'Real dataset' : 'Synthetic dataset';
  const id = `file-${role}`;
  return (
    <Card title={title} description={role === 'real' ? 'The reference data the synthetic data should represent.' : 'Generated data to evaluate against the real data.'}>
      <div onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}
        className={clsx('flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-8 text-center transition-colors',
          dragging ? 'border-[var(--accent)] bg-[var(--accent-soft)]' : 'border-[var(--border-strong)] hover:border-[var(--accent)]')}>
        <span className="grid size-11 place-items-center rounded-full bg-[var(--accent-soft)]">
          <UploadCloud className="size-5 text-[var(--accent-text)]" aria-hidden strokeWidth={1.75} />
        </span>
        <p className="mt-3 text-sm">
          <label htmlFor={id} className="cursor-pointer font-medium text-[var(--accent-text)] underline underline-offset-2">Choose a CSV file</label> or drag it here
        </p>
        <p className="mt-0.5 text-xs text-[var(--text-muted)]">Comma, semicolon, tab or pipe delimited · up to {maxMb} MB</p>
        <input id={id} ref={input} type="file" accept=".csv,text/csv" className="sr-only" data-testid={`file-input-${role}`}
          onChange={(e) => choose(e.target.files?.[0])} />
        {file && <p className="mt-3 text-sm font-medium" data-testid={`selected-${role}`}>{file.name} · {bytes(file.size)}</p>}
      </div>
      <div className="mt-3 flex gap-2">
        <Input aria-label={`${title} name`} placeholder="Display name (optional)" value={name} onChange={(e) => setName(e.target.value)} maxLength={120} />
        <Button variant="primary" icon={FileUp} onClick={submit} loading={progress !== null} disabled={!file}>Upload</Button>
      </div>
      {progress !== null && <div className="mt-3"><ProgressBar value={progress * 100} label={progress < 1 ? `Uploading… ${Math.round(progress * 100)}%` : 'Validating and profiling…'} /></div>}
      {error && <p className="mt-2 text-sm text-red-600 dark:text-red-400" role="alert">{error}</p>}
      {warnings.length > 0 && <div className="mt-3"><WarningList title="Upload notes" warnings={warnings} /></div>}
    </Card>
  );
}

export function DatasetsPage() {
  const toast = useToast();
  const datasets = useAsync(() => api.datasets(), []);
  const settings = useAsync(() => api.settings(), []);
  const [pendingDelete, setPendingDelete] = useState<{ dataset: Dataset; impact?: { derived_datasets: number; analyses: number } } | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const maxMb = settings.data?.limits.max_upload_mb ?? MAX_MB_FALLBACK;

  const askDelete = async (dataset: Dataset) => {
    setPendingDelete({ dataset });
    try {
      setPendingDelete({ dataset, impact: await api.deletionImpact(dataset.id) });
    } catch {
      /* impact is informational; the dialog still works */
    }
  };

  const confirmDelete = async () => {
    if (!pendingDelete) return;
    setDeleting(true);
    try {
      const result = await api.deleteDataset(pendingDelete.dataset.id);
      toast.push('success', 'Dataset deleted', `${result.deleted_dataset_ids.length} dataset(s) and ${result.deleted_analysis_ids.length} analysis(es) removed.`);
      setPendingDelete(null);
      await datasets.reload();
    } catch (err) {
      toast.push('error', 'Delete failed', (err as Error).message);
    } finally {
      setDeleting(false);
    }
  };

  const loadSamples = async () => {
    setLoadingSamples(true);
    try {
      const loaded = await api.loadSamples();
      toast.push('success', 'Sample data loaded', `${loaded.length} clearly labelled sample datasets are available.`);
      await datasets.reload();
    } catch (err) {
      toast.push('error', 'Could not load sample data', (err as Error).message);
    } finally {
      setLoadingSamples(false);
    }
  };

  return (
    <>
      <PageHeader title="Datasets" description="Upload real and synthetic CSV files separately. Files are validated, normalised and profiled on upload; they are never executed."
        actions={<>
          <Button icon={FlaskConical} onClick={loadSamples} loading={loadingSamples}>Load sample data</Button>
          <LinkButton to="/analyses/new" variant="primary">New analysis</LinkButton>
        </>} />
      <div className="grid gap-4 md:grid-cols-2">
        <UploadZone role="real" maxMb={maxMb} onUploaded={datasets.reload} />
        <UploadZone role="synthetic" maxMb={maxMb} onUploaded={datasets.reload} />
      </div>

      <div className="mt-6">
        <Card title="All datasets" description="Sample datasets are synthetic, generated by scripts/generate_samples.py (CC0)." bodyClassName="p-0">
          {datasets.loading && !datasets.data ? <Spinner /> : datasets.error ? <div className="p-4"><ErrorState message={datasets.error.message} onRetry={datasets.reload} /></div>
            : !datasets.data?.length ? (
              <div className="p-4"><EmptyState icon={Database} title="No datasets yet" description="Upload a real and a synthetic CSV, or load the sample data to explore Chasm." /></div>
            ) : (
              <Table>
                <thead><tr><th>Name</th><th>Role</th><th>Source</th><th className="text-right">Rows</th><th className="text-right">Columns</th><th className="text-right">Size</th><th>Added</th><th /></tr></thead>
                <tbody>
                  {datasets.data.map((d) => (
                    <tr key={d.id}>
                      <td className="max-w-[18rem]">
                        <p className="truncate font-medium" title={d.name}>{d.name}</p>
                        {d.description && <p className="truncate text-xs text-[var(--text-muted)]" title={d.description}>{d.description}</p>}
                      </td>
                      <td><Tag>{d.role}</Tag></td>
                      <td><Tag tone="outline">{d.source}</Tag></td>
                      <td className="text-right tabular">{int(d.n_rows)}</td>
                      <td className="text-right tabular">{d.n_columns}</td>
                      <td className="text-right tabular">{bytes(d.size_bytes)}</td>
                      <td className="whitespace-nowrap text-[var(--text-secondary)]">{dateTime(d.created_at)}</td>
                      <td>
                        <div className="flex justify-end gap-1">
                          <LinkButton to={`/profiling?dataset=${d.id}`} size="sm" variant="ghost" icon={ScanSearch} aria-label={`Profile ${d.name}`}>Profile</LinkButton>
                          <Button size="sm" variant="ghost" icon={Download} aria-label={`Download ${d.name}`}
                            onClick={() => downloadFile(urls.datasetDownload(d.id), `${d.name}.csv`).catch((err: Error) => toast.push('error', 'Download failed', err.message))} />
                          <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${d.name}`} onClick={() => void askDelete(d)} />
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
        </Card>
      </div>

      <ConfirmDialog open={Boolean(pendingDelete)} danger busy={deleting} confirmLabel="Delete" title="Delete dataset?"
        onCancel={() => setPendingDelete(null)} onConfirm={confirmDelete}
        description={pendingDelete && (
          <>
            <p><strong>{pendingDelete.dataset.name}</strong> and its stored file will be permanently deleted.</p>
            {pendingDelete.impact && (pendingDelete.impact.analyses > 0 || pendingDelete.impact.derived_datasets > 0) && (
              <p className="mt-2">This also deletes {[
                pendingDelete.impact.derived_datasets > 0 && plural(pendingDelete.impact.derived_datasets, 'derived dataset', 'derived datasets'),
                pendingDelete.impact.analyses > 0 && plural(pendingDelete.impact.analyses, 'analysis', 'analyses'),
              ].filter(Boolean).join(' and ')} that depend on it.</p>
            )}
          </>
        )} />
    </>
  );
}

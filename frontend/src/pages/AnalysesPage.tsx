import { ListChecks, Plus, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api } from '../api/client';
import type { AnalysisSummary } from '../api/types';
import { Meter } from '../components/charts/charts';
import { ConfirmDialog, useToast } from '../components/ui/feedback';
import {
  Button, Card, EmptyState, ErrorState, LinkButton, PageHeader, ProgressBar, RiskBadge, Spinner, StatusPill, Table,
} from '../components/ui/primitives';
import { dateTime, int } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { usePolling } from '../lib/usePolling';

export function AnalysesPage() {
  const toast = useToast();
  const [params] = useSearchParams();
  const highlight = params.get('highlight');
  const list = useAsync(() => api.analyses(), []);
  const [pending, setPending] = useState<AnalysisSummary | null>(null);
  const [busy, setBusy] = useState(false);
  const active = list.data?.some((a) => a.status === 'pending' || a.status === 'running') ?? false;
  usePolling(async () => {
    try {
      list.setData(await api.analyses());
    } catch {
      /* transient polling error; the next tick retries and list.error stays from the last full load */
    }
  }, active);

  const remove = async () => {
    if (!pending) return;
    setBusy(true);
    try {
      await api.deleteAnalysis(pending.id);
      toast.push('success', 'Analysis deleted');
      setPending(null);
      await list.reload();
    } catch (err) {
      toast.push('error', 'Delete failed', (err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader title="Analyses" description="Every evaluation run, newest first. Running analyses update live."
        actions={<LinkButton to="/analyses/new" variant="primary" icon={Plus}>New analysis</LinkButton>} />
      <Card bodyClassName="p-0">
        {list.loading && !list.data ? <Spinner /> : list.error ? <div className="p-4"><ErrorState message={list.error.message} onRetry={list.reload} /></div>
          : !list.data?.length ? (
            <div className="p-4"><EmptyState icon={ListChecks} title="No analyses yet" description="Configure an analysis to compare a real and a synthetic dataset."
              action={<LinkButton to="/analyses/new" variant="primary" icon={Plus}>New analysis</LinkButton>} /></div>
          ) : (
            <Table>
              <thead><tr><th>Name</th><th>Status</th><th>Fidelity</th><th>Coverage</th><th>ML utility</th><th>Privacy</th><th className="text-right">Coverage gaps</th><th>Created</th><th /></tr></thead>
              <tbody>
                {list.data.map((a) => (
                  <tr key={a.id} className={a.id === highlight ? 'bg-[var(--surface-2)]' : undefined}>
                    <td className="max-w-[16rem]"><p className="truncate font-medium" title={a.name}>{a.name}</p></td>
                    <td className="min-w-[9rem]">
                      {a.status === 'running' || a.status === 'pending'
                        ? <ProgressBar value={a.progress} label={a.stage} />
                        : a.status === 'failed'
                          ? <div><StatusPill status="failed" /><p className="mt-0.5 max-w-[16rem] truncate text-xs text-[var(--text-muted)]" title={a.error ?? ''}>{a.error}</p></div>
                          : <StatusPill status={a.status} />}
                    </td>
                    <td><Meter value={a.fidelity_score} label="Fidelity" /></td>
                    <td><Meter value={a.coverage_score} label="Coverage" /></td>
                    <td><Meter value={a.utility_score} label="ML utility" /></td>
                    <td><RiskBadge level={a.privacy_risk} /></td>
                    <td className="text-right tabular">{int(a.gap_count)}</td>
                    <td className="whitespace-nowrap text-[var(--text-secondary)]">{dateTime(a.created_at)}</td>
                    <td>
                      <div className="flex justify-end gap-1">
                        {a.status === 'completed' && <LinkButton size="sm" variant="ghost" to={`/readiness?analysis=${a.id}`}>Results</LinkButton>}
                        {a.status === 'completed' && <LinkButton size="sm" variant="ghost" to={`/reports?analysis=${a.id}`}>Report</LinkButton>}
                        <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${a.name}`}
                          disabled={a.status === 'running' || a.status === 'pending'} onClick={() => setPending(a)} />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </Table>
          )}
      </Card>
      <ConfirmDialog open={Boolean(pending)} danger busy={busy} confirmLabel="Delete" title="Delete analysis?"
        description={<p>The results and explanations of <strong>{pending?.name}</strong> will be deleted. The datasets are kept.</p>}
        onCancel={() => setPending(null)} onConfirm={remove} />
    </>
  );
}

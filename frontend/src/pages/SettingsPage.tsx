import { CheckCircle2, Moon, PlugZap, Sun, XCircle } from 'lucide-react';
import { useState } from 'react';
import { api, urls } from '../api/client';
import { Button, Card, ErrorState, KeyValue, PageHeader, Spinner } from '../components/ui/primitives';
import { useTheme } from '../lib/theme';
import { int, label } from '../lib/format';
import { useAsync } from '../lib/useAsync';

const LIMIT_LABELS: Record<string, string> = {
  max_upload_mb: 'Maximum upload size (MB)', max_rows: 'Maximum rows per dataset', max_columns: 'Maximum columns per dataset',
  ml_max_rows: 'ML training rows (sampled above this)', privacy_max_rows: 'Privacy evaluation rows (sampled above this)',
  coverage_max_rows: 'Coverage clustering rows (sampled above this)', analysis_workers: 'Parallel background jobs',
  generation_max_rows: 'Maximum generated rows', generation_max_epochs: 'Maximum training epochs',
};

export function SettingsPage() {
  const settings = useAsync(() => api.settings(), []);
  const { theme, setTheme } = useTheme();
  const [test, setTest] = useState<{ ok: boolean; text: string } | null>(null);
  const [testing, setTesting] = useState(false);

  const runTest = async () => {
    setTesting(true);
    setTest(null);
    try {
      const result = await api.testLlm();
      setTest(result.ok
        ? { ok: true, text: `Connected to ${result.model}${result.latency_ms !== undefined ? ` in ${result.latency_ms} ms` : ''}.` }
        : { ok: false, text: result.message ?? 'The connection test failed.' });
    } catch (err) {
      setTest({ ok: false, text: (err as Error).message });
    } finally {
      setTesting(false);
    }
  };

  return (
    <>
      <PageHeader title="Settings" description="Server configuration is read from environment variables (see .env.example); secrets are never sent to the browser." />
      {settings.loading ? <Spinner /> : settings.error ? <ErrorState message={settings.error.message} onRetry={settings.reload} /> : settings.data && (
        <div className="grid gap-4 xl:grid-cols-2">
          <Card title="Appearance">
            <div className="flex gap-2" role="radiogroup" aria-label="Theme">
              {(['light', 'dark'] as const).map((t) => (
                <Button key={t} role="radio" aria-checked={theme === t} variant={theme === t ? 'primary' : 'secondary'}
                  icon={t === 'light' ? Sun : Moon} onClick={() => setTheme(t)}>{label(t)}</Button>
              ))}
            </div>
          </Card>
          <Card title="AI explanations (Gemini)">
            <KeyValue items={[
              { label: 'API key', value: settings.data.llm.configured ? 'Configured' : 'Not configured' },
              { label: 'Model', value: settings.data.llm.model },
              { label: 'Timeout', value: `${settings.data.llm.timeout_seconds} s` },
            ]} />
            <p className="mt-3 text-xs text-[var(--text-muted)]">{settings.data.llm.data_sent} Set CHASM_GEMINI_API_KEY on the server to enable; without it Chasm uses deterministic explanations.</p>
            <div className="mt-3 flex flex-wrap items-center gap-3">
              <Button icon={PlugZap} loading={testing} disabled={!settings.data.llm.configured} onClick={runTest}>Test connection</Button>
              {test && (
                <span className="inline-flex items-center gap-1.5 text-sm" role="status">
                  {test.ok ? <CheckCircle2 className="size-4" style={{ color: 'var(--status-good)' }} aria-hidden /> : <XCircle className="size-4" style={{ color: 'var(--status-critical)' }} aria-hidden />}
                  {test.text}
                </span>
              )}
            </div>
          </Card>
          <Card title="Limits">
            <KeyValue items={Object.entries(settings.data.limits).map(([k, v]) => ({ label: LIMIT_LABELS[k] ?? label(k), value: int(v) }))} />
          </Card>
          <Card title="System">
            <KeyValue items={[
              { label: 'Chasm version', value: settings.data.version },
              { label: 'Database', value: settings.data.storage.database },
              { label: 'SDV (generation)', value: settings.data.generation.sdv_available ? settings.data.generation.sdv_version ?? 'installed' : 'not installed' },
            ]} />
            <p className="mt-3 text-sm"><a className="underline" href={urls.docs} target="_blank" rel="noreferrer">Interactive API documentation</a></p>
          </Card>
        </div>
      )}
    </>
  );
}

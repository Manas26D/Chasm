import { Bot, Calculator, RefreshCw, Sparkles } from 'lucide-react';
import { useState } from 'react';
import { api } from '../api/client';
import type { AnalysisDetail, Insights, Recommendation } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { useToast } from '../components/ui/feedback';
import { Button, Callout, Card, EmptyState, SeverityBadge, Tag } from '../components/ui/primitives';
import { dateTime } from '../lib/format';
import { useAsync } from '../lib/useAsync';

function RecommendationList({ items }: { items: Recommendation[] }) {
  if (!items.length) return <p className="text-sm text-[var(--text-secondary)]">No recommendations: no material issues were detected.</p>;
  return (
    <ul className="divide-y divide-[var(--border)]">
      {items.map((r) => (
        <li key={r.id} className="py-3 first:pt-0 last:pb-0">
          <div className="flex flex-wrap items-center gap-2">
            <SeverityBadge severity={r.severity} />
            <Tag>{r.module.replace('_', ' ')}</Tag>
            <p className="text-sm font-medium">{r.title}</p>
          </div>
          <p className="mt-1 text-sm text-[var(--text-secondary)]"><span className="font-medium text-[var(--text-primary)]">Evidence:</span> {r.evidence}</p>
          <p className="mt-0.5 text-sm text-[var(--text-secondary)]"><span className="font-medium text-[var(--text-primary)]">Action:</span> {r.action}</p>
        </li>
      ))}
    </ul>
  );
}

function InsightsBody({ insights }: { insights: Insights }) {
  const isLlm = insights.source === 'gemini';
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-secondary)]">
        <span className="inline-flex items-center gap-1 rounded-full border border-[var(--border)] px-2 py-0.5 font-medium text-[var(--text-primary)]">
          {isLlm ? <Bot className="size-3.5" aria-hidden /> : <Calculator className="size-3.5" aria-hidden />}
          {isLlm ? `Written by ${insights.model ?? 'Gemini'}` : 'Deterministic summary'}
        </span>
        <span>Generated {dateTime(insights.generated_at)}</span>
        {insights.validation && (
          <span>· {insights.validation.numbers_checked} numbers checked against computed results, {insights.validation.sentences_removed} unverifiable sentence{insights.validation.sentences_removed === 1 ? '' : 's'} removed</span>
        )}
      </div>
      {insights.fallback_reason && (
        <Callout tone="warning" title="AI explanation unavailable, showing the deterministic summary">{insights.fallback_reason}</Callout>
      )}
      <Card title="Executive summary">
        <p className="text-sm leading-relaxed whitespace-pre-line">{insights.executive_summary}</p>
      </Card>
      <div className="grid gap-4 xl:grid-cols-2">
        {insights.sections.map((s) => (
          <Card key={`${s.module}-${s.title}`} title={s.title}>
            <p className="text-sm leading-relaxed whitespace-pre-line text-[var(--text-secondary)]">{s.text}</p>
          </Card>
        ))}
      </div>
      {insights.recommendations.length > 0 && (
        <Card title={isLlm ? 'Suggested next steps' : 'Next steps'}>
          <ol className="list-decimal space-y-2 pl-5 text-sm">
            {insights.recommendations.map((r) => <li key={r.title}><span className="font-medium">{r.title}.</span> <span className="text-[var(--text-secondary)]">{r.text}</span></li>)}
          </ol>
        </Card>
      )}
    </div>
  );
}

function InsightsView({ analysis, reload }: { analysis: AnalysisDetail; reload: () => Promise<void> }) {
  const toast = useToast();
  const health = useAsync(() => api.health(), []);
  const [busy, setBusy] = useState<'llm' | 'plain' | null>(null);
  const configured = health.data?.gemini_configured ?? false;

  const generate = async (useLlm: boolean) => {
    setBusy(useLlm ? 'llm' : 'plain');
    try {
      const result = await api.generateInsights(analysis.id, useLlm);
      if (useLlm && result.source !== 'gemini') toast.push('info', 'Used the deterministic summary', result.fallback_reason ?? undefined);
      else toast.push('success', 'Explanation generated');
      await reload();
    } catch (err) {
      toast.push('error', 'Could not generate the explanation', (err as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="max-w-2xl text-sm text-[var(--text-secondary)]">
            <p>
              Explanations are written only from the computed results: aggregate metrics, never raw rows. Every number in an AI-written sentence
              is checked against those results, and sentences with numbers that cannot be verified are removed.
            </p>
            {!health.loading && !configured && (
              <p className="mt-1 text-xs text-[var(--text-muted)]">No Gemini API key is configured on the server (CHASM_GEMINI_API_KEY), so the deterministic summary is used.</p>
            )}
          </div>
          <div className="flex gap-2">
            <Button icon={RefreshCw} loading={busy === 'plain'} disabled={busy !== null} onClick={() => generate(false)}>Deterministic summary</Button>
            <Button variant="primary" icon={Sparkles} loading={busy === 'llm'} disabled={busy !== null || !configured} onClick={() => generate(true)}
              title={configured ? undefined : 'Configure a Gemini API key on the server to enable this.'}>
              Explain with Gemini
            </Button>
          </div>
        </div>
      </Card>
      {analysis.insights ? <InsightsBody insights={analysis.insights} /> : (
        <EmptyState icon={Sparkles} title="No explanation yet" description="Generate a plain-language explanation of this analysis." />
      )}
      <Card title="Evidence-based recommendations" description="Derived by rules from the metrics; independent of the AI explanation.">
        <RecommendationList items={analysis.results?.recommendations ?? []} />
      </Card>
    </div>
  );
}

export function InsightsPage() {
  return (
    <AnalysisResultsPage title="AI insights" description="A plain-language explanation of the evaluation, grounded in the computed results.">
      {(_, analysis, reload) => <InsightsView analysis={analysis} reload={reload} />}
    </AnalysisResultsPage>
  );
}

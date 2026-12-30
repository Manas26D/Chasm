import { useState } from 'react';
import type { ExperimentKey, ExperimentResult, MlResult, ModelResult } from '../api/types';
import { AnalysisResultsPage } from '../components/AnalysisResults';
import { ConfusionMatrix, ImportanceChart, ModelComparisonChart, RocChart } from '../components/charts/charts';
import { Callout, Card, KeyValue, Select, StatTile, Table, Tabs, Tag, WarningList } from '../components/ui/primitives';
import { fmt, int, score, share } from '../lib/format';

const EXPERIMENTS: { key: ExperimentKey; label: string; long: string }[] = [
  { key: 'trtr', label: 'TRTR', long: 'Train real → test real' },
  { key: 'tstr', label: 'TSTR', long: 'Train synthetic → test real' },
  { key: 'combined', label: 'Combined', long: 'Train real + synthetic → test real' },
];

function metricList(task: MlResult['task_type'], exp: ExperimentResult) {
  const m = exp.metrics ?? {};
  if (task === 'regression') {
    return [
      { label: 'RMSE', value: fmt(m.rmse) }, { label: 'MAE', value: fmt(m.mae) }, { label: 'R²', value: fmt(m.r2) },
    ];
  }
  const rows = [
    { label: 'Accuracy', value: fmt(m.accuracy) }, { label: 'Balanced accuracy', value: fmt(m.balanced_accuracy) },
    { label: 'Macro F1', value: fmt(m.f1_macro) }, { label: 'Weighted F1', value: fmt(m.f1_weighted) },
    { label: 'Macro precision', value: fmt(m.precision_macro) }, { label: 'Macro recall', value: fmt(m.recall_macro) },
    { label: 'ROC AUC', value: fmt(m.roc_auc) },
  ];
  if (m.positive_class !== undefined) {
    rows.push({ label: `Precision (${m.positive_class})`, value: fmt(m.precision) }, { label: `Recall (${m.positive_class})`, value: fmt(m.recall) },
      { label: `F1 (${m.positive_class})`, value: fmt(m.f1) });
  }
  return rows;
}

function normalise(items: { feature: string; value: number }[]) {
  const total = items.reduce((sum, d) => sum + Math.abs(d.value), 0) || 1;
  return items.map((d) => ({ feature: d.feature, value: Math.abs(d.value) / total })).sort((a, b) => b.value - a.value);
}

function ModelDetail({ ml, model }: { ml: MlResult; model: ModelResult }) {
  const [exp, setExp] = useState<ExperimentKey>('tstr');
  const current = model.experiments[exp];
  const trtr = model.experiments.trtr;
  const tstr = model.experiments.tstr;
  const curves = EXPERIMENTS.map((e) => ({ key: e.key, label: e.long, points: model.experiments[e.key]?.metrics?.roc_curve ?? [] }))
    .filter((c) => c.points.length > 0);
  const importance = (r?: ExperimentResult) => normalise((r?.feature_importance ?? []).map((d) => ({ feature: d.feature, value: d.importance ?? 0 })));
  const shap = (r?: ExperimentResult) => (r?.shap_importance ?? []).map((d) => ({ feature: d.feature, value: d.share ?? 0 }));
  const hasShap = (trtr?.shap_importance?.length ?? 0) > 0 && (tstr?.shap_importance?.length ?? 0) > 0;

  return (
    <div className="space-y-4">
      <Card title={`${model.name} · per-experiment results`} description={model.hyperparameters}>
        <Tabs value={exp} onChange={setExp} tabs={EXPERIMENTS.map((e) => ({ value: e.key, label: e.long }))} />
        {current?.status !== 'completed' ? <Callout>{current?.reason ?? 'Experiment not run.'}</Callout> : (
          <div className="grid gap-6 xl:grid-cols-2">
            <div className="space-y-3">
              <KeyValue items={[
                { label: 'Training rows', value: int(current.n_train) }, { label: 'Real test rows', value: int(current.n_test) },
                ...metricList(ml.task_type, current),
                ...(current.train_score ? [{ label: `Training ${current.train_score.metric}`, value: fmt(current.train_score.value) }] : []),
              ]} />
              <WarningList warnings={current.warnings} />
            </div>
            {current.metrics?.confusion_matrix ? (
              <div>
                <p className="mb-2 text-xs font-medium text-[var(--text-secondary)]">Confusion matrix (real test set)</p>
                <ConfusionMatrix labels={current.metrics.confusion_matrix.labels} matrix={current.metrics.confusion_matrix.matrix} />
                {current.metrics.confusion_matrix.truncated && <p className="mt-1 text-xs text-[var(--text-muted)]">Showing the most frequent classes only.</p>}
              </div>
            ) : current.metrics?.prediction_sample ? (
              <div>
                <p className="mb-2 text-xs font-medium text-[var(--text-secondary)]">Sample of predictions (real test set)</p>
                <Table>
                  <thead><tr><th className="text-right">Actual</th><th className="text-right">Predicted</th><th className="text-right">Error</th></tr></thead>
                  <tbody>{current.metrics.prediction_sample.slice(0, 10).map((p, i) => (
                    <tr key={i}><td className="text-right tabular">{fmt(p.actual)}</td><td className="text-right tabular">{fmt(p.predicted)}</td>
                      <td className="text-right tabular">{p.actual !== null && p.predicted !== null ? fmt(p.predicted - p.actual) : '—'}</td></tr>
                  ))}</tbody>
                </Table>
              </div>
            ) : null}
          </div>
        )}
      </Card>
      {curves.length > 0 && <Card title="ROC curves" description={`Positive class: ${ml.positive_class ?? '—'}`}><RocChart curves={curves} /></Card>}
      {trtr?.status === 'completed' && tstr?.status === 'completed' && importance(trtr).length > 0 && (
        <Card title="Feature importance" description="Native model importance, normalised to sum to 100%.">
          <ImportanceChart trtr={importance(trtr)} tstr={importance(tstr)} />
        </Card>
      )}
      {hasShap && (
        <Card title="SHAP importance" description="Mean |SHAP value| on the real test set, as a share of the total.">
          <ImportanceChart trtr={shap(trtr)} tstr={shap(tstr)} />
        </Card>
      )}
    </div>
  );
}

function MlView({ ml }: { ml: MlResult }) {
  const completed = ml.models.filter((m) => m.experiments.trtr?.status === 'completed');
  const [selected, setSelected] = useState(completed[0]?.model ?? ml.models[0]?.model);
  if (ml.status === 'skipped') return <Callout title="ML utility not evaluated">{ml.reason}</Callout>;
  const model = ml.models.find((m) => m.model === selected);
  const metric = ml.models[0]?.primary_metric ?? '';
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="ML utility score" value={score(ml.utility_score)} unit="/ 100" hint={ml.utility_definition} />
        <StatTile label="Task" value={<span className="capitalize">{ml.task_type}</span>} hint={`Target: ${ml.target}${ml.positive_class ? ` · positive class ${ml.positive_class}` : ''}`} />
        <StatTile label="Real train / test rows" value={`${int(ml.n_real_train)} / ${int(ml.n_real_test)}`} hint="Split before any preprocessing" />
        <StatTile label="Synthetic training rows" value={int(ml.n_synthetic_train)} hint={`${ml.features.length} features`} />
      </div>
      <WarningList warnings={ml.warnings} />
      <Card title="Model comparison" description={`Primary metric: ${metric}. Every experiment is evaluated on the same held-out real rows.`}>
        <ModelComparisonChart models={ml.models} metric={metric} />
        <Table className="mt-4">
          <thead><tr><th>Model</th>{EXPERIMENTS.map((e) => <th key={e.key} className="text-right">{e.label}</th>)}<th className="text-right">TSTR ÷ TRTR</th><th className="text-right">Combined ÷ TRTR</th></tr></thead>
          <tbody>{ml.models.map((m) => (
            <tr key={m.model}>
              <td className="font-medium">{m.name}</td>
              {EXPERIMENTS.map((e) => <td key={e.key} className="text-right tabular">{fmt(m.primary_values[e.key])}</td>)}
              <td className="text-right tabular">{share(m.tstr_relative)}</td>
              <td className="text-right tabular">{share(m.combined_relative)}</td>
            </tr>
          ))}</tbody>
        </Table>
        <p className="mt-2 text-xs text-[var(--text-muted)]">
          {ml.task_type === 'regression' ? 'Ratios use RMSE (TRTR ÷ TSTR), so below 100% means synthetic training does worse.' : 'Below 100% means the model trained on synthetic data does worse than one trained on real data.'}
        </p>
      </Card>
      <div className="flex items-center gap-2">
        <label htmlFor="model-picker" className="text-xs font-medium text-[var(--text-secondary)]">Model details</label>
        <Select id="model-picker" value={selected} onChange={(e) => setSelected(e.target.value as typeof selected)} className="w-56">
          {ml.models.map((m) => <option key={m.model} value={m.model}>{m.name}</option>)}
        </Select>
      </div>
      {model && <ModelDetail key={model.model} ml={ml} model={model} />}
      {ml.methodology && (
        <Card title="Methodology">
          <dl className="space-y-3 text-sm">{Object.entries(ml.methodology).map(([k, v]) => (
            <div key={k}><dt className="font-medium capitalize">{k.replace(/_/g, ' ')}</dt><dd className="text-[var(--text-secondary)]">{v}</dd></div>
          ))}</dl>
          <p className="mt-3 text-xs text-[var(--text-muted)]">Features used: {ml.features.map((f) => <Tag key={f}>{f}</Tag>)}</p>
        </Card>
      )}
    </div>
  );
}

export function MlUtilityPage() {
  return (
    <AnalysisResultsPage module="ml_utility" title="ML utility"
      description="Does a model trained on synthetic data perform like one trained on real data? Evaluated on real rows no model has seen.">
      {(results) => <MlView ml={results.ml_utility!} />}
    </AnalysisResultsPage>
  );
}

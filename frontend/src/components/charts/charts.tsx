import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { BoxStats, DistributionBin, ModelResult, Num } from '../../api/types';
import { fmt, share } from '../../lib/format';
import { useChartColors } from '../../lib/theme';
import { axisProps, ChartFrame, ChartTooltip } from './ChartFrame';

const BAR_RADIUS: [number, number, number, number] = [4, 4, 0, 0];
const HBAR_RADIUS: [number, number, number, number] = [0, 4, 4, 0];
// Whole percentages where possible, one decimal otherwise (Recharts picks ticks like 0.035).
const pctTick = (v: number) => `${Number((v * 100).toFixed(1))}%`;

// ---------------------------------------------------------------- Distribution histogram (real vs synthetic)
export function DistributionChart({ bins, height = 260 }: { bins: DistributionBin[]; height?: number }) {
  const c = useChartColors();
  const data = bins.map((b) => ({ ...b, range: `${fmt(b.start, 3)} – ${fmt(b.end, 3)}`, tick: fmt(b.start, 3) }));
  return (
    <ChartFrame height={height}
      legend={[{ label: 'Real', color: c.real }, { label: 'Synthetic', color: c.synthetic }]}
      table={{ columns: ['Bin', 'Real', 'Synthetic'], rows: data.map((d) => [d.range + (d.out_of_range ? ' (outside real range)' : ''), share(d.real), share(d.synthetic)]) }}>
      <ResponsiveContainer>
        <BarChart data={data} barGap={2} barCategoryGap="12%" margin={{ top: 4, right: 4, bottom: 0, left: -8 }}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis dataKey="tick" {...axisProps(c)} interval="preserveStartEnd" minTickGap={24} />
          <YAxis {...axisProps(c)} tickFormatter={pctTick} axisLine={false} width={44} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }}
            content={<ChartTooltip format={(v) => share(v)} title={(_, p) => (p[0] as { payload?: { range: string } } | undefined)?.payload?.range} />} />
          <Bar dataKey="real" name="Real" fill={c.real} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
          <Bar dataKey="synthetic" name="Synthetic" fill={c.synthetic} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Category frequencies (horizontal, paired)
export function CategoryChart({ categories }: { categories: { category: string; real: Num; synthetic: Num }[] }) {
  const c = useChartColors();
  const rows = categories.slice(0, 15);
  const height = Math.max(160, rows.length * 34 + 40);
  return (
    <ChartFrame height={height}
      legend={[{ label: 'Real', color: c.real }, { label: 'Synthetic', color: c.synthetic }]}
      table={{ columns: ['Category', 'Real', 'Synthetic'], rows: categories.map((r) => [r.category, share(r.real), share(r.synthetic)]) }}
      caption={categories.length > 15 ? `Showing the 15 most frequent of ${categories.length} categories; the table lists all.` : undefined}>
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" barGap={2} barCategoryGap="20%" margin={{ top: 0, right: 12, bottom: 0, left: 8 }}>
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" {...axisProps(c)} tickFormatter={pctTick} />
          <YAxis type="category" dataKey="category" {...axisProps(c)} width={110} tickFormatter={(v: string) => (v.length > 16 ? v.slice(0, 15) + '…' : v)} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => share(v)} />} />
          <Bar dataKey="real" name="Real" fill={c.real} radius={HBAR_RADIUS} maxBarSize={12} isAnimationActive={false} />
          <Bar dataKey="synthetic" name="Synthetic" fill={c.synthetic} radius={HBAR_RADIUS} maxBarSize={12} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Box plot (custom SVG, shared scale)
export function BoxPlotChart({ real, synthetic }: { real: BoxStats; synthetic: BoxStats }) {
  const c = useChartColors();
  const [hover, setHover] = useState<'real' | 'synthetic' | null>(null);
  const values = [real.min, real.max, synthetic.min, synthetic.max].filter((v): v is number => v !== null);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const width = 600;
  const pad = 16;
  const x = (v: Num) => pad + (((v ?? lo) - lo) / span) * (width - 2 * pad);
  const rows: { key: 'real' | 'synthetic'; label: string; stats: BoxStats; color: string }[] = [
    { key: 'real', label: 'Real', stats: real, color: c.real },
    { key: 'synthetic', label: 'Synthetic', stats: synthetic, color: c.synthetic },
  ];
  const ticks = Array.from({ length: 5 }, (_, i) => lo + (span * i) / 4);
  return (
    <ChartFrame height={150}
      legend={[{ label: 'Real', color: c.real }, { label: 'Synthetic', color: c.synthetic }]}
      table={{ columns: ['', 'Min', 'Q1', 'Median', 'Q3', 'Max'], rows: rows.map((r) => [r.label, fmt(r.stats.min), fmt(r.stats.q1), fmt(r.stats.median), fmt(r.stats.q3), fmt(r.stats.max)]) }}
      caption="Boxes span the interquartile range; whiskers extend to 1.5 × IQR; the full range is the faint line.">
      <svg viewBox={`0 0 ${width} 130`} className="h-full w-full" role="img" aria-label="Box plot comparing real and synthetic distributions">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={6} y2={104} stroke={c.grid} strokeWidth={1} />
            <text x={x(t)} y={122} textAnchor="middle" fontSize={11} fill={c.text}>{fmt(t, 3)}</text>
          </g>
        ))}
        {rows.map((row, i) => {
          const y = 28 + i * 46;
          const s = row.stats;
          return (
            <g key={row.key} onPointerEnter={() => setHover(row.key)} onPointerLeave={() => setHover(null)} tabIndex={0}
              onFocus={() => setHover(row.key)} onBlur={() => setHover(null)} aria-label={`${row.label}: median ${fmt(s.median)}, IQR ${fmt(s.q1)} to ${fmt(s.q3)}`}>
              <rect x={0} y={y - 18} width={width} height={36} fill="transparent" />
              <line x1={x(s.min)} x2={x(s.max)} y1={y} y2={y} stroke={row.color} strokeOpacity={0.35} strokeWidth={1} />
              <line x1={x(s.whisker_low)} x2={x(s.whisker_high)} y1={y} y2={y} stroke={row.color} strokeWidth={2} strokeLinecap="round" />
              <rect x={x(s.q1)} y={y - 10} width={Math.max(2, x(s.q3) - x(s.q1))} height={20} rx={4}
                fill={row.color} fillOpacity={hover === row.key ? 0.32 : 0.18} stroke={row.color} strokeWidth={1.5} />
              <line x1={x(s.median)} x2={x(s.median)} y1={y - 10} y2={y + 10} stroke={row.color} strokeWidth={2.5} />
              {hover === row.key && (
                <text x={x(s.median)} y={y - 15} textAnchor="middle" fontSize={11} fontWeight={600} fill={c.textStrong}>
                  median {fmt(s.median)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Heatmap (diverging, -1..1)
function divergingColor(value: Num, c: ReturnType<typeof useChartColors>): string {
  if (value === null) return 'transparent';
  const t = Math.max(-1, Math.min(1, value));
  const mix = (a: string, b: string, w: number) => {
    const pa = a.match(/\w\w/g)!.map((h) => parseInt(h, 16));
    const pb = b.match(/\w\w/g)!.map((h) => parseInt(h, 16));
    return `rgb(${pa.map((v, i) => Math.round(v + (pb[i] - v) * w)).join(',')})`;
  };
  return t >= 0 ? mix(c.neutral.slice(1), c.critical.slice(1), t) : mix(c.neutral.slice(1), c.real.slice(1), -t);
}

export function Heatmap({ columns, matrix, label = 'value' }: { columns: string[]; matrix: Num[][]; label?: string }) {
  const c = useChartColors();
  const [hover, setHover] = useState<{ i: number; j: number } | null>(null);
  const size = columns.length;
  const cell = size > 14 ? 22 : size > 8 ? 30 : 40;
  const rows: (string | number)[][] = [];
  for (let i = 0; i < size; i++) for (let j = i + 1; j < size; j++) rows.push([columns[i], columns[j], fmt(matrix[i][j], 3)]);
  const hovered = hover ? matrix[hover.i][hover.j] : null;
  return (
    <ChartFrame height={Math.max(200, size * cell + 110)} table={{ columns: ['Feature A', 'Feature B', label], rows }}>
      <div className="flex h-full flex-col">
        <div className="min-h-5 text-xs text-[var(--text-secondary)]" aria-live="polite">
          {hover ? <><span className="font-semibold text-[var(--text-primary)] tabular">{fmt(hovered, 3)}</span> {columns[hover.i]} × {columns[hover.j]}</> : 'Hover a cell for its value.'}
        </div>
        <div className="overflow-auto">
          <div className="inline-grid gap-[2px]" style={{ gridTemplateColumns: `112px repeat(${size}, ${cell}px)` }}>
            {matrix.map((row, i) => [
              <div key={`l${i}`} className="truncate pr-2 text-right text-[11px] leading-none text-[var(--text-secondary)]" style={{ lineHeight: `${cell}px` }} title={columns[i]}>{columns[i]}</div>,
              ...row.map((value, j) => (
                <button key={`${i}-${j}`} type="button" aria-label={`${columns[i]} × ${columns[j]}: ${fmt(value, 3)}`}
                  onPointerEnter={() => setHover({ i, j })} onPointerLeave={() => setHover(null)} onFocus={() => setHover({ i, j })} onBlur={() => setHover(null)}
                  className="focus-ring rounded-[3px] outline-offset-1 transition-[outline] hover:outline hover:outline-2 hover:outline-[var(--text-primary)]"
                  style={{ width: cell, height: cell, background: value === null ? 'var(--surface-2)' : divergingColor(value, c) }} />
              )),
            ])}
            <div />
            {columns.map((col) => (
              <div key={col} className="h-24 origin-top-left translate-x-3 rotate-45 truncate text-[11px] text-[var(--text-secondary)]" style={{ width: 96 }} title={col}>{col}</div>
            ))}
          </div>
        </div>
        <div className="mt-1 flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
          <span>−1</span>
          <span className="h-2 w-40 rounded-full" style={{ background: `linear-gradient(90deg, ${c.real}, ${c.neutral}, ${c.critical})` }} aria-hidden />
          <span>+1</span>
        </div>
      </div>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Single-series horizontal bars (neutral ink)
export function HorizontalBars({ data, max = 1, format = (v: number) => fmt(v, 2), height }: {
  data: { label: string; value: number; extra?: string }[]; max?: number; format?: (v: number) => string; height?: number;
}) {
  const c = useChartColors();
  const ink = c.accent;
  return (
    <ChartFrame height={height ?? Math.max(140, data.length * 26 + 30)}
      table={{ columns: ['Item', 'Value'], rows: data.map((d) => [d.label, format(d.value)]) }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 40, bottom: 0, left: 8 }} barCategoryGap="25%">
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" domain={[0, max]} {...axisProps(c)} tickFormatter={(v: number) => format(v)} />
          <YAxis type="category" dataKey="label" {...axisProps(c)} width={120} tickFormatter={(v: string) => (v.length > 18 ? v.slice(0, 17) + '…' : v)} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={format} />} />
          <Bar dataKey="value" name="Value" fill={ink} radius={HBAR_RADIUS} maxBarSize={14} isAnimationActive={false}
            label={{ position: 'right', fill: c.text, fontSize: 11, formatter: (v: unknown) => (typeof v === 'number' ? format(v) : '') }} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Paired horizontal bars (real vs synthetic shares in %)
export function PairedPercentBars({ rows, height }: { rows: { label: string; real: number; synthetic: number }[]; height?: number }) {
  const c = useChartColors();
  return (
    <ChartFrame height={height ?? Math.max(160, rows.length * 44 + 40)}
      legend={[{ label: 'Real', color: c.real }, { label: 'Synthetic', color: c.synthetic }]}
      table={{ columns: ['Segment', 'Real %', 'Synthetic %'], rows: rows.map((r) => [r.label, `${r.real.toFixed(2)}%`, `${r.synthetic.toFixed(2)}%`]) }}>
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" barGap={2} barCategoryGap="22%" margin={{ top: 0, right: 16, bottom: 0, left: 8 }}>
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" {...axisProps(c)} tickFormatter={(v: number) => `${v}%`} />
          <YAxis type="category" dataKey="label" {...axisProps(c)} width={250} tickFormatter={(v: string) => (v.length > 64 ? v.slice(0, 63) + '…' : v)} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => `${v.toFixed(2)}%`} />} />
          <Bar dataKey="real" name="Real" fill={c.real} radius={HBAR_RADIUS} maxBarSize={12} isAnimationActive={false} />
          <Bar dataKey="synthetic" name="Synthetic" fill={c.synthetic} radius={HBAR_RADIUS} maxBarSize={12} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Grouped columns (real vs synthetic shares by group)
export function GroupedColumns({ rows, format = (v: number) => `${v.toFixed(1)}%`, height = 240 }: {
  rows: { label: string; real: number; synthetic: number }[]; format?: (v: number) => string; height?: number;
}) {
  const c = useChartColors();
  return (
    <ChartFrame height={height}
      legend={[{ label: 'Real', color: c.real }, { label: 'Synthetic', color: c.synthetic }]}
      table={{ columns: ['Group', 'Real', 'Synthetic'], rows: rows.map((r) => [r.label, format(r.real), format(r.synthetic)]) }}>
      <ResponsiveContainer>
        <BarChart data={rows} barGap={2} barCategoryGap="28%" margin={{ top: 4, right: 4, bottom: 0, left: -8 }}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis dataKey="label" {...axisProps(c)} interval={0} tickFormatter={(v: string) => (v.length > 14 ? v.slice(0, 13) + '…' : v)} />
          <YAxis {...axisProps(c)} axisLine={false} width={48} tickFormatter={format} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={format} />} />
          <Bar dataKey="real" name="Real" fill={c.real} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
          <Bar dataKey="synthetic" name="Synthetic" fill={c.synthetic} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Model comparison (TRTR / TSTR / combined)
export function ModelComparisonChart({ models, metric }: { models: ModelResult[]; metric: string }) {
  const c = useChartColors();
  const data = models.map((m) => ({ name: m.name, trtr: m.primary_values.trtr, tstr: m.primary_values.tstr, combined: m.primary_values.combined }));
  return (
    <ChartFrame height={260}
      legend={[{ label: 'Train real', color: c.real }, { label: 'Train synthetic', color: c.synthetic }, { label: 'Real + synthetic', color: c.combined }]}
      table={{ columns: ['Model', 'Train real', 'Train synthetic', 'Real + synthetic'], rows: data.map((d) => [d.name, fmt(d.trtr), fmt(d.tstr), fmt(d.combined)]) }}
      caption={`${metric} on the held-out real test set.`}>
      <ResponsiveContainer>
        <BarChart data={data} barGap={2} barCategoryGap="25%" margin={{ top: 4, right: 4, bottom: 0, left: -8 }}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis dataKey="name" {...axisProps(c)} interval={0} />
          <YAxis {...axisProps(c)} axisLine={false} width={48} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => fmt(v)} />} />
          <Bar dataKey="trtr" name="Train real" fill={c.real} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
          <Bar dataKey="tstr" name="Train synthetic" fill={c.synthetic} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
          <Bar dataKey="combined" name="Real + synthetic" fill={c.combined} radius={BAR_RADIUS} maxBarSize={24} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- ROC curves
export function RocChart({ curves }: { curves: { key: string; label: string; points: { fpr: Num; tpr: Num }[] }[] }) {
  const c = useChartColors();
  const colorFor: Record<string, string> = { trtr: c.real, tstr: c.synthetic, combined: c.combined };
  return (
    <ChartFrame height={280}
      legend={curves.map((curve) => ({ label: curve.label, color: colorFor[curve.key], shape: 'line' as const }))}
      table={{ columns: ['Experiment', 'FPR', 'TPR'], rows: curves.flatMap((curve) => curve.points.filter((_, i) => i % 5 === 0).map((p) => [curve.label, fmt(p.fpr), fmt(p.tpr)])) }}
      caption="Dashed diagonal: a random classifier.">
      <ResponsiveContainer>
        <LineChart margin={{ top: 4, right: 12, bottom: 0, left: -8 }}>
          <CartesianGrid stroke={c.grid} />
          <XAxis type="number" dataKey="fpr" domain={[0, 1]} {...axisProps(c)} tickCount={6} label={{ value: 'False positive rate', position: 'insideBottom', offset: -2, fill: c.text, fontSize: 11 }} height={36} />
          <YAxis type="number" domain={[0, 1]} {...axisProps(c)} tickCount={6} width={44} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={c.text} strokeDasharray="6 4" strokeWidth={1.5} />
          <Tooltip content={<ChartTooltip format={(v) => fmt(v)} title={(l) => `FPR ${fmt(Number(l))}`} />} />
          {curves.map((curve) => (
            <Line key={curve.key} data={curve.points} dataKey="tpr" name={curve.label} stroke={colorFor[curve.key]} strokeWidth={2} dot={false} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Confusion matrix (sequential, one hue)
export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const max = Math.max(1, ...matrix.flat());
  const rows: (string | number)[][] = [];
  matrix.forEach((row, i) => row.forEach((value, j) => rows.push([labels[i], labels[j], value])));
  return (
    <ChartFrame height={Math.max(160, labels.length * 44 + 60)} table={{ columns: ['Actual', 'Predicted', 'Count'], rows }}>
      <div className="overflow-auto">
        <div className="inline-grid gap-[2px] text-xs" style={{ gridTemplateColumns: `90px repeat(${labels.length}, minmax(52px, 1fr))` }}>
          <div className="pr-2 text-right text-[11px] text-[var(--text-muted)]">actual ↓ / pred →</div>
          {labels.map((l) => <div key={l} className="truncate text-center text-[11px] text-[var(--text-secondary)]" title={l}>{l}</div>)}
          {matrix.map((row, i) => [
            <div key={`r${i}`} className="truncate pr-2 text-right leading-10 text-[11px] text-[var(--text-secondary)]" title={labels[i]}>{labels[i]}</div>,
            ...row.map((value, j) => {
              const t = value / max;
              return (
                <div key={`${i}-${j}`} title={`${labels[i]} → ${labels[j]}: ${value}`}
                  className="flex h-10 items-center justify-center rounded-[3px] font-medium tabular"
                  style={{ background: `rgba(37,125,224,${0.08 + 0.82 * t})`, color: t > 0.55 ? '#fff' : 'var(--text-primary)' }}>
                  {value}
                </div>
              );
            }),
          ])}
        </div>
      </div>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Distance-to-closest-record distributions
export function DcrChart({ histogram, threshold }: { histogram: { start: Num; end: Num; synthetic: Num; baseline: Num }[]; threshold: Num }) {
  const c = useChartColors();
  const data = histogram.map((b) => ({ x: ((b.start ?? 0) + (b.end ?? 0)) / 2, baseline: b.baseline, synthetic: b.synthetic }));
  return (
    <ChartFrame height={260}
      legend={[{ label: 'Unseen real → real (baseline)', color: c.real, shape: 'line' }, { label: 'Synthetic → real', color: c.synthetic, shape: 'line' }]}
      table={{ columns: ['Distance', 'Baseline', 'Synthetic'], rows: data.map((d) => [fmt(d.x, 3), share(d.baseline), share(d.synthetic)]) }}
      caption="Synthetic records far to the left of the baseline sit unusually close to real records.">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 4, right: 12, bottom: 0, left: -8 }}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} {...axisProps(c)} tickFormatter={(v: number) => fmt(v, 2)} />
          <YAxis {...axisProps(c)} axisLine={false} width={44} tickFormatter={pctTick} />
          {threshold !== null && (
            <ReferenceLine x={threshold} stroke={c.text} strokeDasharray="6 4" strokeWidth={1.5}
              label={{ value: `baseline p5 = ${fmt(threshold, 3)}`, position: 'insideTopRight', fill: c.text, fontSize: 11 }} />
          )}
          <Tooltip content={<ChartTooltip format={(v) => share(v)} title={(l) => `distance ≈ ${fmt(Number(l), 3)}`} />} />
          <Line dataKey="baseline" name="Baseline" stroke={c.real} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="synthetic" name="Synthetic" stroke={c.synthetic} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Feature importance (train-real vs train-synthetic)
export function ImportanceChart({ trtr, tstr }: { trtr: { feature: string; value: number }[]; tstr: { feature: string; value: number }[] }) {
  const c = useChartColors();
  const lookup = new Map(tstr.map((d) => [d.feature, d.value]));
  const data = trtr.slice(0, 12).map((d) => ({ feature: d.feature, trtr: d.value, tstr: lookup.get(d.feature) ?? 0 }));
  return (
    <ChartFrame height={Math.max(180, data.length * 36 + 40)}
      legend={[{ label: 'Model trained on real', color: c.real }, { label: 'Model trained on synthetic', color: c.synthetic }]}
      table={{ columns: ['Feature', 'Trained on real', 'Trained on synthetic'], rows: data.map((d) => [d.feature, share(d.trtr), share(d.tstr)]) }}
      caption="Normalised importance. Large differences mean the synthetic data teaches the model different relationships.">
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" barGap={2} barCategoryGap="22%" margin={{ top: 0, right: 16, bottom: 0, left: 8 }}>
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" {...axisProps(c)} tickFormatter={pctTick} />
          <YAxis type="category" dataKey="feature" {...axisProps(c)} width={120} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => share(v)} />} />
          <Bar dataKey="trtr" name="Trained on real" fill={c.real} radius={HBAR_RADIUS} maxBarSize={12} isAnimationActive={false} />
          <Bar dataKey="tstr" name="Trained on synthetic" fill={c.synthetic} radius={HBAR_RADIUS} maxBarSize={12} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------- Meter (score 0–100)
export function Meter({ value, label }: { value: Num; label?: string }) {
  if (value === null) return <span className="text-sm text-[var(--text-muted)]">—</span>;
  const v = Math.max(0, Math.min(100, value));
  return (
    <div className="flex items-center gap-2" aria-label={`${label ?? 'Score'} ${v.toFixed(1)} of 100`}>
      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-[var(--surface-2)]">
        <div className="h-full rounded-full bg-[var(--accent)]" style={{ width: `${v}%` }} />
      </div>
      <span className="text-sm font-medium tabular">{v.toFixed(1)}</span>
    </div>
  );
}

// ---------------------------------------------------------------- Score ring (single 0–100 score, hero use)
export function ScoreRing({ value, label, caption, size = 104 }: { value: Num; label: string; caption?: string; size?: number }) {
  const stroke = 9;
  const r = (size - stroke) / 2;
  const circumference = 2 * Math.PI * r;
  const v = value === null ? null : Math.max(0, Math.min(100, value));
  return (
    <figure className="flex flex-col items-center gap-1.5" aria-label={`${label}: ${v === null ? 'not available' : `${v.toFixed(1)} of 100`}`}>
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="-rotate-90" aria-hidden>
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--surface-2)" strokeWidth={stroke} />
          {v !== null && v > 0 && (
            <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--accent)" strokeWidth={stroke} strokeLinecap="round"
              strokeDasharray={`${(v / 100) * circumference} ${circumference}`} />
          )}
        </svg>
        <div className="absolute inset-0 grid place-items-center">
          <span className="text-2xl font-semibold tracking-tight tabular">{v === null ? '—' : v.toFixed(0)}</span>
        </div>
      </div>
      <figcaption className="text-center">
        <span className="block text-xs font-medium text-[var(--text-primary)]">{label}</span>
        {caption && <span className="block text-[11px] text-[var(--text-muted)]">{caption}</span>}
      </figcaption>
    </figure>
  );
}

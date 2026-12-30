import clsx from 'clsx';
import { Table2, BarChart3 } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { Table } from '../ui/primitives';

export interface LegendItem {
  label: string;
  color: string;
  shape?: 'rect' | 'line';
}

export function Legend({ items }: { items: LegendItem[] }) {
  if (items.length < 2) return null;
  return (
    <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[var(--text-secondary)]" aria-label="Legend">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          {item.shape === 'line'
            ? <span className="h-0.5 w-3.5 rounded-full" style={{ background: item.color }} aria-hidden />
            : <span className="size-2.5 rounded-[3px]" style={{ background: item.color }} aria-hidden />}
          {item.label}
        </li>
      ))}
    </ul>
  );
}

export interface TableView {
  columns: string[];
  rows: (string | number)[][];
}

/**
 * Chart wrapper: optional legend, and a table view toggle so every value is reachable without hovering.
 */
export function ChartFrame({ legend, table, height = 260, children, caption, className }: {
  legend?: LegendItem[]; table?: TableView; height?: number; children: ReactNode; caption?: ReactNode; className?: string;
}) {
  const [showTable, setShowTable] = useState(false);
  return (
    <figure className={clsx('min-w-0', className)}>
      <div className="mb-2 flex min-h-7 items-center justify-between gap-3">
        {legend ? <Legend items={legend} /> : <span />}
        {table && (
          <button type="button" onClick={() => setShowTable((v) => !v)}
            className="focus-ring inline-flex items-center gap-1 rounded px-1.5 py-1 text-xs text-[var(--text-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--text-primary)]"
            aria-pressed={showTable}>
            {showTable ? <BarChart3 className="size-3.5" aria-hidden /> : <Table2 className="size-3.5" aria-hidden />}
            {showTable ? 'Chart' : 'Table'}
          </button>
        )}
      </div>
      {showTable && table ? (
        <div className="overflow-auto" style={{ maxHeight: Math.max(height, 220) }}>
          <Table>
            <thead><tr>{table.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>
              {table.rows.map((row, i) => (
                <tr key={i}>{row.map((cell, j) => <td key={j} className={clsx(typeof cell === 'number' && 'tabular text-right')}>{cell}</td>)}</tr>
              ))}
            </tbody>
          </Table>
        </div>
      ) : (
        <div style={{ height }} className="w-full">{children}</div>
      )}
      {caption && <figcaption className="mt-2 text-xs text-[var(--text-muted)]">{caption}</figcaption>}
    </figure>
  );
}

interface TooltipEntry {
  name?: string | number;
  value?: number | string | (number | string)[];
  color?: string;
  stroke?: string;
  fill?: string;
  dataKey?: string | number;
}

/** Recharts tooltip: values lead (strong), series names follow; series keyed by a short line. */
export function ChartTooltip({ active, payload, label, title, format }: {
  active?: boolean; payload?: TooltipEntry[]; label?: string | number; title?: (label: string | number | undefined, payload: TooltipEntry[]) => ReactNode;
  format?: (value: number) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--surface-1)] px-2.5 py-2 text-xs shadow-md">
      <p className="mb-1 text-[var(--text-muted)]">{title ? title(label, payload) : label}</p>
      <ul className="space-y-0.5">
        {payload.map((entry) => {
          const raw = Array.isArray(entry.value) ? entry.value[0] : entry.value;
          const value = typeof raw === 'number' ? (format ? format(raw) : raw.toLocaleString()) : String(raw ?? '—');
          return (
            <li key={String(entry.dataKey ?? entry.name)} className="flex items-center gap-2">
              <span className="h-0.5 w-3 rounded-full" style={{ background: entry.color ?? entry.stroke ?? entry.fill }} aria-hidden />
              <span className="font-semibold text-[var(--text-primary)] tabular">{value}</span>
              <span className="text-[var(--text-secondary)]">{entry.name}</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export const axisProps = (color: { text: string; axis: string }) => ({
  tick: { fill: color.text, fontSize: 11 },
  axisLine: { stroke: color.axis },
  tickLine: false,
});

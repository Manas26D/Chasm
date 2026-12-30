import clsx from 'clsx';
import {
  AlertCircle,
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  CircleDashed,
  Info,
  Loader2,
  type LucideIcon,
} from 'lucide-react';
import { Link, type LinkProps } from 'react-router-dom';
import { forwardRef, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from 'react';
import type { RiskLevel, Severity } from '../../api/types';

// ---------------------------------------------------------------- Button
type Variant = 'primary' | 'secondary' | 'ghost' | 'danger';
const variants: Record<Variant, string> = {
  primary:
    'bg-[var(--accent)] text-white shadow-sm shadow-violet-900/10 hover:bg-[var(--accent-hover)] disabled:bg-zinc-300 disabled:shadow-none dark:disabled:bg-zinc-700 dark:disabled:text-zinc-400',
  secondary:
    'border border-[var(--border)] bg-[var(--surface-1)] text-[var(--text-primary)] hover:bg-[var(--surface-2)] disabled:opacity-50',
  ghost: 'text-[var(--text-secondary)] hover:bg-[var(--surface-2)] hover:text-[var(--text-primary)] disabled:opacity-50',
  danger: 'bg-red-600 text-white hover:bg-red-700 disabled:opacity-50',
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: 'sm' | 'md';
  icon?: LucideIcon;
  loading?: boolean;
}

export function buttonClass(variant: Variant = 'secondary', size: 'sm' | 'md' = 'md', className?: string): string {
  return clsx(
    'focus-ring inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg font-medium transition-colors disabled:cursor-not-allowed',
    size === 'sm' ? 'h-7 px-2.5 text-xs' : 'h-9 px-3.5 text-sm',
    variants[variant],
    className,
  );
}

/** A router link styled as a button (avoids nesting <button> inside <a>). */
export function LinkButton({ variant = 'secondary', size = 'md', icon: Icon, className, children, ...rest }: LinkProps & {
  variant?: Variant; size?: 'sm' | 'md'; icon?: LucideIcon;
}) {
  return (
    <Link className={buttonClass(variant, size, className)} {...rest}>
      {Icon && <Icon className="size-4" aria-hidden />}
      {children}
    </Link>
  );
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'secondary', size = 'md', icon: Icon, loading, children, className, disabled, type = 'button', ...rest },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      disabled={disabled || loading}
      className={buttonClass(variant, size, className)}
      {...rest}
    >
      {loading ? <Loader2 className="size-4 animate-spin" aria-hidden /> : Icon ? <Icon className="size-4" aria-hidden /> : null}
      {children}
    </button>
  );
});

// ---------------------------------------------------------------- Card
export function Card({ title, description, actions, children, className, bodyClassName }: {
  title?: ReactNode; description?: ReactNode; actions?: ReactNode; children?: ReactNode; className?: string;
  bodyClassName?: string;
}) {
  return (
    <section className={clsx('rounded-xl border border-[var(--border)] bg-[var(--surface-1)] shadow-[var(--shadow-card)]', className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2 border-b border-[var(--border)] px-4 py-3">
          <div className="min-w-0">
            {title && <h2 className="text-sm font-semibold text-[var(--text-primary)]">{title}</h2>}
            {description && <p className="mt-0.5 text-xs text-[var(--text-muted)]">{description}</p>}
          </div>
          {actions && <div className="flex max-w-full flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={clsx('p-4', bodyClassName)}>{children}</div>
    </section>
  );
}

// ---------------------------------------------------------------- Page header
export function PageHeader({ title, description, actions }: { title: string; description?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <h1 className="text-2xl font-semibold tracking-tight text-[var(--text-primary)]">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-[var(--text-secondary)]">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

// ---------------------------------------------------------------- Status badges (icon + label, never colour alone)
const severityStyle: Record<string, { icon: LucideIcon; color: string; text: string }> = {
  none: { icon: CheckCircle2, color: 'var(--status-good)', text: 'Negligible' },
  low: { icon: Info, color: 'var(--status-warning)', text: 'Low' },
  medium: { icon: AlertTriangle, color: 'var(--status-serious)', text: 'Medium' },
  high: { icon: AlertOctagon, color: 'var(--status-critical)', text: 'High' },
  unknown: { icon: CircleDashed, color: 'var(--text-muted)', text: 'Unknown' },
  info: { icon: Info, color: 'var(--text-muted)', text: 'Info' },
};

export function SeverityBadge({ severity, className, label }: { severity: Severity | 'info' | string; className?: string; label?: string }) {
  const style = severityStyle[severity] ?? severityStyle.unknown;
  const Icon = style.icon;
  return (
    <span className={clsx('inline-flex items-center gap-1 rounded-full border border-[var(--border)] px-2 py-0.5 text-xs font-medium whitespace-nowrap text-[var(--text-primary)]', className)}>
      <Icon className="size-3.5" style={{ color: style.color }} aria-hidden />
      {label ?? style.text}
    </span>
  );
}

const riskStyle: Record<RiskLevel, { icon: LucideIcon; color: string; text: string }> = {
  low: { icon: CheckCircle2, color: 'var(--status-good)', text: 'Low risk' },
  medium: { icon: AlertTriangle, color: 'var(--status-serious)', text: 'Medium risk' },
  high: { icon: AlertOctagon, color: 'var(--status-critical)', text: 'High risk' },
};

export function RiskBadge({ level }: { level: RiskLevel | null | undefined }) {
  if (!level) return <span className="text-sm text-[var(--text-muted)]">—</span>;
  const style = riskStyle[level];
  const Icon = style.icon;
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-[var(--border)] px-2 py-0.5 text-xs font-medium whitespace-nowrap">
      <Icon className="size-3.5" style={{ color: style.color }} aria-hidden />
      {style.text}
    </span>
  );
}

// ---------------------------------------------------------------- Readiness verdicts (icon + label)
export type VerdictKey = 'ready' | 'caution' | 'not_ready' | 'not_assessed';
export type CheckStatus = 'pass' | 'caution' | 'fail' | 'not_tested';

export const verdictStyle: Record<VerdictKey, { icon: LucideIcon; color: string; text: string }> = {
  ready: { icon: CheckCircle2, color: 'var(--status-good)', text: 'Ready' },
  caution: { icon: AlertTriangle, color: 'var(--status-warning)', text: 'Use with caution' },
  not_ready: { icon: AlertOctagon, color: 'var(--status-critical)', text: 'Not ready' },
  not_assessed: { icon: CircleDashed, color: 'var(--text-muted)', text: 'Not assessed' },
};

export const checkStyle: Record<CheckStatus, { icon: LucideIcon; color: string; text: string }> = {
  pass: { icon: CheckCircle2, color: 'var(--status-good)', text: 'Pass' },
  caution: { icon: AlertTriangle, color: 'var(--status-warning)', text: 'Caution' },
  fail: { icon: AlertOctagon, color: 'var(--status-critical)', text: 'Fail' },
  not_tested: { icon: CircleDashed, color: 'var(--text-muted)', text: 'Not tested' },
};

export function VerdictBadge({ verdict, size = 'sm' }: { verdict: VerdictKey; size?: 'sm' | 'md' }) {
  const style = verdictStyle[verdict] ?? verdictStyle.not_assessed;
  const Icon = style.icon;
  return (
    <span className={clsx('inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--surface-1)] font-medium whitespace-nowrap text-[var(--text-primary)]',
      size === 'md' ? 'px-2.5 py-1 text-sm' : 'px-2 py-0.5 text-xs')}>
      <Icon className={size === 'md' ? 'size-4' : 'size-3.5'} style={{ color: style.color }} aria-hidden />
      {style.text}
    </span>
  );
}

export function CheckIcon({ status, className }: { status: CheckStatus; className?: string }) {
  const style = checkStyle[status] ?? checkStyle.not_tested;
  const Icon = style.icon;
  return <Icon className={clsx('size-4 shrink-0', className)} style={{ color: style.color }} aria-label={style.text} role="img" />;
}

// ---------------------------------------------------------------- Tag
export function Tag({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'outline' }) {
  return (
    <span className={clsx('inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-medium whitespace-nowrap',
      tone === 'neutral' ? 'bg-[var(--surface-2)] text-[var(--text-secondary)]' : 'border border-[var(--border)] text-[var(--text-secondary)]')}>
      {children}
    </span>
  );
}

export function StatusPill({ status }: { status: string }) {
  const map: Record<string, { icon: LucideIcon; color: string; spin?: boolean }> = {
    completed: { icon: CheckCircle2, color: 'var(--status-good)' },
    failed: { icon: AlertCircle, color: 'var(--status-critical)' },
    running: { icon: Loader2, color: 'var(--text-secondary)', spin: true },
    pending: { icon: CircleDashed, color: 'var(--text-muted)' },
    skipped: { icon: CircleDashed, color: 'var(--text-muted)' },
  };
  const style = map[status] ?? map.pending;
  const Icon = style.icon;
  return (
    <span className="inline-flex items-center gap-1 text-xs font-medium text-[var(--text-secondary)] capitalize">
      <Icon className={clsx('size-3.5', style.spin && 'animate-spin')} style={{ color: style.color }} aria-hidden />
      {status}
    </span>
  );
}

// ---------------------------------------------------------------- States
export function Spinner({ label = 'Loading…' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 py-10 text-sm text-[var(--text-muted)] justify-center">
      <Loader2 className="size-4 animate-spin" aria-hidden />
      {label}
    </div>
  );
}

export function EmptyState({ icon: Icon = CircleDashed, title, description, action }: {
  icon?: LucideIcon; title: string; description?: ReactNode; action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--surface-1)] px-6 py-12 text-center">
      <span className="grid size-12 place-items-center rounded-full bg-[var(--accent-soft)]">
        <Icon className="size-6 text-[var(--accent-text)]" aria-hidden strokeWidth={1.75} />
      </span>
      <h3 className="mt-3 text-base font-semibold">{title}</h3>
      {description && <p className="mt-1 max-w-md text-sm text-[var(--text-secondary)]">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({ title = 'Something went wrong', message, onRetry }: {
  title?: string; message: string; onRetry?: () => void;
}) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50 p-4 text-sm dark:border-red-900/60 dark:bg-red-950/30">
      <AlertCircle className="mt-0.5 size-4 shrink-0 text-red-600 dark:text-red-400" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="font-medium text-red-900 dark:text-red-200">{title}</p>
        <p className="mt-0.5 break-words text-red-800 dark:text-red-300">{message}</p>
      </div>
      {onRetry && <Button size="sm" onClick={onRetry}>Retry</Button>}
    </div>
  );
}

export function Callout({ tone = 'info', title, children }: { tone?: 'info' | 'warning'; title?: string; children: ReactNode }) {
  const Icon = tone === 'warning' ? AlertTriangle : Info;
  return (
    <div className={clsx('flex gap-2.5 rounded-md border px-3 py-2.5 text-sm',
      tone === 'warning'
        ? 'border-amber-200 bg-amber-50 text-amber-950 dark:border-amber-900/50 dark:bg-amber-950/20 dark:text-amber-100'
        : 'border-[var(--border)] bg-[var(--surface-2)] text-[var(--text-secondary)]')}>
      <Icon className={clsx('mt-0.5 size-4 shrink-0', tone === 'warning' ? 'text-amber-600 dark:text-amber-400' : 'text-[var(--text-muted)]')} aria-hidden />
      <div className="min-w-0">
        {title && <p className="font-medium text-[var(--text-primary)]">{title}</p>}
        <div className="[&_li]:ml-4 [&_li]:list-disc">{children}</div>
      </div>
    </div>
  );
}

export function WarningList({ warnings, title = 'Warnings' }: { warnings?: string[]; title?: string }) {
  if (!warnings?.length) return null;
  return (
    <Callout tone="warning" title={title}>
      <ul className="mt-1 space-y-0.5">{warnings.map((w) => <li key={w}>{w}</li>)}</ul>
    </Callout>
  );
}

export function ProgressBar({ value, label }: { value: number; label?: string }) {
  const clamped = Math.max(0, Math.min(100, value));
  return (
    <div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]" role="progressbar" aria-valuenow={Math.round(clamped)} aria-valuemin={0} aria-valuemax={100} aria-label={label ?? 'Progress'}>
        <div className="h-full rounded-full bg-[var(--accent)] transition-[width] duration-300" style={{ width: `${clamped}%` }} />
      </div>
      {label && <p className="mt-1.5 text-xs text-[var(--text-muted)]">{label}</p>}
    </div>
  );
}

// ---------------------------------------------------------------- Stat tile
export function StatTile({ label, value, unit, hint, icon: Icon }: {
  label: string; value: ReactNode; unit?: string; hint?: ReactNode; icon?: LucideIcon;
}) {
  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-1)] p-4 shadow-[var(--shadow-card)]">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs font-medium text-[var(--text-secondary)]">{label}</p>
        {Icon && (
          <span className="grid size-7 shrink-0 place-items-center rounded-lg bg-[var(--accent-soft)]">
            <Icon className="size-4 text-[var(--accent-text)]" aria-hidden />
          </span>
        )}
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight">
        {value}
        {unit && <span className="ml-1 text-sm font-normal text-[var(--text-muted)]">{unit}</span>}
      </p>
      {hint && <p className="mt-1 text-xs text-[var(--text-muted)]">{hint}</p>}
    </div>
  );
}

// ---------------------------------------------------------------- Form controls
const control =
  'focus-ring h-9 rounded-lg border border-[var(--border)] bg-[var(--surface-1)] px-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] disabled:opacity-60';

export function Field({ label, htmlFor, hint, error, children }: {
  label: string; htmlFor?: string; hint?: ReactNode; error?: string; children: ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <label htmlFor={htmlFor} className="block text-xs font-medium text-[var(--text-secondary)]">{label}</label>
      {children}
      {error ? <p className="text-xs text-red-600 dark:text-red-400" role="alert">{error}</p>
        : hint ? <p className="text-xs text-[var(--text-muted)]">{hint}</p> : null}
    </div>
  );
}

/** Controls fill their container unless the caller sets an explicit width class. */
const widthOr = (className?: string) => (/(^|\s)w-/.test(className ?? '') ? undefined : 'w-full');

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input({ className, ...rest }, ref) {
  return <input ref={ref} className={clsx(control, widthOr(className), className)} {...rest} />;
});

export const Select = forwardRef<HTMLSelectElement, SelectHTMLAttributes<HTMLSelectElement>>(function Select({ className, children, ...rest }, ref) {
  return <select ref={ref} className={clsx(control, 'pr-8', widthOr(className), className)} {...rest}>{children}</select>;
});

export function Checkbox({ label, checked, onChange, description, disabled, id }: {
  label: ReactNode; checked: boolean; onChange: (value: boolean) => void; description?: ReactNode; disabled?: boolean; id?: string;
}) {
  return (
    <label className={clsx('flex cursor-pointer items-start gap-2.5 text-sm', disabled && 'cursor-not-allowed opacity-60')}>
      <input id={id} type="checkbox" className="mt-0.5 size-4 rounded border-[var(--border-strong)] accent-[var(--accent)]"
        checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span>
        <span className="font-medium text-[var(--text-primary)]">{label}</span>
        {description && <span className="block text-xs text-[var(--text-muted)]">{description}</span>}
      </span>
    </label>
  );
}

// ---------------------------------------------------------------- Tabs
export function Tabs<T extends string>({ tabs, value, onChange }: {
  tabs: { value: T; label: string; count?: number }[]; value: T; onChange: (value: T) => void;
}) {
  return (
    <div role="tablist" className="mb-4 flex gap-1 overflow-x-auto border-b border-[var(--border)]">
      {tabs.map((tab) => (
        <button key={tab.value} role="tab" type="button" aria-selected={tab.value === value}
          onClick={() => onChange(tab.value)}
          className={clsx('focus-ring -mb-px border-b-2 px-3 py-2 text-sm font-medium whitespace-nowrap transition-colors',
            tab.value === value ? 'border-[var(--accent)] text-[var(--text-primary)]'
              : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]')}>
          {tab.label}
          {tab.count !== undefined && <span className="ml-1.5 rounded bg-[var(--surface-2)] px-1.5 text-xs tabular">{tab.count}</span>}
        </button>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------- Table
export function Table({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={clsx('overflow-x-auto', className)}>
      <table className="w-full border-collapse text-sm [&_td]:border-b [&_td]:border-[var(--border)] [&_td]:px-3 [&_td]:py-2 [&_th]:border-b [&_th]:border-[var(--border)] [&_th]:px-3 [&_th]:py-2 [&_th]:text-left [&_th]:text-xs [&_th]:font-medium [&_th]:text-[var(--text-muted)] [&_th]:whitespace-nowrap [&_tbody_tr:last-child_td]:border-0">
        {children}
      </table>
    </div>
  );
}

export function KeyValue({ items }: { items: { label: string; value: ReactNode }[] }) {
  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
      {items.map((item) => (
        <div key={item.label} className="flex justify-between gap-4 border-b border-[var(--border)] py-1.5">
          <dt className="text-[var(--text-secondary)]">{item.label}</dt>
          <dd className="text-right font-medium tabular">{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}

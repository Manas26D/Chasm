import clsx from 'clsx';
import {
  BadgeCheck,
  BarChart3,
  BookOpen,
  BrainCircuit,
  Database,
  FileText,
  FlaskConical,
  Gauge,
  Layers,
  ListChecks,
  Menu,
  Moon,
  Plus,
  Scale,
  ScanSearch,
  Settings,
  ShieldCheck,
  Sparkles,
  Sun,
  X,
  type LucideIcon,
} from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { api, urls } from '../../api/client';
import { useAsync } from '../../lib/useAsync';
import { useTheme } from '../../lib/theme';

interface NavItem { to: string; label: string; icon: LucideIcon }

export const NAV_GROUPS: { title: string; items: NavItem[] }[] = [
  {
    title: 'Workspace',
    items: [
      { to: '/', label: 'Dashboard', icon: Gauge },
      { to: '/datasets', label: 'Datasets', icon: Database },
      { to: '/profiling', label: 'Profiling', icon: ScanSearch },
      { to: '/analyses', label: 'Analyses', icon: ListChecks },
    ],
  },
  {
    title: 'Results',
    items: [
      { to: '/readiness', label: 'Readiness', icon: BadgeCheck },
      { to: '/statistics', label: 'Statistical comparison', icon: BarChart3 },
      { to: '/coverage', label: 'Coverage gaps', icon: Layers },
      { to: '/ml-utility', label: 'ML utility', icon: BrainCircuit },
      { to: '/privacy', label: 'Privacy', icon: ShieldCheck },
      { to: '/fairness', label: 'Fairness', icon: Scale },
      { to: '/insights', label: 'AI insights', icon: Sparkles },
    ],
  },
  {
    title: 'Tools',
    items: [
      { to: '/generator', label: 'Generator', icon: FlaskConical },
      { to: '/reports', label: 'Reports', icon: FileText },
      { to: '/settings', label: 'Settings', icon: Settings },
    ],
  },
];

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const location = useLocation();
  return (
    <nav aria-label="Main" className="flex h-full flex-col">
      <Link to="/" onClick={onNavigate} className="focus-ring mx-2 mt-2 flex h-12 items-center gap-2.5 rounded-lg px-2">
        <span className="brand-gradient grid size-8 place-items-center rounded-lg shadow-sm shadow-violet-900/20">
          <svg viewBox="0 0 32 32" className="size-5" aria-hidden>
            <path d="M6 23 L12.5 9 L16 16.5 L19.5 9 L26 23" fill="none" stroke="white" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
        <span className="leading-tight">
          <span className="block text-[15px] font-semibold tracking-tight">Chasm</span>
          <span className="block text-[11px] text-[var(--text-muted)]">Synthetic data gap analyzer</span>
        </span>
      </Link>
      <div className="px-3 pt-3">
        <Link to="/analyses/new" onClick={onNavigate}
          className="focus-ring flex h-9 items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] text-sm font-medium text-white shadow-sm shadow-violet-900/10 transition-colors hover:bg-[var(--accent-hover)]">
          <Plus className="size-4" aria-hidden /> New analysis
        </Link>
      </div>
      <div className="flex-1 space-y-5 overflow-y-auto px-2 py-4">
        {NAV_GROUPS.map((group) => (
          <div key={group.title}>
            <p className="px-2 pb-1 text-[11px] font-medium tracking-wide text-[var(--text-muted)] uppercase">{group.title}</p>
            <ul className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                return (
                  <li key={item.to}>
                    <NavLink to={{ pathname: item.to, search: keepAnalysisParam(location.search, item.to) }} end={item.to === '/'} onClick={onNavigate}
                      className={({ isActive }) => clsx('focus-ring relative flex items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-sm transition-colors',
                        isActive ? 'bg-[var(--accent-soft)] font-medium text-[var(--accent-text)]'
                          : 'text-[var(--text-secondary)] hover:bg-[var(--surface-2)] hover:text-[var(--text-primary)]')}>
                      {({ isActive }) => (
                        <>
                          {isActive && <span className="absolute inset-y-1.5 -left-2 w-1 rounded-r bg-[var(--accent)]" aria-hidden />}
                          <Icon className="size-4" aria-hidden strokeWidth={isActive ? 2 : 1.75} />
                          {item.label}
                        </>
                      )}
                    </NavLink>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
      <div className="border-t border-[var(--border)] p-3">
        <a href={urls.docs} target="_blank" rel="noreferrer" className="focus-ring flex items-center gap-2 rounded-md px-2 py-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]">
          <BookOpen className="size-3.5" aria-hidden /> API documentation
        </a>
      </div>
    </nav>
  );
}

const RESULT_PAGES = new Set(['/readiness', '/statistics', '/coverage', '/ml-utility', '/privacy', '/fairness', '/insights', '/reports']);

/** Keep the selected analysis when moving between result pages. */
function keepAnalysisParam(search: string, target: string): string {
  if (!RESULT_PAGES.has(target)) return '';
  const id = new URLSearchParams(search).get('analysis');
  return id ? `?analysis=${id}` : '';
}

/** Section › page trail in the header, so users always know where they are. */
function PageTrail() {
  const { pathname } = useLocation();
  for (const group of NAV_GROUPS) {
    const item = group.items.find((i) => (i.to === '/' ? pathname === '/' : pathname === i.to || pathname.startsWith(`${i.to}/`)));
    if (item) {
      return (
        <p className="min-w-0 flex-1 truncate text-sm">
          <span className="text-[var(--text-muted)]">{group.title}</span>
          <span className="mx-1.5 text-[var(--text-muted)]" aria-hidden>/</span>
          <span className="font-medium text-[var(--text-primary)]">{pathname === '/analyses/new' ? 'New analysis' : item.label}</span>
        </p>
      );
    }
  }
  return <div className="flex-1" />;
}

function HealthIndicator() {
  const health = useAsync(() => api.health(), []);
  const ok = health.data?.status === 'ok';
  const degraded = health.data?.status === 'degraded';
  const problem = degraded ? `Database: ${health.data?.database}; storage: ${health.data?.storage ?? 'unknown'}` : undefined;
  return (
    <span className="hidden items-center gap-1.5 text-xs text-[var(--text-muted)] sm:inline-flex" title={health.error?.message ?? problem ?? 'API reachable'}>
      <span className={clsx('size-2 rounded-full', health.loading ? 'bg-zinc-400' : ok ? 'bg-[var(--status-good)]' : degraded ? 'bg-[var(--status-warning)]' : 'bg-[var(--status-critical)]')} aria-hidden />
      {health.loading ? 'Connecting…' : ok ? `API v${health.data?.version}` : degraded ? 'API degraded' : 'API unreachable'}
    </span>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const { theme, toggle } = useTheme();
  const [open, setOpen] = useState(false);
  return (
    <div className="flex h-full">
      <aside className="hidden w-60 shrink-0 border-r border-[var(--border)] bg-[var(--surface-1)] lg:block">
        <Sidebar />
      </aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="absolute inset-0 bg-black/40" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-64 border-r border-[var(--border)] bg-[var(--surface-1)] shadow-xl">
            <button type="button" className="focus-ring absolute top-3.5 right-3 rounded p-1" onClick={() => setOpen(false)} aria-label="Close navigation"><X className="size-4" /></button>
            <Sidebar onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[var(--border)] bg-[var(--surface-1)]/85 px-4 backdrop-blur lg:px-6">
          <button type="button" className="focus-ring rounded p-1.5 lg:hidden" onClick={() => setOpen(true)} aria-label="Open navigation"><Menu className="size-5" /></button>
          <PageTrail />
          <div className="flex items-center gap-3">
            <HealthIndicator />
            <button type="button" onClick={toggle} className="focus-ring rounded-md p-2 text-[var(--text-secondary)] hover:bg-[var(--surface-2)]"
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}>
              {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
          </div>
        </header>
        <main className="min-w-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-7xl px-4 py-6 lg:px-8 lg:py-8">{children}</div>
        </main>
      </div>
    </div>
  );
}

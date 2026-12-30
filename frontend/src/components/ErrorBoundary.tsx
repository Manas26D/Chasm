import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RotateCw } from 'lucide-react';
import { buttonClass } from './ui/primitives';

/** A lazy page chunk that no longer exists on the server (typically after a redeploy). */
function isChunkLoadError(error: Error): boolean {
  return /dynamically imported module|Importing a module script failed|Loading chunk|Failed to fetch/i.test(error.message);
}

type Props = { children: ReactNode; resetKey: string };
type State = { error: Error | null; key: string };

/**
 * Catches render errors in a page so one broken view never blanks the whole application.
 * The boundary resets when `resetKey` (the route) changes, so navigating away recovers.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null, key: this.props.resetKey };

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error };
  }

  static getDerivedStateFromProps(props: Props, state: State): Partial<State> | null {
    return props.resetKey !== state.key ? { error: null, key: props.resetKey } : null;
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // Development aid only: the browser console, never a remote service.
    console.error('Page render failed', error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const stale = isChunkLoadError(error);
    return (
      <div role="alert" className="mx-auto mt-12 max-w-lg rounded-lg border border-[var(--border)] bg-[var(--surface-1)] p-6 text-center">
        <AlertTriangle aria-hidden className="mx-auto mb-3 h-8 w-8" style={{ color: 'var(--status-serious)' }} />
        <h2 className="text-base font-semibold">{stale ? 'Chasm was updated' : 'This page could not be displayed'}</h2>
        <p className="mt-2 text-sm text-[var(--text-secondary)]">
          {stale
            ? 'A newer version is available. Reload to continue; your datasets and analyses are kept on the server.'
            : 'An unexpected error occurred while rendering this view. Your data and results are unaffected. Try again, or open another page.'}
        </p>
        {!stale && <p className="mt-3 break-words font-mono text-xs text-[var(--text-muted)]">{error.message}</p>}
        <div className="mt-5 flex justify-center gap-2">
          {stale ? (
            <button type="button" className={buttonClass('primary')} onClick={() => window.location.reload()}>
              <RotateCw aria-hidden className="h-4 w-4" /> Reload
            </button>
          ) : (
            <button type="button" className={buttonClass('primary')} onClick={() => this.setState({ error: null })}>
              <RotateCw aria-hidden className="h-4 w-4" /> Try again
            </button>
          )}
        </div>
      </div>
    );
  }
}

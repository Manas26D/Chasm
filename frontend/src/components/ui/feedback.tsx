import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Button } from './primitives';

// ---------------------------------------------------------------- Toasts
type ToastTone = 'success' | 'error' | 'info';
interface Toast { id: number; tone: ToastTone; title: string; message?: string }
interface ToastApi { push: (tone: ToastTone, title: string, message?: string) => void }

const ToastContext = createContext<ToastApi | null>(null);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const nextId = useRef(1);
  const dismiss = useCallback((id: number) => setToasts((all) => all.filter((t) => t.id !== id)), []);
  const push = useCallback((tone: ToastTone, title: string, message?: string) => {
    const id = nextId.current++;
    setToasts((all) => [...all.slice(-3), { id, tone, title, message }]);
    window.setTimeout(() => dismiss(id), tone === 'error' ? 8000 : 4500);
  }, [dismiss]);
  const api = useMemo(() => ({ push }), [push]);
  const icons = { success: CheckCircle2, error: AlertCircle, info: Info };
  const colors = { success: 'var(--status-good)', error: 'var(--status-critical)', info: 'var(--text-muted)' };

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed right-4 bottom-4 z-50 flex w-[22rem] max-w-[calc(100vw-2rem)] flex-col gap-2">
        {toasts.map((toast) => {
          const Icon = icons[toast.tone];
          return (
            <div key={toast.id} role={toast.tone === 'error' ? 'alert' : 'status'}
              className="pointer-events-auto flex items-start gap-2.5 rounded-lg border border-[var(--border)] bg-[var(--surface-1)] p-3 text-sm shadow-lg">
              <Icon className="mt-0.5 size-4 shrink-0" style={{ color: colors[toast.tone] }} aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="font-medium">{toast.title}</p>
                {toast.message && <p className="mt-0.5 break-words text-[var(--text-secondary)]">{toast.message}</p>}
              </div>
              <button type="button" onClick={() => dismiss(toast.id)} className="focus-ring rounded text-[var(--text-muted)] hover:text-[var(--text-primary)]" aria-label="Dismiss notification">
                <X className="size-4" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast(): ToastApi {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error('useToast must be used inside ToastProvider');
  return ctx;
}

// ---------------------------------------------------------------- Confirmation dialog
export function ConfirmDialog({ open, title, description, confirmLabel = 'Confirm', danger, busy, onConfirm, onCancel }: {
  open: boolean; title: string; description: ReactNode; confirmLabel?: string; danger?: boolean; busy?: boolean;
  onConfirm: () => void; onCancel: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      if (typeof dialog.showModal === 'function') dialog.showModal();
      else dialog.setAttribute('open', '');
    } else if (!open && dialog.open) {
      if (typeof dialog.close === 'function') dialog.close();
      else dialog.removeAttribute('open');
    }
  }, [open]);
  return (
    <dialog ref={ref} onCancel={(e) => { e.preventDefault(); onCancel(); }} aria-labelledby="confirm-title"
      className="m-auto w-[28rem] max-w-[calc(100vw-2rem)] rounded-lg border border-[var(--border)] bg-[var(--surface-1)] p-0 text-[var(--text-primary)] shadow-xl backdrop:bg-black/40">
      {open && (
        <div className="p-5">
          <h2 id="confirm-title" className="text-base font-semibold">{title}</h2>
          <div className="mt-2 text-sm text-[var(--text-secondary)]">{description}</div>
          <div className="mt-5 flex justify-end gap-2">
            <Button onClick={onCancel} disabled={busy}>Cancel</Button>
            <Button variant={danger ? 'danger' : 'primary'} onClick={onConfirm} loading={busy}>{confirmLabel}</Button>
          </div>
        </div>
      )}
    </dialog>
  );
}

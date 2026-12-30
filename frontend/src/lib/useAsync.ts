import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ApiError } from '../api/client';

export interface AsyncState<T> {
  data: T | undefined;
  error: ApiError | undefined;
  loading: boolean;
  reload: () => Promise<void>;
  setData: (value: T) => void;
}

function toApiError(err: unknown): ApiError {
  return err instanceof ApiError ? err : new ApiError(0, 'client_error', (err as Error).message);
}

/**
 * Load data from the API; re-runs when `deps` change. Errors are kept, never swallowed.
 *
 * `loading` is derived (has the current `deps` key settled? is a manual reload in flight?) so the
 * effect never sets state synchronously. Previous data stays visible while new data loads.
 */
export function useAsync<T>(loader: () => Promise<T>, deps: unknown[], enabled = true): AsyncState<T> {
  const key = JSON.stringify(deps);
  const [data, setData] = useState<T>();
  const [failure, setFailure] = useState<{ key: string; error: ApiError }>();
  const [settledKey, setSettledKey] = useState<string | null>(null);
  const [reloads, setReloads] = useState(0);
  const latest = useRef(0);
  const loaderRef = useRef(loader);
  const keyRef = useRef(key);
  useLayoutEffect(() => {
    loaderRef.current = loader;
    keyRef.current = key;
  });

  const fetchFor = useCallback(async (forKey: string) => {
    const ticket = ++latest.current;
    try {
      const value = await loaderRef.current();
      if (ticket === latest.current) {
        setData(value);
        setFailure(undefined);
      }
    } catch (err) {
      if (ticket === latest.current) setFailure({ key: forKey, error: toApiError(err) });
    } finally {
      if (ticket === latest.current) setSettledKey(forKey);
    }
  }, []);

  useEffect(() => {
    if (enabled) void fetchFor(key);
  }, [key, enabled, fetchFor]);

  const reload = useCallback(async () => {
    setReloads((n) => n + 1);
    try {
      await fetchFor(keyRef.current);
    } finally {
      setReloads((n) => n - 1);
    }
  }, [fetchFor]);

  const loading = enabled && (settledKey !== key || reloads > 0);
  const error = failure && failure.key === key && reloads === 0 ? failure.error : undefined;
  return { data, error, loading, reload, setData };
}

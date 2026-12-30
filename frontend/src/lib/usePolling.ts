import { useEffect, useLayoutEffect, useRef } from 'react';

/** Call `tick` every `intervalMs` while `active` is true. */
export function usePolling(tick: () => void | Promise<void>, active: boolean, intervalMs = 1500): void {
  const tickRef = useRef(tick);
  useLayoutEffect(() => {
    tickRef.current = tick;
  });
  useEffect(() => {
    if (!active) return;
    const handle = window.setInterval(() => void tickRef.current(), intervalMs);
    return () => window.clearInterval(handle);
  }, [active, intervalMs]);
}

import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';

type Theme = 'light' | 'dark';
const STORAGE_KEY = 'chasm.theme';

interface ThemeContextValue {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  toggle: () => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

function initialTheme(): Theme {
  if (typeof document !== 'undefined' && document.documentElement.classList.contains('dark')) return 'dark';
  return 'light';
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(initialTheme);
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      /* storage unavailable (private mode) — theme still applies for this session */
    }
  }, [theme]);
  const setTheme = useCallback((next: Theme) => setThemeState(next), []);
  const toggle = useCallback(() => setThemeState((t) => (t === 'dark' ? 'light' : 'dark')), []);
  const value = useMemo(() => ({ theme, setTheme, toggle }), [theme, setTheme, toggle]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used inside ThemeProvider');
  return ctx;
}

/** Chart colours as concrete hex values (SVG attributes), selected per theme. */
export function useChartColors() {
  const { theme } = useTheme();
  return theme === 'dark'
    ? {
        real: '#338ced', synthetic: '#e76624', combined: '#00a888', grid: '#303030', axis: '#474747',
        text: '#9c9c9c', textStrong: '#efefef', surface: '#161618', neutral: '#383838', critical: '#dc3c3d', accent: '#a78bfa',
      }
    : {
        real: '#257de0', synthetic: '#f47230', combined: '#00b894', grid: '#e7e7e7', axis: '#c2c2c2',
        text: '#666666', textStrong: '#191919', surface: '#ffffff', neutral: '#efefef', critical: '#dc3c3d', accent: '#7c3aed',
      };
}

export type ChartColors = ReturnType<typeof useChartColors>;

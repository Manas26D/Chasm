import { lazy, Suspense } from 'react';
import { Route, Routes, useLocation } from 'react-router-dom';
import { ErrorBoundary } from './components/ErrorBoundary';
import { AppShell } from './components/layout/AppShell';
import { EmptyState, LinkButton, Spinner } from './components/ui/primitives';

const page = <K extends string>(loader: () => Promise<Record<K, React.ComponentType>>, name: K) =>
  lazy(() => loader().then((m) => ({ default: m[name] })));

const DashboardPage = page(() => import('./pages/DashboardPage'), 'DashboardPage');
const DatasetsPage = page(() => import('./pages/DatasetsPage'), 'DatasetsPage');
const ProfilingPage = page(() => import('./pages/ProfilingPage'), 'ProfilingPage');
const AnalysesPage = page(() => import('./pages/AnalysesPage'), 'AnalysesPage');
const NewAnalysisPage = page(() => import('./pages/NewAnalysisPage'), 'NewAnalysisPage');
const ReadinessPage = page(() => import('./pages/ReadinessPage'), 'ReadinessPage');
const StatisticsPage = page(() => import('./pages/StatisticsPage'), 'StatisticsPage');
const CoveragePage = page(() => import('./pages/CoveragePage'), 'CoveragePage');
const MlUtilityPage = page(() => import('./pages/MlUtilityPage'), 'MlUtilityPage');
const PrivacyPage = page(() => import('./pages/PrivacyPage'), 'PrivacyPage');
const FairnessPage = page(() => import('./pages/FairnessPage'), 'FairnessPage');
const InsightsPage = page(() => import('./pages/InsightsPage'), 'InsightsPage');
const GeneratorPage = page(() => import('./pages/GeneratorPage'), 'GeneratorPage');
const ReportsPage = page(() => import('./pages/ReportsPage'), 'ReportsPage');
const SettingsPage = page(() => import('./pages/SettingsPage'), 'SettingsPage');

function NotFound() {
  return <EmptyState title="Page not found" description="This address does not exist in Chasm." action={<LinkButton to="/" variant="primary">Go to the dashboard</LinkButton>} />;
}

export function App() {
  const { pathname } = useLocation();
  return (
    <AppShell>
      <ErrorBoundary resetKey={pathname}>
        <Suspense fallback={<Spinner />}>
          <Routes>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/datasets" element={<DatasetsPage />} />
            <Route path="/profiling" element={<ProfilingPage />} />
            <Route path="/analyses" element={<AnalysesPage />} />
            <Route path="/analyses/new" element={<NewAnalysisPage />} />
            <Route path="/readiness" element={<ReadinessPage />} />
            <Route path="/statistics" element={<StatisticsPage />} />
            <Route path="/coverage" element={<CoveragePage />} />
            <Route path="/ml-utility" element={<MlUtilityPage />} />
            <Route path="/privacy" element={<PrivacyPage />} />
            <Route path="/fairness" element={<FairnessPage />} />
            <Route path="/insights" element={<InsightsPage />} />
            <Route path="/generator" element={<GeneratorPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </Suspense>
      </ErrorBoundary>
    </AppShell>
  );
}

import { lazy, Suspense } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { I18nProvider } from '@/i18n/I18nContext'
import { AuthGate } from '@/components/layout/AuthGate'
import { ConsoleLayout } from '@/components/layout/ConsoleLayout'
import { ErrorBoundary } from '@/components/layout/ErrorBoundary'
import { ToastProvider } from '@/components/ui/Toast'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 2000,
    },
  },
})

const NewJobWizard = lazy(() =>
  import('@/views/wizard/NewJobWizard').then((m) => ({ default: m.NewJobWizard }))
)
const MissionControl = lazy(() =>
  import('@/views/mission-control/MissionControl').then((m) => ({ default: m.MissionControl }))
)
const QualityGateView = lazy(() =>
  import('@/views/quality-gate/QualityGateView').then((m) => ({ default: m.QualityGateView }))
)
const LanguageAssetsView = lazy(() =>
  import('@/views/language-assets/LanguageAssetsView').then((m) => ({
    default: m.LanguageAssetsView,
  }))
)
const SystemDoctorView = lazy(() =>
  import('@/views/doctor/SystemDoctorView').then((m) => ({ default: m.SystemDoctorView }))
)
const ReviewWorkbench = lazy(() =>
  import('@/views/review/ReviewWorkbench').then((m) => ({ default: m.ReviewWorkbench }))
)

function RouteBoundary({ children }: { children: React.ReactNode }) {
  const { pathname } = useLocation()
  return <ErrorBoundary key={pathname}>{children}</ErrorBoundary>
}

function RouteFallback() {
  return (
    <div
      className="flex flex-1 items-center justify-center p-8"
      aria-busy="true"
      aria-live="polite"
    >
      <div className="size-5 animate-spin rounded-full border-2 border-border border-t-primary" />
    </div>
  )
}

function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<Navigate to="/wizard" replace />} />
      <Route path="/wizard" element={<NewJobWizard />} />
      <Route path="/jobs" element={<MissionControl />} />
      <Route path="/jobs/:jobId" element={<MissionControl />} />
      <Route path="/jobs/:jobId/quality" element={<QualityGateView />} />
      <Route path="/jobs/:jobId/review" element={<ReviewWorkbench />} />
      <Route path="/assets" element={<LanguageAssetsView />} />
      <Route path="/system" element={<SystemDoctorView />} />
      <Route path="*" element={<Navigate to="/wizard" replace />} />
    </Routes>
  )
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <I18nProvider>
        <ToastProvider>
          <BrowserRouter>
            <AuthGate>
              <ConsoleLayout>
                <RouteBoundary>
                  <Suspense fallback={<RouteFallback />}>
                    <AppRoutes />
                  </Suspense>
                </RouteBoundary>
              </ConsoleLayout>
            </AuthGate>
          </BrowserRouter>
        </ToastProvider>
      </I18nProvider>
    </QueryClientProvider>
  )
}

export default App

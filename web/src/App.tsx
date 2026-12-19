import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { DoctorView } from './views/DoctorView'
import { GlossaryView } from './views/GlossaryView'
import { JobDetailView } from './views/JobDetailView'
import { JobsView } from './views/JobsView'
import { ReviewView } from './views/ReviewView'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 2000,
    },
  },
})

function NavItem({ to, label }: { to: string; label: string }) {
  return (
    <NavLink
      to={to}
      className={({ isActive }) =>
        `rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
          isActive ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:bg-secondary'
        }`
      }
    >
      {label}
    </NavLink>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <div className="min-h-screen bg-background text-foreground">
          <header className="sticky top-0 z-10 border-b border-border bg-card/90 backdrop-blur">
            <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3">
              <div className="flex items-center gap-3">
                <span className="text-sm font-bold tracking-tight">UBT</span>
                <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
                  Book Compiler
                </span>
              </div>
              <nav className="flex items-center gap-1">
                <NavItem to="/jobs" label="Jobs" />
                <NavItem to="/glossary" label="Glossary" />
                <NavItem to="/doctor" label="Doctor" />
              </nav>
            </div>
          </header>

          <main className="mx-auto max-w-6xl px-6 py-6">
            <Routes>
              <Route path="/" element={<Navigate to="/jobs" replace />} />
              <Route path="/jobs" element={<JobsView />} />
              <Route path="/jobs/:jobId" element={<JobDetailView />} />
              <Route path="/jobs/:jobId/review" element={<ReviewView />} />
              <Route path="/glossary" element={<GlossaryView />} />
              <Route path="/doctor" element={<DoctorView />} />
            </Routes>
          </main>
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  )
}

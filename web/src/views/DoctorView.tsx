import { CheckCircle2, KeyRound, XCircle } from 'lucide-react'
import { useDoctor } from '../queries/useUbtQueries'
import { useUiStore } from '../store/uiStore'

export function DoctorView() {
  const { data, isLoading, error } = useDoctor()
  const apiToken = useUiStore((s) => s.apiToken)
  const setApiToken = useUiStore((s) => s.setApiToken)

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <KeyRound className="h-4 w-4 text-primary" />
          <h2 className="text-base font-semibold">API Access Token (Optional)</h2>
        </div>
        <p className="mb-2 text-xs text-muted-foreground">
          Only needed when the server is started with <code>UBT_API_TOKEN</code> /{' '}
          <code>--auth-token</code>. Stored in sessionStorage only.
        </p>
        <input
          type="password"
          value={apiToken}
          onChange={(e) => setApiToken(e.target.value)}
          placeholder="Bearer token"
          className="w-full max-w-md rounded-md border border-input bg-background px-3 py-1.5 text-sm"
        />
      </section>

      <section className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <h2 className="mb-3 text-base font-semibold">
          Runtime Doctor {data ? `(UBT v${data.version})` : ''}
        </h2>
        {isLoading && <p className="text-sm text-muted-foreground">Probing runtime…</p>}
        {error && <p className="text-sm text-destructive">{error.message}</p>}
        {data && (
          <div className="divide-y divide-border rounded-lg border border-border">
            {data.checks.map((c) => (
              <div key={c.name} className="flex items-center justify-between px-4 py-2.5 text-sm">
                <div className="flex items-center gap-2">
                  {c.ok ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  ) : (
                    <XCircle className="h-4 w-4 text-destructive" />
                  )}
                  <span className="font-mono text-xs font-medium">{c.name}</span>
                </div>
                <span className="text-xs text-muted-foreground">{c.detail}</span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}

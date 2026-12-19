import { useState, type FormEvent } from 'react'
import { Plus, Trash2 } from 'lucide-react'
import { useDeleteGlossary, useGlossaries, useUpsertGlossary } from '../queries/useUbtQueries'

export function GlossaryView() {
  const { data: terms = [], isLoading } = useGlossaries()
  const upsert = useUpsertGlossary()
  const remove = useDeleteGlossary()

  const [sourceTerm, setSourceTerm] = useState('')
  const [targetTerm, setTargetTerm] = useState('')
  const [scope, setScope] = useState('global')
  const [strict, setStrict] = useState(true)

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!sourceTerm.trim() || !targetTerm.trim()) return
    upsert.mutate(
      { scope, source_term: sourceTerm.trim(), target_term: targetTerm.trim(), strict },
      {
        onSuccess: () => {
          setSourceTerm('')
          setTargetTerm('')
        },
      },
    )
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <h2 className="mb-3 text-base font-semibold">Add / Update Glossary Term</h2>
        <form onSubmit={handleSubmit} className="grid gap-3 md:grid-cols-5">
          <input
            value={sourceTerm}
            onChange={(e) => setSourceTerm(e.target.value)}
            placeholder="Source term (e.g. Self-attention)"
            className="rounded-md border border-input bg-background px-2.5 py-1.5 text-sm"
          />
          <input
            value={targetTerm}
            onChange={(e) => setTargetTerm(e.target.value)}
            placeholder="Target term (e.g. 自注意力)"
            className="rounded-md border border-input bg-background px-2.5 py-1.5 text-sm"
          />
          <input
            value={scope}
            onChange={(e) => setScope(e.target.value)}
            placeholder="Scope (global or job_id)"
            className="rounded-md border border-input bg-background px-2.5 py-1.5 text-sm"
          />
          <label className="flex items-center gap-2 text-xs text-muted-foreground">
            <input type="checkbox" checked={strict} onChange={(e) => setStrict(e.target.checked)} />
            Strict gate enforcement
          </label>
          <button
            type="submit"
            disabled={upsert.isPending}
            className="inline-flex items-center justify-center gap-1 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground"
          >
            <Plus className="h-3.5 w-3.5" /> Save Term
          </button>
        </form>
      </section>

      <section className="rounded-xl border border-border bg-card shadow-sm">
        <div className="border-b border-border px-5 py-3.5">
          <h3 className="text-sm font-semibold">Terms ({terms.length})</h3>
        </div>
        {isLoading && <p className="p-5 text-sm text-muted-foreground">Loading…</p>}
        <div className="divide-y divide-border">
          {terms.map((t) => (
            <div key={t.id} className="flex items-center justify-between px-5 py-3 text-sm">
              <div>
                <span className="font-medium">{t.source_term}</span> →{' '}
                <span className="font-medium text-primary">{t.target_term}</span>
                <span className="ml-2 text-xs text-muted-foreground">
                  [{t.scope}] {t.strict ? 'STRICT' : 'PREFER'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => remove.mutate(t.id)}
                className="rounded-md p-1.5 text-muted-foreground hover:bg-secondary hover:text-destructive"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}

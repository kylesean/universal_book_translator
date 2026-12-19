import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Check, Save } from 'lucide-react'
import type { BlockRecord } from '../api/client'
import { useEditBlock, useJobBlocks, useJobIssues } from '../queries/useUbtQueries'
import { type BlockFilter, useUiStore } from '../store/uiStore'

export function ReviewView() {
  const { jobId = '' } = useParams()
  const blockFilter = useUiStore((s) => s.blockFilter)
  const setBlockFilter = useUiStore((s) => s.setBlockFilter)

  const { data: blocks = [], isLoading } = useJobBlocks(jobId, blockFilter)
  const { data: issues = [] } = useJobIssues(jobId)
  const editMutation = useEditBlock(jobId)

  const [drafts, setDrafts] = useState<Record<string, string>>({})

  const issuesByBlock = new Map<string, string[]>()
  for (const iss of issues) {
    if (!iss.block_id) continue
    const list = issuesByBlock.get(iss.block_id) ?? []
    list.push(`[${iss.gate}] ${iss.message}`)
    issuesByBlock.set(iss.block_id, list)
  }

  const handleSave = (blk: BlockRecord) => {
    const nextText = drafts[blk.block_id] ?? blk.translated_text ?? ''
    editMutation.mutate(
      { blockId: blk.block_id, translatedText: nextText },
      {
        onSuccess: () => {
          setDrafts((prev) => {
            const next = { ...prev }
            delete next[blk.block_id]
            return next
          })
        },
      },
    )
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-5 py-3.5 shadow-sm">
        <div className="flex items-center gap-3">
          <Link to={`/jobs/${jobId}`} className="text-xs text-muted-foreground hover:underline">
            ← Back to Job
          </Link>
          <h2 className="text-sm font-semibold">Review Workbench ({blocks.length} blocks)</h2>
        </div>

        <div className="flex items-center gap-1.5">
          {(['all', 'needs_review', 'pending', 'verified'] as BlockFilter[]).map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setBlockFilter(f)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                blockFilter === f
                  ? 'bg-primary text-primary-foreground'
                  : 'border border-border hover:bg-secondary'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {isLoading && <p className="text-sm text-muted-foreground">Loading blocks…</p>}

      <div className="space-y-3">
        {blocks.map((blk) => {
          const val = drafts[blk.block_id] ?? blk.translated_text ?? ''
          const blkIssues = issuesByBlock.get(blk.block_id) ?? []
          const isDirty = drafts[blk.block_id] !== undefined && drafts[blk.block_id] !== (blk.translated_text ?? '')
          return (
            <div key={blk.block_id} className="rounded-xl border border-border bg-card p-4 shadow-sm">
              <div className="mb-2 flex items-center justify-between text-xs text-muted-foreground">
                <span className="font-mono">
                  {blk.block_id} · {blk.block_type} · rev {blk.revision}
                </span>
                <span className="rounded-full border border-border bg-secondary px-2 py-0.5 font-medium text-foreground">
                  {blk.status}
                </span>
              </div>
              <div className="grid gap-3 md:grid-cols-2">
                <pre className="whitespace-pre-wrap rounded-md bg-secondary/40 p-3 font-sans text-xs leading-relaxed">
                  {blk.source_text}
                </pre>
                <div className="space-y-2">
                  <textarea
                    value={val}
                    disabled={!blk.translatable}
                    onChange={(e) =>
                      setDrafts((prev) => ({ ...prev, [blk.block_id]: e.target.value }))
                    }
                    rows={Math.max(3, Math.min(10, Math.ceil(val.length / 60)))}
                    className="w-full rounded-md border border-input bg-background p-2.5 text-xs leading-relaxed"
                  />
                  {blk.translatable && (
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-muted-foreground">
                        {isDirty ? 'Unsaved edits' : blk.status === 'verified' ? 'Verified' : ''}
                      </span>
                      <button
                        type="button"
                        disabled={editMutation.isPending}
                        onClick={() => handleSave(blk)}
                        className="inline-flex items-center gap-1 rounded-md bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground"
                      >
                        {isDirty ? <Save className="h-3 w-3" /> : <Check className="h-3 w-3" />}
                        Save & Verify
                      </button>
                    </div>
                  )}
                </div>
              </div>
              {blkIssues.length > 0 && (
                <div className="mt-2 rounded-md bg-destructive/10 px-3 py-2 text-xs text-destructive">
                  {blkIssues.join(' · ')}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

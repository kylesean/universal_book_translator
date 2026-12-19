import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, Download, FileOutput, Play } from 'lucide-react'
import { api, type ExportFormat, type LayoutVariant } from '../api/client'
import { useExportJob, useJobIssues, useJobSummary, useRunJob } from '../queries/useUbtQueries'

export function JobDetailView() {
  const { jobId = '' } = useParams()
  const { data: summary, isLoading, error } = useJobSummary(jobId)
  const { data: issues = [] } = useJobIssues(jobId)
  const runMutation = useRunJob(jobId)
  const exportMutation = useExportJob(jobId)

  const [exportFormat, setExportFormat] = useState<ExportFormat>('pdf')
  const [layout, setLayout] = useState<LayoutVariant>('single')
  const [allowIssues, setAllowIssues] = useState(false)

  if (isLoading) return <p className="text-sm text-muted-foreground">Loading job…</p>
  if (error || !summary) {
    return <p className="text-sm text-destructive">{error?.message ?? 'Job not found'}</p>
  }

  const pct =
    summary.translatable_blocks > 0
      ? Math.round((summary.verified_blocks / summary.translatable_blocks) * 100)
      : 100

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-border bg-card p-5 shadow-sm">
        <div>
          <h2 className="text-lg font-semibold">{summary.job.title}</h2>
          <p className="mt-1 text-xs text-muted-foreground">
            <span className="font-mono">{summary.job.job_id}</span> · {summary.job.source_format.toUpperCase()} →{' '}
            {summary.job.target_lang} · status: <strong>{summary.job.status}</strong>
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => runMutation.mutate(false)}
            disabled={runMutation.isPending}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground"
          >
            <Play className="h-3.5 w-3.5" /> Run LLM Worker
          </button>
          <button
            type="button"
            onClick={() => runMutation.mutate(true)}
            disabled={runMutation.isPending}
            className="rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary"
          >
            Dry-run
          </button>
          <Link
            to={`/jobs/${jobId}/review`}
            className="rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary"
          >
            Open Review Workbench
          </Link>
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-4">
        <MetricCard label="Verified Blocks" value={`${summary.verified_blocks}/${summary.translatable_blocks} (${pct}%)`} />
        <MetricCard label="Work Units" value={`${summary.completed_work_units}/${summary.total_work_units}`} />
        <MetricCard label="Needs Review" value={String(summary.needs_review_blocks)} />
        <MetricCard
          label="Open Gate Issues"
          value={`${summary.open_critical_issues} critical / ${summary.open_major_issues} major`}
        />
      </div>

      <section className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <FileOutput className="h-4 w-4 text-primary" />
          <h3 className="text-sm font-semibold">Compile & Export Deliverable</h3>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs text-muted-foreground">
            Format
            <select
              value={exportFormat}
              onChange={(e) => setExportFormat(e.target.value as ExportFormat)}
              className="mt-1 block rounded-md border border-input bg-background px-2.5 py-1.5 text-sm text-foreground"
            >
              <option value="pdf">PDF (Typst)</option>
              <option value="epub">EPUB 3</option>
              <option value="html">HTML5 Reader</option>
              <option value="markdown">Markdown</option>
              <option value="docx">DOCX</option>
            </select>
          </label>
          <label className="text-xs text-muted-foreground">
            Layout
            <select
              value={layout}
              onChange={(e) => setLayout(e.target.value as LayoutVariant)}
              className="mt-1 block rounded-md border border-input bg-background px-2.5 py-1.5 text-sm text-foreground"
            >
              <option value="single">Single Column</option>
              <option value="two-col">Two-Column Academic</option>
              <option value="bilingual">Bilingual Side-by-Side</option>
            </select>
          </label>
          <label className="flex items-center gap-1.5 pb-2 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={allowIssues}
              onChange={(e) => setAllowIssues(e.target.checked)}
            />
            Allow open issues
          </label>
          <button
            type="button"
            disabled={exportMutation.isPending}
            onClick={() => exportMutation.mutate({ export_format: exportFormat, layout, allow_issues: allowIssues })}
            className="rounded-md bg-primary px-3.5 py-1.5 text-sm font-medium text-primary-foreground disabled:opacity-50"
          >
            {exportMutation.isPending ? 'Compiling…' : 'Export'}
          </button>
        </div>
        {exportMutation.error && (
          <p className="mt-2 text-xs text-destructive">{exportMutation.error.message}</p>
        )}

        {summary.artifacts.length > 0 && (
          <div className="mt-4 divide-y divide-border rounded-lg border border-border">
            {summary.artifacts.map((art) => (
              <div key={art.artifact_id} className="flex items-center justify-between px-4 py-2.5 text-xs">
                <div>
                  <span className="font-medium uppercase">{art.format}</span> · {art.layout_variant} ·{' '}
                  <span className="text-muted-foreground">{(art.size_bytes / 1024).toFixed(1)} KB</span>
                </div>
                <a
                  href={api.artifactUrl(jobId, art.artifact_id)}
                  className="inline-flex items-center gap-1 font-medium text-primary hover:underline"
                >
                  <Download className="h-3.5 w-3.5" /> Download
                </a>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          {issues.length === 0 ? (
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
          ) : (
            <AlertTriangle className="h-4 w-4 text-amber-600" />
          )}
          <h3 className="text-sm font-semibold">Hard-Invariant Gate Findings ({issues.length})</h3>
        </div>
        {issues.length === 0 ? (
          <p className="text-xs text-muted-foreground">All hard-invariant gates are passing.</p>
        ) : (
          <ul className="space-y-2 text-xs">
            {issues.map((issue) => (
              <li key={issue.id} className="rounded-md border border-border bg-secondary/50 px-3 py-2">
                <span className="font-mono font-semibold uppercase">{issue.severity}</span> ·{' '}
                <span className="font-mono">{issue.gate}</span>
                {issue.block_id ? ` (${issue.block_id})` : ''}: {issue.message}
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-border bg-card p-4 shadow-sm">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="mt-1 text-base font-semibold">{value}</div>
    </div>
  )
}

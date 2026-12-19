import { useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { BookOpen, FileUp, Play, Trash2 } from 'lucide-react'
import type { PdfParserMode } from '../api/client'
import { useDeleteJob, useJobs, useUploadJob } from '../queries/useUbtQueries'

export function JobsView() {
  const { data: jobs = [], isLoading, error } = useJobs()
  const uploadMutation = useUploadJob()
  const deleteMutation = useDeleteJob()

  const [file, setFile] = useState<File | null>(null)
  const [targetLang, setTargetLang] = useState('zh')
  const [profile, setProfile] = useState('general')
  const [pdfParser, setPdfParser] = useState<PdfParserMode>('auto')
  const [runLlm, setRunLlm] = useState(true)
  const [dryRun, setDryRun] = useState(false)

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!file) return
    uploadMutation.mutate(
      { file, targetLang, profile, pdfParser, runLlm, dryRun },
      { onSuccess: () => setFile(null) },
    )
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <div className="mb-4 flex items-center gap-2">
          <FileUp className="h-4 w-4 text-primary" />
          <h2 className="text-base font-semibold">New Translation Job</h2>
        </div>

        <form onSubmit={handleSubmit} className="grid gap-4 md:grid-cols-6">
          <label className="md:col-span-2 block text-xs font-medium text-muted-foreground">
            Book File (PDF / EPUB / DOCX / HTML / MD)
            <input
              type="file"
              accept=".pdf,.epub,.docx,.html,.htm,.xhtml,.md,.markdown,.txt"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="mt-1 block w-full rounded-md border border-input bg-background px-2.5 py-1.5 text-sm text-foreground"
            />
          </label>

          <label className="block text-xs font-medium text-muted-foreground">
            Target Language
            <input
              value={targetLang}
              onChange={(e) => setTargetLang(e.target.value)}
              className="mt-1 block w-full rounded-md border border-input bg-background px-2.5 py-1.5 text-sm text-foreground"
              placeholder="zh"
            />
          </label>

          <label className="block text-xs font-medium text-muted-foreground">
            PDF Parser
            <select
              value={pdfParser}
              onChange={(e) => setPdfParser(e.target.value as PdfParserMode)}
              className="mt-1 block w-full rounded-md border border-input bg-background px-2.5 py-1.5 text-sm text-foreground"
            >
              <option value="auto">auto</option>
              <option value="pymupdf">pymupdf</option>
              <option value="vlm">vlm</option>
              <option value="docling">docling</option>
            </select>
          </label>

          <label className="block text-xs font-medium text-muted-foreground">
            Style Profile
            <select
              value={profile}
              onChange={(e) => setProfile(e.target.value)}
              className="mt-1 block w-full rounded-md border border-input bg-background px-2.5 py-1.5 text-sm text-foreground"
            >
              <option value="general">general</option>
              <option value="academic">academic</option>
              <option value="technical">technical</option>
              <option value="literary">literary</option>
            </select>
          </label>

          <div className="flex flex-col justify-end gap-2">
            <div className="flex items-center gap-3 text-xs text-muted-foreground">
              <label className="flex items-center gap-1">
                <input type="checkbox" checked={runLlm} onChange={(e) => setRunLlm(e.target.checked)} />
                Auto LLM
              </label>
              <label className="flex items-center gap-1">
                <input type="checkbox" checked={dryRun} onChange={(e) => setDryRun(e.target.checked)} />
                Dry-run
              </label>
            </div>
            <button
              type="submit"
              disabled={!file || uploadMutation.isPending}
              className="inline-flex items-center justify-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {uploadMutation.isPending ? 'Creating…' : 'Create Job'}
            </button>
          </div>
        </form>

        {uploadMutation.error && (
          <p className="mt-3 text-xs text-destructive">{uploadMutation.error.message}</p>
        )}
      </section>

      <section className="rounded-xl border border-border bg-card shadow-sm">
        <div className="flex items-center justify-between border-b border-border px-5 py-3.5">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-primary" />
            <h2 className="text-base font-semibold">Jobs ({jobs.length})</h2>
          </div>
        </div>

        {isLoading && <p className="p-5 text-sm text-muted-foreground">Loading jobs…</p>}
        {error && <p className="p-5 text-sm text-destructive">{error.message}</p>}

        {!isLoading && jobs.length === 0 && (
          <p className="p-5 text-sm text-muted-foreground">
            No translation jobs yet. Upload a book above or call <code>ubt translate</code> / MCP.
          </p>
        )}

        <div className="divide-y divide-border">
          {jobs.map((job) => (
            <div key={job.job_id} className="flex items-center justify-between gap-4 px-5 py-3.5">
              <div className="min-w-0">
                <Link
                  to={`/jobs/${job.job_id}`}
                  className="block truncate text-sm font-medium text-foreground hover:underline"
                >
                  {job.title}
                </Link>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  <span className="font-mono">{job.job_id}</span> · {job.source_format.toUpperCase()} →{' '}
                  {job.target_lang} · {job.profile}
                </p>
              </div>
              <div className="flex items-center gap-3">
                <span className="rounded-full border border-border bg-secondary px-2.5 py-0.5 text-xs font-medium">
                  {job.status}
                </span>
                <Link
                  to={`/jobs/${job.job_id}/review`}
                  className="rounded-md border border-border px-2.5 py-1 text-xs font-medium hover:bg-secondary"
                >
                  Review
                </Link>
                <button
                  type="button"
                  onClick={() => deleteMutation.mutate(job.job_id)}
                  className="rounded-md p-1.5 text-muted-foreground hover:bg-secondary hover:text-destructive"
                  title="Delete job"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}

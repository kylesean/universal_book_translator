/**
 * Typed UBT REST client speaking exclusively to ``/api``.
 */

import { useUiStore } from '../store/uiStore'

export type ExportFormat = 'pdf' | 'epub' | 'html' | 'markdown' | 'docx'
export type LayoutVariant = 'single' | 'two-col' | 'bilingual'
export type PdfParserMode = 'auto' | 'pymupdf' | 'vlm' | 'docling'

export interface JobRecord {
  job_id: string
  status: string
  title: string
  source_path: string
  source_sha256: string
  source_format: string
  source_lang: string | null
  target_lang: string
  profile: string
  created_at: string
  updated_at: string
}

export interface ArtifactRecord {
  artifact_id: string
  job_id: string
  format: string
  layout_variant: string
  path: string
  sha256: string
  size_bytes: number
  created_at: string
}

export interface JobSummary {
  job: JobRecord
  total_blocks: number
  translatable_blocks: number
  verified_blocks: number
  needs_review_blocks: number
  pending_blocks: number
  total_work_units: number
  completed_work_units: number
  open_critical_issues: number
  open_major_issues: number
  artifacts: ArtifactRecord[]
}

export interface BlockRecord {
  job_id: string
  block_id: string
  seq: number
  section_id: string
  block_type: string
  translatable: boolean
  source_text: string
  translated_text: string | null
  status: 'pending' | 'translated' | 'verified' | 'needs_review' | 'skipped'
  revision: number
  updated_at: string
}

export interface GateFinding {
  gate: string
  severity: 'info' | 'major' | 'critical'
  passed: boolean
  message: string
  block_id: string | null
  evidence: Record<string, unknown>
}

export interface GateResultRecord extends GateFinding {
  id: number
  job_id: string
  revision: number
}

export interface BlockEditResult {
  block: BlockRecord
  gate_report: {
    block_id: string
    passed: boolean
    findings: GateFinding[]
  }
}

export interface ExportResult {
  job_id: string
  artifact: ArtifactRecord
  job_gate: {
    job_id: string
    passed: boolean
    critical_count: number
    major_count: number
    findings: GateFinding[]
  }
  artifact_findings: GateFinding[]
}

export interface GlossaryTerm {
  id: number
  scope: string
  source_term: string
  target_term: string
  strict: boolean
  notes: string
}

export interface DoctorReport {
  version: string
  ok: boolean
  checks: { name: string; ok: boolean; detail: string }[]
}

function authHeaders(): Record<string, string> {
  const token = useUiStore.getState().apiToken.trim()
  return token ? { Authorization: `Bearer ${token}` } : {}
}

async function requestJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    ...authHeaders(),
    ...(init.headers as Record<string, string> | undefined),
  }
  if (init.body && !(init.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json'
  }
  const resp = await fetch(path, { ...init, headers })
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`
    try {
      const payload = (await resp.json()) as { detail?: string }
      if (payload.detail) detail = payload.detail
    } catch {
      // keep HTTP status text
    }
    throw new Error(detail)
  }
  return (await resp.json()) as T
}

export const api = {
  listJobs: () => requestJson<JobRecord[]>('/api/jobs'),

  getJob: (jobId: string) => requestJson<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}`),

  uploadJob: (params: {
    file: File
    targetLang: string
    profile: string
    pdfParser: PdfParserMode
    runLlm: boolean
    dryRun: boolean
  }) => {
    const fd = new FormData()
    fd.append('file', params.file)
    fd.append('target_lang', params.targetLang)
    fd.append('profile', params.profile)
    fd.append('pdf_parser', params.pdfParser)
    fd.append('run_llm', String(params.runLlm))
    fd.append('dry_run', String(params.dryRun))
    return requestJson<JobSummary>('/api/jobs/upload', { method: 'POST', body: fd })
  },

  runJob: (jobId: string, dryRun = false) =>
    requestJson<{ job_id: string; status: string }>(
      `/api/jobs/${encodeURIComponent(jobId)}/run?dry_run=${dryRun}`,
      { method: 'POST' },
    ),

  cancelJob: (jobId: string) =>
    requestJson<{ job_id: string; status: string }>(
      `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' },
    ),

  deleteJob: (jobId: string) =>
    requestJson<{ deleted: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}`, {
      method: 'DELETE',
    }),

  listBlocks: (jobId: string, statusFilter?: string) => {
    const q = statusFilter && statusFilter !== 'all' ? `?status_filter=${encodeURIComponent(statusFilter)}` : ''
    return requestJson<BlockRecord[]>(`/api/jobs/${encodeURIComponent(jobId)}/blocks${q}`)
  },

  editBlock: (jobId: string, blockId: string, translatedText: string) =>
    requestJson<BlockEditResult>(
      `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}`,
      {
        method: 'PATCH',
        body: JSON.stringify({ translated_text: translatedText }),
      },
    ),

  listIssues: (jobId: string) =>
    requestJson<GateResultRecord[]>(`/api/jobs/${encodeURIComponent(jobId)}/issues`),

  exportJob: (
    jobId: string,
    payload: { export_format: ExportFormat; layout: LayoutVariant; allow_issues?: boolean },
  ) =>
    requestJson<ExportResult>(`/api/jobs/${encodeURIComponent(jobId)}/export`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  artifactUrl: (jobId: string, artifactId: string) =>
    `/api/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(artifactId)}`,

  listGlossaries: () => requestJson<GlossaryTerm[]>('/api/glossaries'),

  upsertGlossary: (payload: {
    scope: string
    source_term: string
    target_term: string
    strict: boolean
    notes?: string
  }) =>
    requestJson<GlossaryTerm>('/api/glossaries', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteGlossary: (termId: number) =>
    requestJson<{ deleted: boolean }>(`/api/glossaries/${termId}`, { method: 'DELETE' }),

  getDoctor: () => requestJson<DoctorReport>('/api/system/doctor'),
}

/**
 * Typed UBT REST + SSE client speaking exclusively to ``/api``.
 */

import { useUiStore } from '@/store/uiStore'

export type JobStatus =
  | 'created'
  | 'planned'
  | 'running'
  | 'paused'
  | 'verifying'
  | 'completed'
  | 'failed'
  | 'cancelled'

export type BlockState = 'pending' | 'translated' | 'verified' | 'needs_review' | 'skipped'
export type GateSeverity = 'info' | 'major' | 'critical'
export type ExportFormat = 'pdf' | 'epub' | 'html' | 'markdown' | 'docx'
export type LayoutVariant = 'single' | 'two-col' | 'bilingual'
export type PdfParserMode = 'auto' | 'pymupdf' | 'vlm' | 'docling'

export interface HealthResponse {
  status: string
  version: string
}

export interface SystemInfo {
  version: string
  auth_enabled: boolean
  data_dir?: string | null
  model?: string | null
  api_base?: string | null
  api_key_configured?: boolean | null
  pdf_parser_default?: PdfParserMode | null
}

export interface JobRecord {
  job_id: string
  status: JobStatus
  title: string
  source_path: string
  source_sha256: string
  source_format: string
  source_lang: string | null
  target_lang: string
  profile: string
  created_at: string
  updated_at: string
  error: string | null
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
  section_id: string
  order_index?: number
  seq?: number
  block_type: string
  translatable: boolean
  source_text: string
  translated_text: string | null
  status: BlockState
  revision: number
  updated_at: string
  page?: number | null
}

export interface ProviderRecord {
  name: string
  api_base: string
  model: string
  api_key_set: boolean
  api_key_hint: string
  timeout_s: number
  max_concurrency: number
  is_default: boolean
  updated_at: string
}

export interface ProviderProbeResult {
  ok: boolean
  status_code: number | null
  latency_ms: number
  detail: string
}

export interface AssessResponse {
  filename: string
  format: string
  page_count: number | null
  estimated_blocks: number
  estimated_chars: number
  estimated_tokens: number
  encrypted: boolean
  recommended_parser: PdfParserMode
}

export interface GateResultRecord {
  id: number
  job_id: string
  block_id: string | null
  revision: number
  gate: string
  severity: GateSeverity
  passed: boolean
  message: string
  evidence: Record<string, unknown>
  created_at: string
}

export interface GlossaryTerm {
  id: number
  scope: string
  source_term: string
  target_term: string
  strict: boolean
  notes: string
  created_at: string
}

export interface TmEntry {
  id: number
  source_lang: string
  target_lang: string
  source_hash: string
  source_text: string
  target_text: string
  updated_at: string
}

export interface DoctorCheckItem {
  name: string
  ok: boolean
  detail: string
}

export interface DoctorReport {
  version: string
  ok: boolean
  checks: DoctorCheckItem[]
}

export interface ExportResult {
  job_id: string
  artifact: ArtifactRecord
  gate_report: {
    job_id: string
    passed: boolean
    critical_count: number
    major_count: number
  }
}

export interface JobEventFrame {
  seq: number
  job_id: string
  kind: string
  payload: Record<string, unknown>
  created_at: string
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export function getStoredApiKey(): string {
  return useUiStore.getState().apiToken.trim()
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra)
  const token = getStoredApiKey()
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }
  return headers
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    credentials: 'same-origin',
    headers: buildHeaders(init?.headers),
  })
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const data = (await res.json()) as { detail?: string }
      if (data.detail) msg = data.detail
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(res.status, msg)
  }
  return (await res.json()) as T
}

export async function checkHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/system/health')
}

export async function getSystemInfo(): Promise<SystemInfo> {
  return requestJson<SystemInfo>('/api/system/info')
}

export async function signIn(token: string): Promise<boolean> {
  const trimmed = token.trim()
  if (!trimmed) return false
  const res = await fetch('/api/auth/session', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: trimmed }),
  })
  if (!res.ok) {
    useUiStore.getState().setApiToken('')
    return false
  }
  useUiStore.getState().setApiToken(trimmed)
  return true
}

export async function signOut(): Promise<void> {
  useUiStore.getState().setApiToken('')
  try {
    await fetch('/api/auth/session', { method: 'DELETE', credentials: 'same-origin' })
  } catch {
    // ignore network error during sign-out
  }
}

export function artifactDownloadUrl(
  jobId: string,
  artifactId: string,
  options?: { inline?: boolean }
): string {
  const base = `/api/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(artifactId)}`
  return options?.inline ? `${base}?inline=1` : base
}

export function sourcePageImageUrl(jobId: string, pageNum: number, dpi = 144): string {
  return `/api/jobs/${encodeURIComponent(jobId)}/pages/${pageNum}/image?dpi=${dpi}`
}

export function triggerBrowserDownload(url: string, filename?: string): void {
  const anchor = document.createElement('a')
  anchor.href = url
  if (filename) anchor.download = filename
  anchor.rel = 'noopener'
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (frame: JobEventFrame) => void,
  onError?: () => void
): () => void {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`, {
    withCredentials: true,
  })
  const handle = (ev: MessageEvent<string>) => {
    try {
      const parsed = JSON.parse(ev.data) as JobEventFrame
      onEvent(parsed)
    } catch {
      // ignore malformed frame
    }
  }
  const eventNames = [
    'job_created',
    'job_status',
    'work_planned',
    'work_claimed',
    'work_completed',
    'block_updated',
    'repair_progress',
    'repair_finished',
    'artifact_exported',
  ]
  es.onmessage = handle
  for (const name of eventNames) {
    es.addEventListener(name, handle as EventListener)
  }
  es.addEventListener('stream_end', () => {
    es.close()
  })
  es.onerror = () => {
    onError?.()
  }
  return () => es.close()
}

export const api = {
  checkHealth,
  getSystemInfo,
  listJobs: () => requestJson<JobRecord[]>('/api/jobs'),

  getJob: (jobId: string) => requestJson<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}`),

  uploadJob: (params: {
    file: File
    targetLang: string
    profile: string
    pdfParser: PdfParserMode
    pages?: string
    pdfPassword?: string
    provider?: string
    glossaryFile?: File | null
    runLlm: boolean
    dryRun: boolean
  }) => {
    const fd = new FormData()
    fd.append('file', params.file)
    fd.append('target_lang', params.targetLang)
    fd.append('profile', params.profile)
    fd.append('pdf_parser', params.pdfParser)
    if (params.pages?.trim()) fd.append('pages', params.pages.trim())
    if (params.pdfPassword) fd.append('pdf_password', params.pdfPassword)
    if (params.provider?.trim()) fd.append('provider', params.provider.trim())
    if (params.glossaryFile) fd.append('glossary_file', params.glossaryFile)
    fd.append('run_llm', String(params.runLlm))
    fd.append('dry_run', String(params.dryRun))
    return requestJson<JobSummary>('/api/jobs/upload', { method: 'POST', body: fd })
  },

  assessUpload: (params: { file: File; pages?: string; pdfPassword?: string }) => {
    const fd = new FormData()
    fd.append('file', params.file)
    if (params.pages?.trim()) fd.append('pages', params.pages.trim())
    if (params.pdfPassword) fd.append('pdf_password', params.pdfPassword)
    return requestJson<AssessResponse>('/api/jobs/assess', { method: 'POST', body: fd })
  },

  createJobFromPath: (params: {
    source_path: string
    target_lang: string
    profile: string
    pdf_parser: PdfParserMode
    pages?: string | null
    pdf_password?: string | null
    provider?: string | null
    run_llm: boolean
    dry_run: boolean
  }) =>
    requestJson<JobSummary>('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),

  runJob: (jobId: string, dryRun = false, provider?: string, repairFlagged = false) => {
    const q = new URLSearchParams({ dry_run: String(dryRun) })
    if (provider?.trim()) q.set('provider', provider.trim())
    if (repairFlagged) q.set('repair_flagged', 'true')
    return requestJson<{ job_id: string; status: string; already_running?: boolean }>(
      `/api/jobs/${encodeURIComponent(jobId)}/run?${q.toString()}`,
      { method: 'POST' }
    )
  },

  cancelJob: (jobId: string) =>
    requestJson<{ job_id: string; status: string }>(
      `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' }
    ),

  deleteJob: (jobId: string) =>
    requestJson<{ deleted: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}`, {
      method: 'DELETE',
    }),

  listBlocks: (jobId: string, statusFilter?: string) => {
    const q = statusFilter && statusFilter !== 'all' ? `?status_filter=${statusFilter}` : ''
    return requestJson<BlockRecord[]>(`/api/jobs/${encodeURIComponent(jobId)}/blocks${q}`)
  },

  editBlock: (jobId: string, blockId: string, translatedText: string) =>
    requestJson<unknown>(
      `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ translated_text: translatedText }),
      }
    ),

  listIssues: (jobId: string) =>
    requestJson<GateResultRecord[]>(`/api/jobs/${encodeURIComponent(jobId)}/issues`),

  exportJob: (
    jobId: string,
    payload: { export_format: ExportFormat; layout: LayoutVariant; allow_issues?: boolean }
  ) =>
    requestJson<ExportResult>(`/api/jobs/${encodeURIComponent(jobId)}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  artifactUrl: artifactDownloadUrl,

  listGlossaries: (scope?: string) => {
    const q = scope ? `?scope=${encodeURIComponent(scope)}` : ''
    return requestJson<GlossaryTerm[]>(`/api/glossaries${q}`)
  },

  upsertGlossary: (payload: {
    scope: string
    source_term: string
    target_term: string
    strict: boolean
    notes: string
  }) =>
    requestJson<GlossaryTerm>('/api/glossaries', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  deleteGlossary: (termId: number) =>
    requestJson<{ deleted: boolean }>(`/api/glossaries/${termId}`, { method: 'DELETE' }),

  importGlossary: (file: File, scope = 'global') => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('scope', scope)
    return requestJson<{ imported: number }>('/api/glossaries/import', { method: 'POST', body: fd })
  },

  exportGlossaryUrl: (scope?: string) =>
    scope ? `/api/glossaries/export?scope=${encodeURIComponent(scope)}` : '/api/glossaries/export',

  listTm: (query?: string) => {
    const q = query && query.trim() ? `?q=${encodeURIComponent(query.trim())}` : ''
    return requestJson<TmEntry[]>(`/api/tm${q}`)
  },

  deleteTm: (tmId: number) =>
    requestJson<{ deleted: boolean }>(`/api/tm/${tmId}`, { method: 'DELETE' }),

  importTm: (file: File, sourceLang = 'en', targetLang = 'zh') => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('source_lang', sourceLang)
    fd.append('target_lang', targetLang)
    return requestJson<{ imported: number }>('/api/tm/import', { method: 'POST', body: fd })
  },

  exportTmUrl: (q?: string) =>
    q && q.trim() ? `/api/tm/export?q=${encodeURIComponent(q.trim())}` : '/api/tm/export',

  evictTm: (payload: { query?: string; target_lang?: string }) =>
    requestJson<{ deleted: number }>('/api/tm/evict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listProviders: () => requestJson<ProviderRecord[]>('/api/providers'),

  upsertProvider: (
    name: string,
    payload: {
      api_base: string
      model: string
      api_key?: string | null
      timeout_s?: number
      max_concurrency?: number
      is_default?: boolean
    }
  ) =>
    requestJson<ProviderRecord>(`/api/providers/${encodeURIComponent(name)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  setDefaultProvider: (name: string) =>
    requestJson<ProviderRecord>(`/api/providers/${encodeURIComponent(name)}/default`, {
      method: 'POST',
    }),

  testProvider: (name: string) =>
    requestJson<ProviderProbeResult>(`/api/providers/${encodeURIComponent(name)}/test`, {
      method: 'POST',
    }),

  deleteProvider: (name: string) =>
    requestJson<{ deleted: boolean }>(`/api/providers/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),

  getDoctor: () => requestJson<DoctorReport>('/api/system/doctor'),
}

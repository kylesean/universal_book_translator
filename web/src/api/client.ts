/**
 * Typed UBT REST + SSE client speaking exclusively to ``/api``.
 */

import type { components } from './generated-types'
import { useUiStore } from '@/store/uiStore'

type Schemas = components['schemas']

export type ArtifactRecord = Schemas['ArtifactRecord']
export type AssessResponse = Schemas['AssessResponse']
export type BlockEditResult = Schemas['BlockEditResult']
export type BlockRecord = Schemas['BlockRecord']
export type BlockRefineResult = Schemas['BlockRefineResult']
export type DoctorCheckItem = Schemas['DoctorCheckItem']
export type DoctorReport = Schemas['DoctorReport']
export type ExportResult = Schemas['ExportResult']
export type GateResultRecord = Schemas['GateResultRecord']
export type GlossaryTerm = Schemas['GlossaryTerm']
export type JobRecord = Schemas['JobRecord']
export type JobSummary = Schemas['JobSummary']
export type ProviderProbeResult = Schemas['ProviderProbeResult']
export type ProviderRecord = Schemas['ProviderRecord']
export type QeErrorSpan = Schemas['QeErrorSpan']
export type QeScoreRecord = Schemas['QeScoreRecord']
export type QeSummary = Schemas['QeSummary']
export type SystemInfo = Schemas['SystemInfoResponse']
export type TmEntry = Schemas['TmEntry']
export type TmHint = Schemas['TmHint']

export type JobStatus = JobRecord['status']
export type BlockState = BlockRecord['status']
export type BlockSortMode = 'seq' | 'risk'
export type QeBackend =
  | 'auto'
  | 'heuristic'
  | 'metricx'
  | 'cometkiwi'
  | 'xcomet'
  | 'llm_critique'
  | 'hybrid'
export type GateSeverity = GateResultRecord['severity']
export type ExportFormat = 'pdf' | 'epub' | 'html' | 'markdown' | 'docx'
export type LayoutVariant =
  | 'single'
  | 'two-col'
  | 'bilingual'
  | 'facsimile'
  | 'facsimile-bilingual'
export type PdfParserMode = AssessResponse['recommended_parser']
export type PdfRenderMode = AssessResponse['recommended_pdf_mode']

export interface HealthResponse {
  status: string
  version: string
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

const authExpiredListeners = new Set<() => void>()

export function subscribeAuthExpired(listener: () => void): () => void {
  authExpiredListeners.add(listener)
  return () => {
    authExpiredListeners.delete(listener)
  }
}

function notifyAuthExpired(): void {
  useUiStore.getState().setApiToken('')
  for (const listener of authExpiredListeners) {
    listener()
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    credentials: 'same-origin',
    headers: buildHeaders(init?.headers),
  })
  if (!res.ok) {
    if (res.status === 401 && url !== '/api/auth/session') {
      notifyAuthExpired()
    }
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
  // Rely on the server-issued HttpOnly revocable cookie instead of keeping
  // the master UBT_API_TOKEN readable in JS sessionStorage.
  useUiStore.getState().setApiToken('')
  return res.ok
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
  onError?: () => void,
  afterSeq = 0
): () => void {
  const query = afterSeq > 0 ? `?after_seq=${afterSeq}` : ''
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events${query}`, {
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
    'book_memory_updated',
    'qe_scored',
    'tm_prefilled',
    'work_planned',
    'work_claimed',
    'work_completed',
    'work_released',
    'block_updated',
    'repair_progress',
    'repair_finished',
    'cascade_escalated',
    'incremental_recompile_planned',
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
    pdfRenderMode?: PdfRenderMode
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
    if (params.pdfRenderMode) fd.append('pdf_render_mode', params.pdfRenderMode)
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
    pdf_render_mode?: PdfRenderMode | null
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

  listBlocks: (jobId: string, statusFilter?: string, sortBy: BlockSortMode = 'seq') => {
    const q = new URLSearchParams()
    if (statusFilter && statusFilter !== 'all') q.set('status_filter', statusFilter)
    if (sortBy === 'risk') q.set('sort_by', 'risk')
    const qs = q.toString()
    return requestJson<BlockRecord[]>(
      `/api/jobs/${encodeURIComponent(jobId)}/blocks${qs ? `?${qs}` : ''}`
    )
  },

  editBlock: (jobId: string, blockId: string, translatedText: string) =>
    requestJson<BlockEditResult>(
      `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ translated_text: translatedText }),
      }
    ),

  getQeSummary: (jobId: string) =>
    requestJson<QeSummary>(`/api/jobs/${encodeURIComponent(jobId)}/qe`),

  scoreJobQe: (
    jobId: string,
    payload: {
      backend?: QeBackend
      critique_top_k?: number
      provider?: string
      dry_run?: boolean
    } = {}
  ) =>
    requestJson<QeSummary>(`/api/jobs/${encodeURIComponent(jobId)}/qe/score`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  refineBlock: (
    jobId: string,
    blockId: string,
    payload: { provider?: string; dry_run?: boolean; apply?: boolean } = {}
  ) =>
    requestJson<BlockRefineResult>(
      `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}/refine`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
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

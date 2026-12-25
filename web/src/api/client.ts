/**
 * Typed UBT REST + SSE client speaking exclusively to ``/api``.
 */

import type { components } from './generated-types'
import { useUiStore } from '@/store/uiStore'

type Schemas = components['schemas']

export type ArtifactRecord = Schemas['ArtifactRecord']
export type AssessResponse = Schemas['AssessResponse']
export type AssessSectionItem = Schemas['AssessSectionItem']
export type BlockEditResult = Schemas['BlockEditResult']
export type BlockRecord = Schemas['BlockRecord']
export type BlockRefineResult = Schemas['BlockRefineResult']
export type BookMemoryRecord = Schemas['BookMemoryRecord']
export type CascadePolishRequest = Partial<Schemas['CascadePolishRequest']>
export type CascadeReport = Schemas['CascadeReport']
export type ChapterMemory = Schemas['ChapterMemory']
export type CreateJobRequest = Pick<Schemas['CreateJobRequest'], 'source_path'> &
  Partial<Schemas['CreateJobRequest']>
export type DoctorCheckItem = Schemas['DoctorCheckItem']
export type DoctorReport = Schemas['DoctorReport']
export type EntityEntry = Schemas['EntityEntry']
export type ExpandScopeRequest = Partial<Schemas['ExpandScopeRequest']>
export type ExpandScopeResponse = Schemas['ExpandScopeResponse']
export type ExportJobRequest = Partial<Schemas['ExportJobRequest']>
export type ExportResult = Schemas['ExportResult']
export type GateResultRecord = Schemas['GateResultRecord']
export type GlossaryCandidate = Schemas['GlossaryCandidate']
export type GlossaryTerm = Schemas['GlossaryTerm']
export type IncrementalRecompilePlan = Schemas['IncrementalRecompilePlan']
export type JobRecord = Schemas['JobRecord']
export type JobSummary = Schemas['JobSummary']
export type JobUsageRecord = Schemas['JobUsageRecord']
export type ProviderProbeResult = Schemas['ProviderProbeResult']
export type ProviderRecord = Schemas['ProviderRecord']
export type ProviderRole = NonNullable<ProviderRecord['role']>
export type QeErrorSpan = Schemas['QeErrorSpan']
export type QeScoreRecord = Schemas['QeScoreRecord']
export type QeSummary = Schemas['QeSummary']
export type RecompileRequest = Partial<Schemas['RecompileRequest']>
export type RefineBlockRequest = Partial<Schemas['RefineBlockRequest']>
export type ScoreQeRequest = Partial<Schemas['ScoreQeRequest']>
export type StaleBlockInfo = Schemas['StaleBlockInfo']
export type SystemInfo = Schemas['SystemInfoResponse']
export type TmEntry = Schemas['TmEntry']
export type UpdateBookMemoryRequest = Partial<Schemas['UpdateBookMemoryRequest']>
export type UpsertEntitiesRequest = Schemas['UpsertEntitiesRequest']
export type UpsertGlossaryRequest = Pick<
  Schemas['UpsertGlossaryRequest'],
  'source_term' | 'target_term'
> &
  Partial<Schemas['UpsertGlossaryRequest']>
export type UpsertProviderRequest = Pick<Schemas['UpsertProviderRequest'], 'api_base' | 'model'> &
  Partial<Schemas['UpsertProviderRequest']>
export type BulkEvictTmRequest = Partial<Schemas['BulkEvictTmRequest']>

export type JobStatus = JobRecord['status']
export type BlockSortMode = 'seq' | 'risk'
export type QeBackend = NonNullable<ScoreQeRequest['backend']>
export type ExportFormat = NonNullable<ExportJobRequest['export_format']>
export type LayoutVariant = NonNullable<ExportJobRequest['layout']>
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

export function pagePreviewPdfUrl(jobId: string, pageNum: number, rev = 0): string {
  const base = `/api/jobs/${encodeURIComponent(jobId)}/pages/${pageNum}/preview-pdf`
  return rev > 0 ? `${base}?rev=${rev}` : base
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
    'scope_expanded',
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
    trialSections?: number
    sectionIds?: string[]
    provider?: string
    strongModel?: string
    strongProvider?: string
    enableCascade?: boolean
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
    if (params.trialSections && params.trialSections > 0) {
      fd.append('trial_sections', String(params.trialSections))
    }
    if (params.sectionIds && params.sectionIds.length > 0) {
      fd.append('section_ids', params.sectionIds.join(','))
    }
    if (params.provider?.trim()) fd.append('provider', params.provider.trim())
    if (params.strongModel?.trim()) fd.append('strong_model', params.strongModel.trim())
    if (params.strongProvider?.trim()) fd.append('strong_provider', params.strongProvider.trim())
    if (params.enableCascade !== undefined) fd.append('enable_cascade', String(params.enableCascade))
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

  createJobFromPath: (params: CreateJobRequest) =>
    requestJson<JobSummary>('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),

  runJob: (
    jobId: string,
    dryRun = false,
    provider?: string,
    repairFlagged = false,
    opts?: { strongModel?: string; strongProvider?: string; enableCascade?: boolean }
  ) => {
    const q = new URLSearchParams({ dry_run: String(dryRun) })
    if (provider?.trim()) q.set('provider', provider.trim())
    if (repairFlagged) q.set('repair_flagged', 'true')
    if (opts?.strongModel?.trim()) q.set('strong_model', opts.strongModel.trim())
    if (opts?.strongProvider?.trim()) q.set('strong_provider', opts.strongProvider.trim())
    if (opts?.enableCascade !== undefined) q.set('enable_cascade', String(opts.enableCascade))
    return requestJson<{ job_id: string; status: string; already_running?: boolean }>(
      `/api/jobs/${encodeURIComponent(jobId)}/run?${q.toString()}`,
      { method: 'POST' }
    )
  },

  cascadePolishJob: (jobId: string, payload: CascadePolishRequest = {}) =>
    requestJson<CascadeReport>(`/api/jobs/${encodeURIComponent(jobId)}/cascade`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getJobStale: (jobId: string) =>
    requestJson<IncrementalRecompilePlan>(`/api/jobs/${encodeURIComponent(jobId)}/stale`),

  recompileJob: (jobId: string, payload: RecompileRequest = {}) =>
    requestJson<IncrementalRecompilePlan>(`/api/jobs/${encodeURIComponent(jobId)}/recompile`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  expandJobScope: (jobId: string, payload: ExpandScopeRequest = {}) =>
    requestJson<ExpandScopeResponse>(`/api/jobs/${encodeURIComponent(jobId)}/expand-scope`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getBookMemory: (jobId: string) =>
    requestJson<BookMemoryRecord>(`/api/jobs/${encodeURIComponent(jobId)}/memory`),

  updateBookMemory: (jobId: string, payload: UpdateBookMemoryRequest) =>
    requestJson<BookMemoryRecord>(`/api/jobs/${encodeURIComponent(jobId)}/memory`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  upsertBookMemoryEntities: (jobId: string, payload: UpsertEntitiesRequest) =>
    requestJson<BookMemoryRecord>(`/api/jobs/${encodeURIComponent(jobId)}/memory/entities`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  prescanBookMemory: (
    jobId: string,
    payload: { provider?: string; dry_run?: boolean; force?: boolean } = {}
  ) =>
    requestJson<BookMemoryRecord>(`/api/jobs/${encodeURIComponent(jobId)}/memory/prescan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listGlossaryCandidates: (jobId: string, limit = 25, minOccurrences = 2) =>
    requestJson<GlossaryCandidate[]>(
      `/api/jobs/${encodeURIComponent(jobId)}/glossary-candidates?limit=${limit}&min_occurrences=${minOccurrences}`
    ),

  pauseJob: (jobId: string) =>
    requestJson<{ job_id: string; status: string }>(
      `/api/jobs/${encodeURIComponent(jobId)}/pause`,
      { method: 'POST' }
    ),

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

  scoreJobQe: (jobId: string, payload: ScoreQeRequest = {}) =>
    requestJson<QeSummary>(`/api/jobs/${encodeURIComponent(jobId)}/qe/score`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  refineBlock: (jobId: string, blockId: string, payload: RefineBlockRequest = {}) =>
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

  exportJob: (jobId: string, payload: ExportJobRequest) =>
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

  upsertGlossary: (payload: UpsertGlossaryRequest) =>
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

  evictTm: (payload: BulkEvictTmRequest) =>
    requestJson<{ deleted: number }>('/api/tm/evict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listProviders: () => requestJson<ProviderRecord[]>('/api/providers'),

  upsertProvider: (name: string, payload: UpsertProviderRequest) =>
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

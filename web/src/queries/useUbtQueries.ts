import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, type ExportFormat, type LayoutVariant, type PdfParserMode } from '@/api/client'

export const queryKeys = {
  health: ['health'] as const,
  systemInfo: ['systemInfo'] as const,
  jobs: ['jobs'] as const,
  job: (jobId: string) => ['jobs', jobId] as const,
  blocks: (jobId: string, filter: string) => ['jobs', jobId, 'blocks', filter] as const,
  issues: (jobId: string) => ['jobs', jobId, 'issues'] as const,
  glossaries: ['glossaries'] as const,
  tm: (q: string) => ['tm', q] as const,
  doctor: ['doctor'] as const,
}

export function useHealth() {
  return useQuery({
    queryKey: queryKeys.health,
    queryFn: api.checkHealth,
    refetchInterval: 10000,
    retry: false,
  })
}

export function useSystemInfo() {
  return useQuery({
    queryKey: queryKeys.systemInfo,
    queryFn: api.getSystemInfo,
    staleTime: 15000,
  })
}

export function useJobs() {
  return useQuery({
    queryKey: queryKeys.jobs,
    queryFn: api.listJobs,
    refetchInterval: 4000,
  })
}

export function useJobSummary(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.job(jobId ?? ''),
    queryFn: () => api.getJob(jobId!),
    enabled: Boolean(jobId),
    refetchInterval: (q) => (q.state.data?.job.status === 'running' ? 2000 : false),
  })
}

export function useJobBlocks(jobId: string | undefined, filter = 'all') {
  return useQuery({
    queryKey: queryKeys.blocks(jobId ?? '', filter),
    queryFn: () => api.listBlocks(jobId!, filter),
    enabled: Boolean(jobId),
  })
}

export function useJobIssues(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.issues(jobId ?? ''),
    queryFn: () => api.listIssues(jobId!),
    enabled: Boolean(jobId),
  })
}

export function useGlossaries() {
  return useQuery({
    queryKey: queryKeys.glossaries,
    queryFn: () => api.listGlossaries(),
  })
}

export function useTmEntries(query = '') {
  return useQuery({
    queryKey: queryKeys.tm(query),
    queryFn: () => api.listTm(query),
  })
}

export function useDoctor() {
  return useQuery({
    queryKey: queryKeys.doctor,
    queryFn: api.getDoctor,
  })
}

export function useUploadJob() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (params: {
      file: File
      targetLang: string
      profile: string
      pdfParser: PdfParserMode
      runLlm: boolean
      dryRun: boolean
    }) => api.uploadJob(params),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useCreateJobFromPath() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (params: {
      source_path: string
      target_lang: string
      profile: string
      pdf_parser: PdfParserMode
      run_llm: boolean
      dry_run: boolean
    }) => api.createJobFromPath(params),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useRunJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (dryRun: boolean) => api.runJob(jobId, dryRun),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useCancelJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: () => api.cancelJob(jobId),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useDeleteJob() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (jobId: string) => api.deleteJob(jobId),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useEditBlock(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ blockId, translatedText }: { blockId: string; translatedText: string }) =>
      api.editBlock(jobId, blockId, translatedText),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.issues(jobId) })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useExportJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: {
      export_format: ExportFormat
      layout: LayoutVariant
      allow_issues?: boolean
    }) => api.exportJob(jobId, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useUpsertGlossary() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: api.upsertGlossary,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.glossaries })
    },
  })
}

export function useDeleteGlossary() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: api.deleteGlossary,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.glossaries })
    },
  })
}

export function useDeleteTm() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: api.deleteTm,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['tm'] })
    },
  })
}

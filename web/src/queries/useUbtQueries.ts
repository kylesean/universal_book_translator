import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  api,
  type BlockSortMode,
  type CascadePolishRequest,
  type CreateJobRequest,
  type ExpandScopeRequest,
  type ExportJobRequest,
  type JobSummary,
  type PdfParserMode,
  type PdfRenderMode,
  type RecompileRequest,
  type ScoreQeRequest,
  type UpdateBookMemoryRequest,
  type UpsertEntitiesRequest,
  type UpsertProviderRequest,
} from '@/api/client'

export const queryKeys = {
  systemInfo: ['systemInfo'] as const,
  providers: ['providers'] as const,
  jobs: ['jobs'] as const,
  job: (jobId: string) => ['jobs', jobId] as const,
  stale: (jobId: string) => ['jobs', jobId, 'stale'] as const,
  bookMemory: (jobId: string) => ['jobs', jobId, 'memory'] as const,
  glossaryCandidates: (jobId: string) => ['jobs', jobId, 'glossary-candidates'] as const,
  blocks: (jobId: string, filter: string, sortBy: BlockSortMode = 'seq') =>
    ['jobs', jobId, 'blocks', filter, sortBy] as const,
  qeSummary: (jobId: string) => ['jobs', jobId, 'qe'] as const,
  issues: (jobId: string) => ['jobs', jobId, 'issues'] as const,
  glossaries: (scope?: string) => (scope ? (['glossaries', scope] as const) : (['glossaries'] as const)),
  tm: (q: string) => ['tm', q] as const,
  doctor: ['doctor'] as const,
}

export function useSystemInfo() {
  return useQuery({
    queryKey: queryKeys.systemInfo,
    queryFn: api.getSystemInfo,
    staleTime: 15000,
  })
}

export function useProviders() {
  return useQuery({
    queryKey: queryKeys.providers,
    queryFn: api.listProviders,
  })
}

export function useUpsertProvider() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ name, payload }: { name: string; payload: UpsertProviderRequest }) =>
      api.upsertProvider(name, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.providers })
      void qc.invalidateQueries({ queryKey: queryKeys.systemInfo })
      void qc.invalidateQueries({ queryKey: queryKeys.doctor })
    },
  })
}

export function useSetDefaultProvider() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (name: string) => api.setDefaultProvider(name),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.providers })
      void qc.invalidateQueries({ queryKey: queryKeys.systemInfo })
    },
  })
}

export function useTestProvider() {
  return useMutation({
    mutationFn: (name: string) => api.testProvider(name),
  })
}

export function useDeleteProvider() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (name: string) => api.deleteProvider(name),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.providers })
      void qc.invalidateQueries({ queryKey: queryKeys.systemInfo })
    },
  })
}

export function useJobs() {
  return useQuery({
    queryKey: queryKeys.jobs,
    queryFn: api.listJobs,
    refetchInterval: (q) => {
      const list = q.state.data ?? []
      const hasRunning = list.some((j) => j.status === 'running')
      return hasRunning ? 4000 : 30000
    },
    refetchIntervalInBackground: false,
  })
}

export function useJobSummary(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.job(jobId ?? ''),
    queryFn: () => api.getJob(jobId!),
    enabled: Boolean(jobId),
    refetchInterval: (q) => (q.state.data?.job.status === 'running' ? 2000 : false),
    refetchIntervalInBackground: false,
  })
}

export function useJobBlocks(
  jobId: string | undefined,
  filter = 'all',
  sortBy: BlockSortMode = 'seq'
) {
  return useQuery({
    queryKey: queryKeys.blocks(jobId ?? '', filter, sortBy),
    queryFn: () => api.listBlocks(jobId!, filter, sortBy),
    enabled: Boolean(jobId),
  })
}

export function useQeSummary(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.qeSummary(jobId ?? ''),
    queryFn: () => api.getQeSummary(jobId!),
    enabled: Boolean(jobId),
  })
}

export function useJobStale(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.stale(jobId ?? ''),
    queryFn: () => api.getJobStale(jobId!),
    enabled: Boolean(jobId),
    staleTime: 5000,
  })
}

export function useRecompileJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: RecompileRequest = { execute: true }) => api.recompileJob(jobId, payload),
    onSuccess: (plan) => {
      if (plan.applied && plan.scheduled_work_units && plan.scheduled_work_units > 0) {
        qc.setQueryData<JobSummary | undefined>(queryKeys.job(jobId), (prev) =>
          prev ? { ...prev, job: { ...prev.job, status: 'running' } } : prev
        )
      }
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs, exact: true })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
    },
  })
}

export function useExpandJobScope(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: ExpandScopeRequest = { execute: true }) =>
      api.expandJobScope(jobId, payload),
    onSuccess: (res) => {
      if (res.started) {
        qc.setQueryData<JobSummary | undefined>(queryKeys.job(jobId), (prev) =>
          prev ? { ...prev, job: { ...prev.job, status: 'running' } } : prev
        )
      }
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs, exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
    },
  })
}

export function useCascadePolishJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: CascadePolishRequest = {}) => api.cascadePolishJob(jobId, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.qeSummary(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.issues(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
    },
  })
}

export function useBookMemory(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.bookMemory(jobId ?? ''),
    queryFn: () => api.getBookMemory(jobId!),
    enabled: Boolean(jobId),
  })
}

export function useUpdateBookMemory(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: UpdateBookMemoryRequest) => api.updateBookMemory(jobId, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.bookMemory(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId) })
    },
  })
}

export function useUpsertBookMemoryEntities(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: UpsertEntitiesRequest) => api.upsertBookMemoryEntities(jobId, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.bookMemory(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId) })
    },
  })
}

export function usePrescanBookMemory(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: { provider?: string; dry_run?: boolean; force?: boolean } = {}) =>
      api.prescanBookMemory(jobId, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.bookMemory(jobId) })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId) })
    },
  })
}

export function useGlossaryCandidates(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.glossaryCandidates(jobId ?? ''),
    queryFn: () => api.listGlossaryCandidates(jobId!),
    enabled: Boolean(jobId),
  })
}

export function useScoreJobQe(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: ScoreQeRequest = {}) => api.scoreJobQe(jobId, payload),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.qeSummary(jobId) })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
    },
  })
}

export function useRefineBlock(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({
      blockId,
      apply = false,
      dryRun = false,
      provider,
    }: {
      blockId: string
      apply?: boolean
      dryRun?: boolean
      provider?: string
    }) => api.refineBlock(jobId, blockId, { apply, dry_run: dryRun, provider }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.qeSummary(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
      void qc.invalidateQueries({ queryKey: queryKeys.issues(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId), exact: true })
    },
  })
}

export function useJobIssues(jobId: string | undefined) {
  return useQuery({
    queryKey: queryKeys.issues(jobId ?? ''),
    queryFn: () => api.listIssues(jobId!),
    enabled: Boolean(jobId),
  })
}

export function useGlossaries(scope?: string) {
  return useQuery({
    queryKey: queryKeys.glossaries(scope),
    queryFn: () => api.listGlossaries(scope),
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

export function useAssessUpload() {
  return useMutation({
    mutationFn: (params: { file: File; pages?: string; pdfPassword?: string }) =>
      api.assessUpload(params),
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
    }) => api.uploadJob(params),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useCreateJobFromPath() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (params: CreateJobRequest) => api.createJobFromPath(params),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.jobs })
    },
  })
}

export function useRunJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (
      arg:
        | boolean
        | {
            dryRun?: boolean
            provider?: string
            repairFlagged?: boolean
            strongModel?: string
            strongProvider?: string
            enableCascade?: boolean
          } = false
    ) => {
      if (typeof arg === 'boolean') return api.runJob(jobId, arg)
      return api.runJob(jobId, Boolean(arg.dryRun), arg.provider, Boolean(arg.repairFlagged), {
        strongModel: arg.strongModel,
        strongProvider: arg.strongProvider,
        enableCascade: arg.enableCascade,
      })
    },
    onSuccess: () => {
      // Optimistically flip cached job status to 'running' so polling & button locking engage at T=0
      qc.setQueryData<JobSummary | undefined>(queryKeys.job(jobId), (prev) =>
        prev ? { ...prev, job: { ...prev.job, status: 'running' } } : prev
      )
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs, exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.issues(jobId), exact: true })
    },
  })
}

export function usePauseJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: () => api.pauseJob(jobId),
    onSuccess: () => {
      qc.setQueryData<JobSummary | undefined>(queryKeys.job(jobId), (prev) =>
        prev ? { ...prev, job: { ...prev.job, status: 'paused' } } : prev
      )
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
      void qc.invalidateQueries({ queryKey: queryKeys.job(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.stale(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.issues(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: queryKeys.qeSummary(jobId), exact: true })
      void qc.invalidateQueries({ queryKey: ['jobs', jobId, 'blocks'] })
      void qc.invalidateQueries({ queryKey: queryKeys.jobs, exact: true })
    },
  })
}

export function useExportJob(jobId: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (payload: ExportJobRequest) => api.exportJob(jobId, payload),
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
      void qc.invalidateQueries({ queryKey: ['glossaries'] })
      void qc.invalidateQueries({ queryKey: ['jobs'] })
    },
  })
}

export function useDeleteGlossary() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: api.deleteGlossary,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['glossaries'] })
      void qc.invalidateQueries({ queryKey: ['jobs'] })
    },
  })
}

export function useImportGlossary() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ file, scope = 'global' }: { file: File; scope?: string }) =>
      api.importGlossary(file, scope),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['glossaries'] })
      void qc.invalidateQueries({ queryKey: ['jobs'] })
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

export function useImportTm() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({
      file,
      sourceLang = 'en',
      targetLang = 'zh',
    }: {
      file: File
      sourceLang?: string
      targetLang?: string
    }) => api.importTm(file, sourceLang, targetLang),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['tm'] })
    },
  })
}

export function useBulkEvictTm() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: api.evictTm,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['tm'] })
    },
  })
}

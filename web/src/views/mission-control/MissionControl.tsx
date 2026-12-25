import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCheck,
  Copy,
  Download,
  Eye,
  FileOutput,
  Gauge,
  Loader2,
  Pause,
  Play,
  PlusCircle,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  SplitSquareVertical,
  Square,
  Trash2,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Progress } from '@/components/ui/progress'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { useToast } from '@/components/ui/useToast'
import { cn } from '@/lib/utils'
import {
  artifactDownloadUrl,
  subscribeJobEvents,
  triggerBrowserDownload,
  type ArtifactRecord,
  type ExportFormat,
  type JobEventFrame,
  type JobUsageRecord,
  type LayoutVariant,
} from '@/api/client'
import {
  queryKeys,
  useCancelJob,
  useCascadePolishJob,
  useDeleteJob,
  useExpandJobScope,
  useExportJob,
  useJobIssues,
  useJobStale,
  useJobs,
  useJobSummary,
  usePauseJob,
  useProviders,
  useRunJob,
  useSystemInfo,
} from '@/queries/useUbtQueries'
import { useI18n } from '@/i18n/useI18n'
import { StaleRecompileBanner } from '@/components/content/StaleRecompileBanner'
import {
  artifactFilename,
  formatArtifactSize,
  formatLayoutLabel,
  isPreviewableArtifact,
  resolveDefaultExportLayout,
} from '@/views/quality-gate/artifactHelpers'
import { PreviewDrawer } from '@/views/quality-gate/PreviewDrawer'
import { BookMemoryPanel } from './BookMemoryPanel'
import {
  classifyEventLevel,
  describeEvent,
  formatCompactCount,
  formatEtaSeconds,
  formatJobStatusLabel,
  statusBadgeTone,
  type LogLevel,
} from './eventHelpers'

type QueueFilter = 'ALL' | 'ACTIVE' | 'COMPLETED' | 'FAILED'

export function MissionControl() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const { jobId } = useParams<{ jobId: string }>()

  const { data: jobs = [], isLoading: jobsLoading, error: jobsError, refetch: refetchJobs } = useJobs()
  const activeJobId = jobId ?? jobs[0]?.job_id ?? ''
  const { data: summary, refetch: refetchSummary } = useJobSummary(activeJobId || undefined)
  const { data: issues = [] } = useJobIssues(activeJobId || undefined)
  const { data: stalePlan } = useJobStale(activeJobId || undefined)
  const { data: sysInfo } = useSystemInfo()
  const { data: providers = [] } = useProviders()

  const runMutation = useRunJob(activeJobId)
  const pauseMutation = usePauseJob(activeJobId)
  const cancelMutation = useCancelJob(activeJobId)
  const deleteMutation = useDeleteJob()
  const exportMutation = useExportJob(activeJobId)
  const cascadeMutation = useCascadePolishJob(activeJobId)
  const expandScopeMutation = useExpandJobScope(activeJobId)

  const [queueFilter, setQueueFilter] = useState<QueueFilter>('ALL')
  const [search, setSearch] = useState('')
  const [logLevel, setLogLevel] = useState<LogLevel>('ALL')
  const [logSearch, setLogSearch] = useState('')
  const [copiedId, setCopiedId] = useState(false)
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [previewItem, setPreviewItem] = useState<ArtifactRecord | null>(null)
  const [eventLog, setEventLog] = useState<{ jobId: string; items: JobEventFrame[] }>({
    jobId: '',
    items: [],
  })
  const [repairProgress, setRepairProgress] = useState<{
    jobId: string
    current: number
    total: number
    fixed: number
    blockId: string
  } | null>(null)
  const [lastRepairResult, setLastRepairResult] = useState<{
    jobId: string
    attempted: number
    fixed: number
    remaining: number
  } | null>(null)
  const [livePreview, setLivePreview] = useState<{
    jobId: string
    blockId: string
    sourceExcerpt: string
    translatedExcerpt: string
  } | null>(null)
  const seenRepairFinishSeqByJobRef = useRef<Record<string, number>>({})
  const lastEventSeqByJobRef = useRef<Record<string, number>>({})
  const [exportFormat, setExportFormat] = useState<ExportFormat>('pdf')
  const [layoutByJob, setLayoutByJob] = useState<Record<string, LayoutVariant>>({})
  const [cascadeTarget, setCascadeTarget] = useState<string>('__auto__')
  const [allowIssuesByJob, setAllowIssuesByJob] = useState<Record<string, boolean>>({})
  const allowIssues = Boolean(activeJobId && allowIssuesByJob[activeJobId])
  const setAllowIssues = (checked: boolean) => {
    if (!activeJobId) return
    setAllowIssuesByJob((prev) => ({ ...prev, [activeJobId]: checked }))
  }

  const isPdfSource = (summary?.job.source_format ?? '').toLowerCase() === 'pdf'
  const defaultLayout: LayoutVariant = summary
    ? resolveDefaultExportLayout(
        summary.job.source_format,
        summary.job.config,
        Boolean(sysInfo?.facsimile_available)
      )
    : 'single'
  const rawLayout: LayoutVariant =
    (activeJobId && layoutByJob[activeJobId]) || defaultLayout
  const effectiveLayout: LayoutVariant =
    exportFormat !== 'pdf' || !isPdfSource
      ? rawLayout.startsWith('facsimile')
        ? 'single'
        : rawLayout
      : rawLayout
  const setJobLayout = (next: LayoutVariant) => {
    if (!activeJobId) return
    setLayoutByJob((prev) => ({ ...prev, [activeJobId]: next }))
  }

  const jobStatus = summary?.job.status
  const isRunning = jobStatus === 'running'
  const isPaused = jobStatus === 'paused'
  const isTrialScope =
    Boolean(summary?.job.config?.trial_scope) &&
    Number(summary?.job.config?.remaining_section_count ?? 0) > 0
  const repairableBlockCount = summary
    ? isTrialScope
      ? summary.needs_review_blocks
      : summary.needs_review_blocks + summary.pending_blocks
    : 0
  const activeRepairProgress =
    repairProgress && repairProgress.jobId === activeJobId ? repairProgress : null
  const activeRepairResult =
    lastRepairResult && lastRepairResult.jobId === activeJobId ? lastRepairResult : null
  const activeLivePreview =
    livePreview && livePreview.jobId === activeJobId ? livePreview : null

  // Re-open SSE only when switching jobs or transitioning into `running` after an earlier stream closed.
  useEffect(() => {
    if (!activeJobId) return
    const afterSeq = lastEventSeqByJobRef.current[activeJobId] ?? 0
    const openedAt = Date.now()
    let invalidateTimer: number | null = null
    let needsJobsInvalidation = false
    let needsDetailInvalidation = false
    let errorNotified = false

    const scheduleInvalidate = (includeJobs: boolean, includeDetails = false) => {
      if (includeJobs) needsJobsInvalidation = true
      if (includeDetails) needsDetailInvalidation = true
      if (invalidateTimer !== null) return
      invalidateTimer = window.setTimeout(() => {
        invalidateTimer = null
        void qc.invalidateQueries({ queryKey: queryKeys.job(activeJobId), exact: true })
        void qc.invalidateQueries({ queryKey: queryKeys.issues(activeJobId), exact: true })
        if (needsDetailInvalidation) {
          needsDetailInvalidation = false
          void qc.invalidateQueries({ queryKey: queryKeys.stale(activeJobId), exact: true })
          void qc.invalidateQueries({ queryKey: queryKeys.bookMemory(activeJobId), exact: true })
          void qc.invalidateQueries({ queryKey: queryKeys.qeSummary(activeJobId), exact: true })
          void qc.invalidateQueries({ queryKey: ['jobs', activeJobId, 'blocks'] })
        }
        if (needsJobsInvalidation) {
          needsJobsInvalidation = false
          void qc.invalidateQueries({ queryKey: queryKeys.jobs, exact: true })
        }
      }, 250)
    }

    const unsubscribe = subscribeJobEvents(
      activeJobId,
      (frame) => {
        errorNotified = false
        lastEventSeqByJobRef.current[activeJobId] = Math.max(
          lastEventSeqByJobRef.current[activeJobId] ?? 0,
          frame.seq
        )
        setEventLog((prev) => {
          const base = prev.jobId === activeJobId ? prev.items : []
          if (base.some((e) => e.seq === frame.seq)) return prev
          return { jobId: activeJobId, items: [...base.slice(-199), frame] }
        })
        if (frame.kind === 'repair_progress') {
          setRepairProgress({
            jobId: activeJobId,
            current: Number(frame.payload.current ?? 0),
            total: Number(frame.payload.total ?? 0),
            fixed: Number(frame.payload.fixed ?? 0),
            blockId: String(frame.payload.block_id ?? ''),
          })
          scheduleInvalidate(false, false)
        } else if (frame.kind === 'repair_finished') {
          const attempted = Number(frame.payload.attempted ?? 0)
          const fixed = Number(frame.payload.fixed ?? 0)
          const remaining = Number(frame.payload.remaining ?? 0)
          setRepairProgress(null)
          setLastRepairResult({ jobId: activeJobId, attempted, fixed, remaining })
          scheduleInvalidate(true, true)
          const prevSeen = seenRepairFinishSeqByJobRef.current[activeJobId] ?? 0
          const isHistoricalReplay = afterSeq === 0 && Date.now() - openedAt < 1000
          if (frame.seq > prevSeen) {
            seenRepairFinishSeqByJobRef.current[activeJobId] = frame.seq
            if (!isHistoricalReplay) {
              if (remaining === 0) {
                toast.push(
                  isZh
                    ? `自动重译完成：全部 ${attempted} 个告警块已通过门禁！`
                    : `Auto-repair complete: all ${attempted} block(s) passed!`,
                  'success'
                )
              } else {
                toast.push(
                  isZh
                    ? `自动重译已完成：已修复 ${fixed} 块，仍有 ${remaining} 块未能自动通过，建议前往审校工作台微调或强制导出`
                    : `Auto-repair finished: fixed ${fixed}, ${remaining} still need manual review`,
                  'info'
                )
              }
            }
          }
        } else if (
          frame.kind === 'job_status' ||
          frame.kind === 'work_completed' ||
          frame.kind === 'work_planned' ||
          frame.kind === 'work_released' ||
          frame.kind === 'tm_prefilled' ||
          frame.kind === 'block_updated' ||
          frame.kind === 'cascade_escalated' ||
          frame.kind === 'incremental_recompile_planned' ||
          frame.kind === 'scope_expanded' ||
          frame.kind === 'book_memory_updated' ||
          frame.kind === 'qe_scored' ||
          frame.kind === 'artifact_exported'
        ) {
          if (frame.kind === 'work_completed') {
            const rawPreview = frame.payload.preview
            if (rawPreview && typeof rawPreview === 'object') {
              const p = rawPreview as Record<string, unknown>
              const srcEx = typeof p.source_excerpt === 'string' ? p.source_excerpt : ''
              const trgEx = typeof p.translated_excerpt === 'string' ? p.translated_excerpt : ''
              const bid = typeof p.block_id === 'string' ? p.block_id : ''
              if (srcEx && trgEx) {
                setLivePreview({
                  jobId: activeJobId,
                  blockId: bid,
                  sourceExcerpt: srcEx,
                  translatedExcerpt: trgEx,
                })
              }
            }
          }
          scheduleInvalidate(true, true)
        }
      },
      () => {
        if (!errorNotified && isRunning) {
          errorNotified = true
          toast.push(
            isZh ? '实时事件流连接中断，正在自动重连…' : 'Live event stream interrupted; reconnecting…',
            'info'
          )
        }
      },
      afterSeq
    )
    return () => {
      if (invalidateTimer !== null) window.clearTimeout(invalidateTimer)
      unsubscribe()
    }
  }, [activeJobId, isRunning, isZh, qc, toast])

  const events = useMemo(
    () => (eventLog.jobId === activeJobId ? eventLog.items : []),
    [eventLog, activeJobId]
  )
  const filteredEvents = useMemo(() => {
    const q = logSearch.trim().toLowerCase()
    return events.filter((ev) => {
      if (logLevel !== 'ALL' && classifyEventLevel(ev) !== logLevel) return false
      if (q) {
        const hay = `${ev.kind} ${describeEvent(ev, isZh)} ${JSON.stringify(ev.payload)}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [events, isZh, logLevel, logSearch])

  const filteredJobs = useMemo(() => {
    const q = search.trim().toLowerCase()
    return jobs.filter((job) => {
      if (
        queueFilter === 'ACTIVE' &&
        !['created', 'planned', 'running', 'paused', 'verifying'].includes(job.status)
      ) {
        return false
      }
      if (queueFilter === 'COMPLETED' && job.status !== 'completed') return false
      if (queueFilter === 'FAILED' && !['failed', 'cancelled'].includes(job.status)) return false
      if (q && !`${job.title} ${job.job_id} ${job.source_format}`.toLowerCase().includes(q)) {
        return false
      }
      return true
    })
  }, [jobs, queueFilter, search])

  const executionPct =
    summary && summary.total_work_units > 0
      ? Math.round((summary.completed_work_units / summary.total_work_units) * 100)
      : summary && summary.translatable_blocks > 0
        ? Math.round(
            ((summary.translatable_blocks - summary.pending_blocks) / summary.translatable_blocks) *
              100
          )
        : summary
          ? 100
          : 0

  const verifiedPct =
    summary && summary.translatable_blocks > 0
      ? Math.round((summary.verified_blocks / summary.translatable_blocks) * 100)
      : summary
        ? 100
        : 0

  const handleCopyId = () => {
    if (!activeJobId) return
    void navigator.clipboard.writeText(activeJobId)
    setCopiedId(true)
    toast.push(t.quality.jobIdCopied, 'success')
    setTimeout(() => setCopiedId(false), 1500)
  }

  const handleConfirmDelete = () => {
    if (!confirmDeleteId) return
    const target = confirmDeleteId
    setConfirmDeleteId(null)
    deleteMutation.mutate(target, {
      onSuccess: () => {
        toast.push(isZh ? '已删除任务' : 'Job deleted', 'success')
        if (target === jobId) navigate('/jobs')
      },
    })
  }

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-5 p-4 sm:p-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-semibold tracking-[-0.02em]">
            <Activity className="size-5 text-primary" />
            {t.nav.missionControl}
          </h1>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {isZh
              ? '任务队列、实时进度与成品导出'
              : 'Job queue, live progress, and deliverables'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => { void refetchJobs(); void refetchSummary() }}>
            <RefreshCw />
            {isZh ? '刷新' : 'Refresh'}
          </Button>
          <Button size="sm" onClick={() => navigate('/wizard')}>
            <PlusCircle />
            {t.nav.newJob}
          </Button>
        </div>
      </div>

      {jobsError ? (
        <Card className="border-destructive/40 bg-destructive/5 p-4 text-sm text-destructive">
          {jobsError.message}
        </Card>
      ) : null}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Job Queue */}
        <Card className="flex flex-col overflow-hidden shadow-card lg:col-span-4">
          <div className="space-y-3 border-b border-border/70 p-3.5">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 size-3.5 text-muted-foreground" />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder={isZh ? '搜索书名或任务 ID…' : 'Search title or job ID…'}
                className="h-8 pl-8 text-xs"
              />
            </div>
            <div className="flex flex-wrap gap-1">
              {(
                [
                  ['ALL', isZh ? '全部' : 'All'],
                  ['ACTIVE', isZh ? '进行中' : 'Active'],
                  ['COMPLETED', isZh ? '已完成' : 'Completed'],
                  ['FAILED', isZh ? '失败' : 'Failed'],
                ] as const
              ).map(([f, label]) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setQueueFilter(f)}
                  className={cn(
                    'rounded-md px-2 py-1 text-[11px] font-medium transition-colors',
                    queueFilter === f
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted/50 text-muted-foreground hover:bg-muted hover:text-foreground'
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="max-h-[540px] divide-y divide-border/70 overflow-y-auto">
            {jobsLoading ? (
              <p className="p-4 text-xs text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</p>
            ) : filteredJobs.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted-foreground">
                <p>{t.mission.noActiveJobTitle}</p>
                <Button variant="link" size="sm" className="mt-1" onClick={() => navigate('/wizard')}>
                  {t.nav.newJob}
                </Button>
              </div>
            ) : (
              filteredJobs.map((job) => {
                const selected = job.job_id === activeJobId
                return (
                  <button
                    key={job.job_id}
                    type="button"
                    onClick={() => navigate(`/jobs/${encodeURIComponent(job.job_id)}`)}
                    className={cn(
                      'flex w-full items-start justify-between gap-2 px-3.5 py-3 text-left transition-colors',
                      selected ? 'bg-accent/70' : 'hover:bg-muted/35'
                    )}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-medium text-foreground">{job.title}</div>
                      <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
                        {job.job_id} · {job.source_format.toUpperCase()} → {job.target_lang}
                      </div>
                    </div>
                    <Badge variant="outline" className={cn('shrink-0 text-[10px]', statusBadgeTone(job.status))}>
                      {formatJobStatusLabel(job.status, isZh)}
                    </Badge>
                  </button>
                )
              })
            )}
          </div>
        </Card>

        {/* Right: Active Job Dashboard */}
        <div className="space-y-4 lg:col-span-8">
          {!summary ? (
            <Card className="flex flex-col items-center justify-center p-12 text-center shadow-card">
              <Activity className="mb-3 size-8 text-muted-foreground/60" />
              <p className="text-sm font-medium">{t.mission.noActiveJobTitle}</p>
              <p className="mt-1 text-xs text-muted-foreground">
                {isZh ? '点击「新建翻译任务」上传书籍即可开始编译。' : 'Create a new translation job to start compiling a book.'}
              </p>
              <Button size="sm" className="mt-4" onClick={() => navigate('/wizard')}>
                <PlusCircle />
                {t.nav.newJob}
              </Button>
            </Card>
          ) : (
            <>
              <Card className="p-5 shadow-card">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="truncate text-lg font-semibold">{summary.job.title}</h2>
                      <Badge variant="outline" className={statusBadgeTone(summary.job.status)}>
                        {formatJobStatusLabel(summary.job.status, isZh)}
                      </Badge>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <button
                        type="button"
                        onClick={handleCopyId}
                        className="inline-flex items-center gap-1 rounded border border-border bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] hover:text-foreground"
                      >
                        {summary.job.job_id}
                        {copiedId ? <CheckCheck className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
                      </button>
                      <span>
                        {summary.job.source_format.toUpperCase()} → {summary.job.target_lang} · {summary.job.profile}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {summary.job.status === 'completed' ||
                    (summary.job.status === 'verifying' &&
                      summary.completed_work_units >= summary.total_work_units) ? (
                      <>
                        <Button size="sm" asChild>
                          <Link to={`/jobs/${encodeURIComponent(summary.job.job_id)}/review`}>
                            <SplitSquareVertical />
                            {t.nav.reviewWorkbench}
                          </Link>
                        </Button>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => runMutation.mutate(false)}
                          disabled={runMutation.isPending || isRunning}
                        >
                          <Play />
                          {isZh ? '重新运行' : 'Re-run'}
                        </Button>
                      </>
                    ) : (
                      <>
                        <Button
                          size="sm"
                          onClick={() => runMutation.mutate(false)}
                          disabled={runMutation.isPending || isRunning}
                        >
                          <Play />
                          {isPaused
                            ? isZh
                              ? '继续翻译'
                              : 'Resume'
                            : isZh
                              ? '运行翻译'
                              : 'Run LLM'}
                        </Button>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => runMutation.mutate(true)}
                          disabled={runMutation.isPending || isRunning}
                        >
                          Dry-run
                        </Button>
                      </>
                    )}
                    {isRunning ? (
                      <>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() =>
                            pauseMutation.mutate(undefined, {
                              onSuccess: () =>
                                toast.push(
                                  isZh
                                    ? '任务已暂停，已完成进度已安全保留，随时可点击继续'
                                    : 'Job paused; completed progress preserved',
                                  'info'
                                ),
                              onError: (err) => toast.push(err.message, 'error'),
                            })
                          }
                          disabled={pauseMutation.isPending}
                        >
                          <Pause />
                          {isZh ? '暂停' : 'Pause'}
                        </Button>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => cancelMutation.mutate()}
                          disabled={cancelMutation.isPending}
                        >
                          <Square />
                          {isZh ? '停止' : 'Cancel'}
                        </Button>
                      </>
                    ) : null}
                    <Button
                      variant="ghost"
                      size="icon"
                      className="size-8 text-muted-foreground hover:text-destructive"
                      onClick={() => setConfirmDeleteId(summary.job.job_id)}
                      title={isZh ? '删除任务' : 'Delete job'}
                    >
                      <Trash2 className="size-4" />
                    </Button>
                  </div>
                </div>

                {/* Progress + KPIs */}
                <div className="mt-4 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="text-muted-foreground">
                      {isZh ? '翻译执行进度' : 'Translation Execution'}
                    </span>
                    <span className="font-mono font-medium">
                      {summary.completed_work_units}/{summary.total_work_units}{' '}
                      {isZh ? '单元' : 'units'} ({executionPct}%)
                      <span className="ml-2 text-muted-foreground">
                        · {isZh ? '门禁通过' : 'Verified'} {summary.verified_blocks}/
                        {summary.translatable_blocks} ({verifiedPct}%)
                      </span>
                    </span>
                  </div>
                  <Progress value={executionPct} className="h-2" />
                </div>

                {isRunning ? (
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-blue-500/30 bg-blue-500/5 px-3 py-2.5 text-xs text-blue-800 dark:text-blue-300">
                    <div className="flex items-start gap-2">
                      <Loader2 className="mt-0.5 size-4 shrink-0 animate-spin" />
                      <div>
                        <p className="font-medium">
                          {activeRepairProgress
                            ? isZh
                              ? `正在逐块单块修复告警块：${activeRepairProgress.current}/${activeRepairProgress.total}（已通过 ${activeRepairProgress.fixed} 块 · 当前 ${activeRepairProgress.blockId}）`
                              : `Repairing flagged blocks: ${activeRepairProgress.current}/${activeRepairProgress.total} (${activeRepairProgress.fixed} fixed · ${activeRepairProgress.blockId})`
                            : summary.completed_work_units >= summary.total_work_units &&
                                summary.total_work_units > 0
                              ? isZh
                                ? '正在后台逐块重译告警块并重新校验门禁，请稍候…'
                                : 'Re-translating flagged blocks individually in the background…'
                              : isZh
                                ? `翻译流水线执行中：已完成 ${summary.completed_work_units}/${summary.total_work_units} 个工作单元…`
                                : `Translation pipeline running: ${summary.completed_work_units}/${summary.total_work_units} work units…`}
                        </p>
                        <p className="mt-0.5 opacity-85">
                          {isZh
                            ? '运行期间已锁定重复提交，完成后将自动刷新结果并提示。'
                            : 'Duplicate triggers are locked while running; results will refresh automatically.'}
                        </p>
                      </div>
                    </div>
                  </div>
                ) : null}

                {isPaused ? (
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-900 dark:text-amber-200">
                    <div className="flex items-start gap-2">
                      <Pause className="mt-0.5 size-4 shrink-0" />
                      <div>
                        <p className="font-medium">
                          {isZh
                            ? '任务已暂停（或已从上次服务重启中自动恢复）'
                            : 'Job paused (or recovered cleanly after server restart)'}
                        </p>
                        <p className="mt-0.5 opacity-85">
                          {isZh
                            ? `已安全保留 ${summary.completed_work_units}/${summary.total_work_units} 个已完成单元；点击右侧按钮即可从断点无缝继续。`
                            : `${summary.completed_work_units}/${summary.total_work_units} completed unit(s) preserved. Resume seamlessly from the checkpoint.`}
                        </p>
                      </div>
                    </div>
                    <Button
                      size="sm"
                      className="h-7 shrink-0 text-xs"
                      disabled={runMutation.isPending}
                      onClick={() => runMutation.mutate(false)}
                    >
                      <Play className="size-3.5" />
                      {isZh ? '从断点继续' : 'Resume'}
                    </Button>
                  </div>
                ) : null}

                {summary.usage &&
                ((summary.usage.llm_requests ?? 0) > 0 ||
                  (summary.usage.prompt_tokens ?? 0) > 0 ||
                  ((summary.usage.translated_src_chars ?? 0) > 0 &&
                    (summary.usage.elapsed_ms ?? 0) > 50)) ? (
                  <TelemetryStrip
                    usage={summary.usage}
                    remainingSrcChars={summary.remaining_src_chars ?? 0}
                    isRunning={isRunning}
                    isZh={isZh}
                  />
                ) : null}

                {activeLivePreview ? (
                  <div className="mt-3 rounded-lg border border-border/80 bg-muted/25 px-3 py-2.5 text-xs">
                    <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                      <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
                        <Sparkles className="size-3.5 text-primary" />
                        {isZh ? '实时双语预览' : 'Live Bilingual Preview'}
                      </span>
                      {activeLivePreview.blockId ? (
                        <span className="font-mono text-[10px]">{activeLivePreview.blockId}</span>
                      ) : null}
                    </div>
                    <div className="grid gap-2 sm:grid-cols-2">
                      <p className="line-clamp-2 rounded bg-background/70 px-2 py-1.5 text-[11px] text-muted-foreground">
                        {activeLivePreview.sourceExcerpt}
                      </p>
                      <p className="line-clamp-2 rounded bg-background px-2 py-1.5 text-[11px] text-foreground">
                        {activeLivePreview.translatedExcerpt}
                      </p>
                    </div>
                  </div>
                ) : null}

                {summary.job.status === 'verifying' ? (
                  <div
                    className={cn(
                      'mt-3 flex flex-wrap items-start justify-between gap-3 rounded-lg border px-3 py-2.5 text-xs',
                      summary.open_critical_issues > 0 || summary.open_major_issues > 0
                        ? 'border-amber-500/30 bg-amber-500/5 text-amber-800 dark:text-amber-300'
                        : 'border-emerald-500/30 bg-emerald-500/5 text-emerald-800 dark:text-emerald-300'
                    )}
                  >
                    <div className="flex items-start gap-2">
                      {summary.open_critical_issues > 0 || summary.open_major_issues > 0 ? (
                        <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                      ) : (
                        <ShieldCheck className="mt-0.5 size-4 shrink-0" />
                      )}
                      <div>
                        <p className="font-medium">
                          {summary.open_critical_issues > 0 || summary.open_major_issues > 0
                            ? activeRepairResult
                              ? isZh
                                ? `自动重译已结束：已修复 ${activeRepairResult.fixed}/${activeRepairResult.attempted} 块，仍有 ${summary.needs_review_blocks + summary.pending_blocks} 块需人工审校或强制导出`
                                : `Auto-repair finished: fixed ${activeRepairResult.fixed}/${activeRepairResult.attempted}, ${summary.needs_review_blocks + summary.pending_blocks} block(s) still require review`
                              : isZh
                                ? `翻译已全部执行完毕（${summary.completed_work_units}/${summary.total_work_units} 单元），当前等待审校或导出`
                                : `Translation finished (${summary.completed_work_units}/${summary.total_work_units} units) — awaiting review or export`
                            : isTrialScope
                              ? isZh
                                ? '已选试译章节校验全部通过，确认满意后可点击下方按钮展开剩余章节'
                                : 'Selected trial chapters passed verification — expand remaining chapters below when ready'
                              : isZh
                                ? '翻译与硬不变量校验全部通过（100%），可直接编译导出成品'
                                : 'All blocks translated and verified (100%) — ready to compile deliverables'}
                        </p>
                        {summary.open_critical_issues > 0 || summary.open_major_issues > 0 ? (
                          <p className="mt-0.5 opacity-90">
                            {activeRepairResult
                              ? isZh
                                ? `剩余 ${summary.open_critical_issues} 项严重 / ${summary.open_major_issues} 项重要告警属于模型单块重译仍无法自动通过的硬门禁项，建议直接前往审校工作台微调，或在下方勾选强制导出。`
                                : `Remaining ${summary.open_critical_issues} critical / ${summary.open_major_issues} major issue(s) could not be resolved automatically. Review manually or force export below.`
                              : isZh
                                ? `检出 ${summary.open_critical_issues} 项严重 / ${summary.open_major_issues} 项重要告警${
                                    !isTrialScope && summary.pending_blocks > 0
                                      ? `（含 ${summary.pending_blocks} 个漏译块）`
                                      : ''
                                  }。可点击右侧「一键重译告警块」自动单块修复，前往审校工作台手动微调，或勾选强制导出。`
                                : `${summary.open_critical_issues} critical / ${summary.open_major_issues} major finding(s)${
                                    !isTrialScope && summary.pending_blocks > 0
                                      ? ` (${summary.pending_blocks} untranslated)`
                                      : ''
                                  }. Auto-repair flagged blocks, edit in Review Workbench, or force export below.`}
                          </p>
                        ) : null}
                      </div>
                    </div>
                    {repairableBlockCount > 0 ? (
                      <div className="flex shrink-0 flex-wrap items-center gap-2">
                        {activeRepairResult ? (
                          <Button size="sm" className="h-7 text-xs" asChild>
                            <Link to={`/jobs/${encodeURIComponent(summary.job.job_id)}/review`}>
                              <SplitSquareVertical className="size-3.5" />
                              {isZh ? '去审校工作台修复' : 'Open Review'}
                            </Link>
                          </Button>
                        ) : null}
                        <Button
                          size="sm"
                          variant="outline"
                          className="h-7 border-amber-500/40 bg-background text-xs"
                          disabled={runMutation.isPending || isRunning}
                          onClick={() => {
                            setLastRepairResult(null)
                            runMutation.mutate(
                              { dryRun: false, repairFlagged: true },
                              {
                                onSuccess: (res) => {
                                  if (res.already_running) {
                                    toast.push(
                                      isZh ? '重译任务已在运行中，请稍候…' : 'Repair is already running…',
                                      'info'
                                    )
                                  } else {
                                    toast.push(
                                      isZh
                                        ? `已启动单块重译（共 ${repairableBlockCount} 块），请等待进度完成…`
                                        : `Started single-block repair (${repairableBlockCount} blocks)…`,
                                      'success'
                                    )
                                  }
                                },
                                onError: (err) => toast.push(err.message, 'error'),
                              }
                            )
                          }}
                        >
                          {runMutation.isPending || isRunning ? (
                            <Loader2 className="size-3.5 animate-spin" />
                          ) : (
                            <Sparkles className="size-3.5" />
                          )}
                          {runMutation.isPending || isRunning
                            ? isZh
                              ? '重译修复中…'
                              : 'Repairing…'
                            : activeRepairResult
                              ? isZh
                                ? `再次重译 (${repairableBlockCount})`
                                : `Retry (${repairableBlockCount})`
                              : isZh
                                ? `一键重译告警块 (${repairableBlockCount})`
                                : `Auto-repair (${repairableBlockCount})`}
                        </Button>
                      </div>
                    ) : null}
                  </div>
                ) : null}

                <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <MiniMetric
                    label={isZh ? '门禁通过' : 'Verified'}
                    value={`${summary.verified_blocks}/${summary.translatable_blocks} (${verifiedPct}%)`}
                  />
                  <MiniMetric
                    label={isZh ? '待审校块' : 'Needs Review'}
                    value={String(summary.needs_review_blocks)}
                  />
                  <MiniMetric
                    label={isZh ? '门禁异常' : 'Gate Issues'}
                    value={`${summary.open_critical_issues}C / ${summary.open_major_issues}M`}
                  />
                  <MiniMetric
                    label={isZh ? '已生成成品' : 'Deliverables'}
                    value={String(summary.artifacts.length)}
                  />
                </div>

                <StaleRecompileBanner
                  jobId={summary.job.job_id}
                  stalePlan={stalePlan}
                  isRunning={isRunning}
                  isZh={isZh}
                  className="mt-4"
                />

                {summary.job.config?.trial_scope &&
                Number(summary.job.config?.remaining_section_count ?? 0) > 0 ? (
                  <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-sky-500/35 bg-sky-500/10 px-3.5 py-2.5 text-xs text-sky-950 dark:text-sky-200">
                    <div>
                      <p className="font-semibold">
                        {isZh
                          ? `章节试译模式：还有 ${String(summary.job.config.remaining_section_count)} 章尚未翻译`
                          : `Chapter Trial Scope: ${String(summary.job.config.remaining_section_count)} section(s) remaining`}
                      </p>
                      <p className="mt-0.5 opacity-85">
                        {isZh
                          ? '确认文风与术语无误后，展开剩余章节（已译章节零重复扣费）。'
                          : 'Expand remaining sections with zero rework on completed trial chapters.'}
                      </p>
                    </div>
                    <Button
                      size="sm"
                      className="h-7 shrink-0 text-xs"
                      disabled={expandScopeMutation.isPending || isRunning}
                      onClick={() =>
                        expandScopeMutation.mutate(
                          { execute: true },
                          {
                            onSuccess: (res) => {
                              const addedCount = res.added_sections?.length ?? 0
                              const unitCount = res.scheduled_work_units ?? 0
                              toast.push(
                                isZh
                                  ? `已展开剩余 ${addedCount} 章（${unitCount} 个单元）并启动翻译`
                                  : `Expanded ${addedCount} remaining section(s) (${unitCount} unit(s))`,
                                'success'
                              )
                            },
                            onError: (err) => toast.push(err.message, 'error'),
                          }
                        )
                      }
                    >
                      {expandScopeMutation.isPending ? (
                        <Loader2 className="size-3.5 animate-spin" />
                      ) : (
                        <Play className="size-3.5" />
                      )}
                      {isZh
                        ? `一键翻译剩余 ${String(summary.job.config.remaining_section_count)} 章`
                        : `Translate Remaining ${String(summary.job.config.remaining_section_count)}`}
                    </Button>
                  </div>
                ) : null}

                <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-border/70 pt-4">
                  {!(
                    summary.job.status === 'completed' ||
                    (summary.job.status === 'verifying' &&
                      summary.completed_work_units >= summary.total_work_units)
                  ) ? (
                    <Button variant="secondary" size="sm" asChild>
                      <Link to={`/jobs/${encodeURIComponent(summary.job.job_id)}/review`}>
                        <SplitSquareVertical />
                        {t.nav.reviewWorkbench}
                        <ArrowUpRight />
                      </Link>
                    </Button>
                  ) : null}
                  <Button variant="secondary" size="sm" asChild>
                    <Link to={`/jobs/${encodeURIComponent(summary.job.job_id)}/quality`}>
                      <ShieldCheck />
                      {t.nav.qualityGate}
                      <ArrowUpRight />
                    </Link>
                  </Button>
                  {sysInfo?.strong_model || providers.some((p) => (p.role ?? 'fast') !== 'vision') ? (
                    <div className="inline-flex flex-wrap items-center gap-1.5">
                      {providers.some((p) => (p.role ?? 'fast') !== 'vision') ? (
                        <Select value={cascadeTarget} onValueChange={setCascadeTarget}>
                          <SelectTrigger className="h-8 w-52 text-xs">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            {sysInfo?.strong_model ? (
                              <SelectItem value="__auto__">
                                {isZh ? `默认强模型 (${sysInfo.strong_model})` : `Default (${sysInfo.strong_model})`}
                              </SelectItem>
                            ) : (
                              <SelectItem value="__auto__">
                                {isZh ? '自动选择强模型供应商' : 'Auto strong provider'}
                              </SelectItem>
                            )}
                            {[
                              ...providers.filter((p) => p.role === 'strong'),
                              ...providers.filter((p) => (p.role ?? 'fast') === 'fast'),
                            ].map((p) => (
                              <SelectItem key={p.name} value={p.name}>
                                {p.name} · {p.model}{p.role === 'strong' ? ' [Strong]' : ''}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      ) : null}
                      <Button
                        variant="outline"
                        size="sm"
                        disabled={cascadeMutation.isPending || isRunning}
                        onClick={() => {
                          const textProvs = providers.filter((p) => (p.role ?? 'fast') !== 'vision')
                          const fallbackProv =
                            textProvs.find((p) => p.role === 'strong')?.name ??
                            textProvs.find((p) => !p.is_default)?.name ??
                            textProvs[0]?.name
                          const payload =
                            cascadeTarget !== '__auto__'
                              ? { strong_provider: cascadeTarget }
                              : sysInfo?.strong_model
                                ? {}
                                : fallbackProv
                                  ? { strong_provider: fallbackProv }
                                  : {}
                          cascadeMutation.mutate(payload, {
                            onSuccess: (rep) =>
                              toast.push(
                                isZh
                                  ? `强模型级联润色完成（${rep.strong_model}）：接受 ${rep.accepted_count}/${rep.candidates_selected} 块，QE ${rep.avg_qe_before.toFixed(3)} → ${rep.avg_qe_after.toFixed(3)}`
                                  : `Strong-model cascade (${rep.strong_model}): accepted ${rep.accepted_count}/${rep.candidates_selected}, QE ${rep.avg_qe_before.toFixed(3)} -> ${rep.avg_qe_after.toFixed(3)}`,
                                'success'
                              ),
                            onError: (err) => toast.push(err.message, 'error'),
                          })
                        }}
                      >
                        {cascadeMutation.isPending ? (
                          <Loader2 className="size-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="size-3.5" />
                        )}
                        {isZh ? '强模型精修' : 'Cascade Polish'}
                      </Button>
                    </div>
                  ) : null}
                </div>
              </Card>

              {/* Tabs: Deliverables / Book Memory / Gate Issues / Live Events */}
              <Tabs defaultValue="deliverables" className="w-full">
                <TabsList className="h-auto max-w-full flex-wrap justify-start">
                  <TabsTrigger value="deliverables">
                    {isZh ? '成品编译与预览' : 'Deliverables'} ({summary.artifacts.length})
                  </TabsTrigger>
                  <TabsTrigger value="memory">
                    {isZh ? '全书记忆与术语' : 'Book Memory'}
                  </TabsTrigger>
                  <TabsTrigger value="issues">
                    {isZh ? '质量门禁告警' : 'Gate Findings'} ({issues.length})
                  </TabsTrigger>
                  <TabsTrigger value="events">
                    {isZh ? '实时事件流' : 'Live Activity'} ({events.length})
                  </TabsTrigger>
                </TabsList>

                <TabsContent value="memory">
                  <BookMemoryPanel key={summary.job.job_id} jobId={summary.job.job_id} isZh={isZh} />
                </TabsContent>

                <TabsContent value="deliverables">
                  <Card className="shadow-card">
                    <CardContent className="space-y-4 p-4">
                      <div className="flex flex-wrap items-end gap-2.5">
                        <div className="space-y-1">
                          <span className="text-[11px] text-muted-foreground">
                            {isZh ? '格式' : 'Format'}
                          </span>
                          <Select
                            value={exportFormat}
                            onValueChange={(v) => {
                              const nextFmt = v as ExportFormat
                              setExportFormat(nextFmt)
                              if (nextFmt !== 'pdf' && effectiveLayout.startsWith('facsimile')) {
                                setJobLayout('single')
                              }
                            }}
                          >
                            <SelectTrigger className="h-8 w-36 text-xs">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              <SelectItem value="pdf">PDF</SelectItem>
                              <SelectItem value="epub">EPUB 3</SelectItem>
                              <SelectItem value="html">HTML5 Reader</SelectItem>
                              <SelectItem value="markdown">Markdown</SelectItem>
                              <SelectItem value="docx">DOCX</SelectItem>
                            </SelectContent>
                          </Select>
                        </div>

                        <div className="space-y-1">
                          <span className="text-[11px] text-muted-foreground">
                            {isZh ? '排版' : 'Layout'}
                          </span>
                          <Select
                            value={effectiveLayout}
                            onValueChange={(v) => setJobLayout(v as LayoutVariant)}
                          >
                            <SelectTrigger className="h-8 w-48 text-xs">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              <SelectItem value="single">{isZh ? '单栏出版（Typst）' : 'Single Column (Typst)'}</SelectItem>
                              <SelectItem value="two-col">{isZh ? '双栏学术（Typst）' : 'Two-Column (Typst)'}</SelectItem>
                              <SelectItem value="bilingual">{isZh ? '双语对照（Typst）' : 'Bilingual (Typst)'}</SelectItem>
                              {exportFormat === 'pdf' && isPdfSource ? (
                                <>
                                  <SelectItem value="facsimile" disabled={!sysInfo?.facsimile_available}>
                                    {isZh ? '原版保真（BabelDOC）' : 'Facsimile (BabelDOC)'}
                                  </SelectItem>
                                  <SelectItem
                                    value="facsimile-bilingual"
                                    disabled={!sysInfo?.facsimile_available}
                                  >
                                    {isZh ? '原版双语（BabelDOC）' : 'Facsimile Bilingual (BabelDOC)'}
                                  </SelectItem>
                                </>
                              ) : null}
                            </SelectContent>
                          </Select>
                        </div>

                        <Button
                          size="sm"
                          disabled={exportMutation.isPending}
                          onClick={() => {
                            exportMutation.mutate(
                              {
                                export_format: exportFormat,
                                layout: effectiveLayout,
                                allow_issues: allowIssues,
                              },
                              {
                                onSuccess: (res) =>
                                  toast.push(
                                    res.fallback_used
                                      ? isZh
                                        ? `原版保真异常已自动降级为 Typst 重排：${artifactFilename(res.artifact)}（${res.fallback_reason}）`
                                        : `Facsimile fell back to Typst reflow: ${artifactFilename(res.artifact)} (${res.fallback_reason})`
                                      : isZh
                                        ? `已导出：${artifactFilename(res.artifact)}`
                                        : `Exported ${artifactFilename(res.artifact)}`,
                                    res.fallback_used ? 'info' : 'success'
                                  ),
                                onError: (err) => toast.push(err.message, 'error'),
                              }
                            )
                          }}
                        >
                          <FileOutput />
                          {exportMutation.isPending
                            ? isZh
                              ? '编译中…'
                              : 'Compiling…'
                            : allowIssues &&
                                (summary.open_critical_issues > 0 || summary.open_major_issues > 0)
                              ? isZh
                                ? '强制编译导出'
                                : 'Force Export'
                              : isZh
                                ? '编译导出'
                                : 'Export'}
                        </Button>
                      </div>

                      {summary.open_critical_issues > 0 || summary.open_major_issues > 0 ? (
                        <div className="flex items-center gap-2 rounded-md border border-amber-500/30 bg-amber-500/5 px-3 py-2">
                          <Checkbox
                            id="mc-allow-issues"
                            checked={allowIssues}
                            onCheckedChange={(v) => setAllowIssues(Boolean(v))}
                          />
                          <Label
                            htmlFor="mc-allow-issues"
                            className="cursor-pointer text-xs text-amber-800 dark:text-amber-300"
                          >
                            {isZh
                              ? `忽略当前 ${summary.open_critical_issues} 项严重 / ${summary.open_major_issues} 项重要门禁告警强制导出（成品可能含局部待修译文）`
                              : `Force export despite ${summary.open_critical_issues} critical / ${summary.open_major_issues} major gate issue(s)`}
                          </Label>
                        </div>
                      ) : null}

                      {summary.artifacts.length === 0 ? (
                        <p className="text-xs text-muted-foreground">
                          {isZh ? '尚无导出成品，选择格式与排版后点击「编译导出」。' : 'No deliverables yet.'}
                        </p>
                      ) : (
                        <div className="divide-y divide-border rounded-lg border border-border">
                          {summary.artifacts.map((art) => (
                            <div
                              key={art.artifact_id}
                              className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-xs"
                            >
                              <div className="min-w-0">
                                <div className="flex items-center gap-2 font-medium">
                                  <Badge variant="secondary" className="font-mono text-[10px] uppercase">
                                    {art.format}
                                  </Badge>
                                  <span>{formatLayoutLabel(art.layout_variant, isZh, art.format)}</span>
                                  <span className="font-mono text-muted-foreground">
                                    {formatArtifactSize(art.size_bytes)}
                                  </span>
                                </div>
                                <div className="truncate font-mono text-[11px] text-muted-foreground">
                                  {artifactFilename(art)}
                                </div>
                              </div>
                              <div className="flex items-center gap-1.5">
                                {isPreviewableArtifact(art) ? (
                                  <Button
                                    variant="outline"
                                    size="sm"
                                    className="h-7 text-xs"
                                    onClick={() => setPreviewItem(art)}
                                  >
                                    <Eye />
                                    {t.quality.previewAction}
                                  </Button>
                                ) : null}
                                <Button
                                  variant="secondary"
                                  size="sm"
                                  className="h-7 text-xs"
                                  onClick={() =>
                                    triggerBrowserDownload(
                                      artifactDownloadUrl(summary.job.job_id, art.artifact_id),
                                      artifactFilename(art)
                                    )
                                  }
                                >
                                  <Download />
                                  {t.quality.downloadAction}
                                </Button>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="issues">
                  <Card className="p-4 shadow-card">
                    {issues.length === 0 ? (
                      <p className="text-xs text-muted-foreground">
                        {isZh ? '所有硬不变量门禁均已通过。' : 'All hard-invariant gates are passing.'}
                      </p>
                    ) : (
                      <ul className="space-y-2 text-xs">
                        {issues.map((iss) => (
                          <li
                            key={iss.id}
                            className="flex items-start justify-between gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2"
                          >
                            <div className="flex items-start gap-2">
                              <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-amber-600" />
                              <span>
                                <strong className="font-mono uppercase">{iss.severity}</strong> ·{' '}
                                <span className="font-mono">{iss.gate}</span>
                                {iss.block_id ? ` (${iss.block_id})` : ''}: {iss.message}
                              </span>
                            </div>
                            <Button
                              variant="link"
                              size="sm"
                              className="h-auto p-0 text-xs"
                              onClick={() =>
                                navigate(`/jobs/${encodeURIComponent(summary.job.job_id)}/review`)
                              }
                            >
                              {isZh ? '去审校' : 'Review'}
                            </Button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </Card>
                </TabsContent>

                <TabsContent value="events">
                  <Card className="space-y-3 p-4 shadow-card">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1">
                        {(['ALL', 'INFO', 'WARN', 'ERROR'] as LogLevel[]).map((lvl) => (
                          <button
                            key={lvl}
                            type="button"
                            onClick={() => setLogLevel(lvl)}
                            className={cn(
                              'rounded-md px-2 py-1 text-[11px] font-medium transition-colors',
                              logLevel === lvl
                                ? 'bg-primary text-primary-foreground'
                                : 'bg-muted/50 text-muted-foreground hover:bg-muted'
                            )}
                          >
                            {lvl}
                          </button>
                        ))}
                      </div>
                      <div className="relative w-full max-w-xs">
                        <Search className="pointer-events-none absolute left-2.5 top-2 size-3.5 text-muted-foreground" />
                        <Input
                          value={logSearch}
                          onChange={(e) => setLogSearch(e.target.value)}
                          placeholder={isZh ? '搜索事件日志…' : 'Search events…'}
                          className="h-7 pl-8 text-xs"
                        />
                      </div>
                    </div>

                    {filteredEvents.length === 0 ? (
                      <p className="text-xs text-muted-foreground">
                        {events.length === 0
                          ? isZh
                            ? '正在监听 SSE 事件流…'
                            : 'Listening to job SSE stream…'
                          : isZh
                            ? '没有匹配当前筛选条件的事件。'
                            : 'No events match the active filter.'}
                      </p>
                    ) : (
                      <div className="max-h-72 space-y-1.5 overflow-y-auto font-mono text-[11px]">
                        {filteredEvents.map((ev) => {
                          const lvl = classifyEventLevel(ev)
                          return (
                            <div
                              key={ev.seq}
                              className="flex items-start gap-2 border-b border-border/40 pb-1.5"
                            >
                              <span className="shrink-0 text-muted-foreground">#{ev.seq}</span>
                              <span
                                className={cn(
                                  'shrink-0 rounded px-1 text-[10px] font-semibold',
                                  lvl === 'ERROR'
                                    ? 'bg-destructive/15 text-destructive'
                                    : lvl === 'WARN'
                                      ? 'bg-amber-500/15 text-amber-700 dark:text-amber-400'
                                      : 'bg-primary/10 text-primary'
                                )}
                              >
                                {lvl}
                              </span>
                              <span className="font-sans text-xs text-foreground">
                                {describeEvent(ev, isZh)}
                              </span>
                            </div>
                          )
                        })}
                      </div>
                    )}
                  </Card>
                </TabsContent>
              </Tabs>
            </>
          )}
        </div>
      </div>

      <ConfirmDialog
        open={Boolean(confirmDeleteId)}
        title={isZh ? '确认删除该任务？' : 'Delete this job?'}
        body={
          isZh
            ? '删除后将移除任务记录、译文块与已生成的成品文件，无法撤销。'
            : 'This permanently deletes the job, translated blocks, and exported artifacts.'
        }
        confirmLabel={isZh ? '删除' : 'Delete'}
        cancelLabel={t.common.cancel}
        danger
        onConfirm={handleConfirmDelete}
        onCancel={() => setConfirmDeleteId(null)}
      />

      {previewItem && summary ? (
        <PreviewDrawer
          jobId={summary.job.job_id}
          item={previewItem}
          onClose={() => setPreviewItem(null)}
        />
      ) : null}
    </div>
  )
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-border/70 bg-background/60 px-3 py-2">
      <div className="text-[11px] text-muted-foreground">{label}</div>
      <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">{value}</div>
    </div>
  )
}

function TelemetryStrip({
  usage,
  remainingSrcChars,
  isRunning,
  isZh,
}: {
  usage: JobUsageRecord
  remainingSrcChars: number
  isRunning: boolean
  isZh: boolean
}) {
  const promptTok = usage.prompt_tokens ?? 0
  const completionTok = usage.completion_tokens ?? 0
  const cachedTok = usage.cached_tokens ?? 0
  const requests = usage.llm_requests ?? 0
  const translatedChars = usage.translated_src_chars ?? 0
  const elapsedSec = (usage.elapsed_ms ?? 0) / 1000
  const charsPerSec = elapsedSec > 0.05 && translatedChars > 0 ? translatedChars / elapsedSec : 0
  const etaSeconds =
    isRunning && charsPerSec > 0 && remainingSrcChars > 0 ? remainingSrcChars / charsPerSec : null
  const cacheHitPct = promptTok > 0 ? Math.min(100, Math.round((cachedTok / promptTok) * 100)) : 0

  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-lg border border-border/70 bg-muted/20 px-3 py-2 text-[11px] text-muted-foreground">
      <span className="inline-flex items-center gap-1 font-medium text-foreground">
        <Gauge className="size-3.5 text-primary" />
        {isZh ? '实时遥测' : 'Telemetry'}
      </span>
      {promptTok > 0 || completionTok > 0 ? (
        <span className="font-mono">
          {isZh ? 'Tokens：' : 'Tokens: '}
          <strong className="text-foreground">{formatCompactCount(promptTok)}</strong>
          {' in / '}
          <strong className="text-foreground">{formatCompactCount(completionTok)}</strong>
          {' out'}
        </span>
      ) : null}
      {cachedTok > 0 ? (
        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-600/25 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:text-emerald-400">
          {isZh ? '缓存命中' : 'Cache'} {cacheHitPct}% ({formatCompactCount(cachedTok)})
        </span>
      ) : null}
      {charsPerSec > 0 ? (
        <span className="font-mono">
          {isZh ? '吞吐：' : 'Speed: '}
          <strong className="text-foreground">{Math.round(charsPerSec)}</strong>
          {isZh ? ' 字/秒' : ' ch/s'}
        </span>
      ) : null}
      {etaSeconds !== null ? (
        <span className="font-mono">
          {isZh ? '预计剩余：' : 'ETA: '}
          <strong className="text-foreground">{formatEtaSeconds(etaSeconds, isZh)}</strong>
        </span>
      ) : null}
      {requests > 0 ? (
        <span className="font-mono">
          {requests} {isZh ? '次请求' : 'req'}
        </span>
      ) : null}
    </div>
  )
}

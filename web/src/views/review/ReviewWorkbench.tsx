import React, { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useVirtualizer } from '@tanstack/react-virtual'
import {
  AlertTriangle,
  ArrowDownWideNarrow,
  ArrowLeft,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  FileImage,
  FileOutput,
  FileText,
  List,
  Loader2,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldAlert,
  Sparkles,
  SplitSquareVertical,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { SidebarTrigger } from '@/components/ui/sidebar'
import { useSidebar } from '@/components/ui/sidebar-context'
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from '@/components/ui/resizable'
import { Textarea } from '@/components/ui/textarea'
import { formatBlockStatusLabel } from '@/views/mission-control/eventHelpers'
import { useToast } from '@/components/ui/useToast'
import { cn } from '@/lib/utils'
import { PdfBlobFrame } from '@/components/content/PdfBlobFrame'
import {
  pagePreviewPdfUrl,
  sourcePageImageUrl,
  type BlockRecord,
  type BlockSortMode,
} from '@/api/client'
import {
  useEditBlock,
  useExportJob,
  useGlossaries,
  useJobBlocks,
  useJobIssues,
  useJobStale,
  useJobSummary,
  useProviders,
  useQeSummary,
  useRefineBlock,
  useScoreJobQe,
  useSystemInfo,
} from '@/queries/useUbtQueries'
import { useUiStore } from '@/store/uiStore'
import { useI18n } from '@/i18n/useI18n'
import {
  artifactFilename,
  resolveDefaultExportLayout,
} from '@/views/quality-gate/artifactHelpers'
import { AnchorIntegrityNotice } from './AnchorIntegrityNotice'
import {
  qeRiskBadgeTone,
  qeSpanCategoryLabel,
  qeSpanHighlightClass,
  sliceHighlightedSegments,
} from './qeHelpers'

const RichText = React.lazy(() =>
  import('@/components/content/RichText').then((m) => ({ default: m.RichText }))
)

const DRAFT_PREFIX = 'ubt_review_drafts:'

function readDrafts(jobId: string): Record<string, string> {
  if (!jobId) return {}
  try {
    const raw = sessionStorage.getItem(DRAFT_PREFIX + jobId)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as Record<string, unknown>
    const out: Record<string, string> = {}
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === 'string') out[k] = v
    }
    return out
  } catch {
    return {}
  }
}

function SourcePageImage({
  src,
  pageNum,
  isZh,
  onSwitchToLivePdf,
}: {
  src: string
  pageNum: number
  isZh: boolean
  onSwitchToLivePdf: () => void
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null)
  const [retryCount, setRetryCount] = useState(0)
  const effectiveSrc = retryCount > 0 ? `${src}${src.includes('?') ? '&' : '?'}r=${retryCount}` : src
  const hasError = failedSrc === effectiveSrc

  if (hasError) {
    return (
      <div className="flex w-full flex-col items-center justify-center gap-2.5 rounded-lg border border-dashed border-border bg-muted/20 px-4 py-10 text-center text-xs text-muted-foreground">
        <AlertTriangle className="size-5 text-amber-500" />
        <p className="max-w-xs font-medium text-foreground">
          {isZh ? `无法加载原稿第 ${pageNum} 页预览` : `Source PDF page ${pageNum} preview unavailable`}
        </p>
        <p className="max-w-xs leading-relaxed">
          {isZh
            ? '源 PDF 可能已移动，或位于服务允许目录（UBT_ALLOWED_DIRS）之外。可直接切换「本页译文 PDF」实时预览。'
            : 'The source PDF may have moved or sit outside UBT_ALLOWED_DIRS. Switch to Live Page PDF preview instead.'}
        </p>
        <div className="mt-1 flex flex-wrap items-center justify-center gap-2">
          <Button variant="outline" size="sm" className="h-7 text-xs" onClick={onSwitchToLivePdf}>
            <FileText className="size-3.5" />
            {isZh ? '查看本页译文 PDF' : 'Open Live Page PDF'}
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="h-7 text-xs"
            onClick={() => setRetryCount((n) => n + 1)}
          >
            <RefreshCw className="size-3.5" />
            {isZh ? '重试' : 'Retry'}
          </Button>
        </div>
      </div>
    )
  }

  return (
    <img
      src={effectiveSrc}
      alt={`Source PDF page ${pageNum}`}
      onError={() => setFailedSrc(effectiveSrc)}
      className="w-full rounded-lg border border-border bg-white shadow-sm"
    />
  )
}

export function ReviewWorkbench() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()
  const { jobId = '' } = useParams<{ jobId: string }>()
  const { setOpen: setSidebarOpen } = useSidebar()
  const didAutoCollapseRef = useRef(false)

  // Auto-collapse navigation sidebar once on entry for compact desktop screens (<1280px)
  // without interfering with subsequent manual SidebarTrigger toggles.
  useEffect(() => {
    if (didAutoCollapseRef.current) return
    didAutoCollapseRef.current = true
    if (typeof window !== 'undefined' && window.innerWidth < 1280) {
      setSidebarOpen(false)
    }
  }, [setSidebarOpen])

  const blockFilter = useUiStore((s) => s.blockFilter)
  const setBlockFilter = useUiStore((s) => s.setBlockFilter)

  const [sortBy, setSortBy] = useState<BlockSortMode>('seq')
  const [rightPaneMode, setRightPaneMode] = useState<'source' | 'live_pdf'>('source')
  const [previewRev, setPreviewRev] = useState(1)
  const { data: sysInfo } = useSystemInfo()
  const { data: providers = [] } = useProviders()
  const { data: summary } = useJobSummary(jobId)
  const { data: stalePlan } = useJobStale(jobId)
  const { data: blocks = [], isLoading } = useJobBlocks(jobId, blockFilter, sortBy)
  const { data: qeSummary } = useQeSummary(jobId)
  const { data: issues = [] } = useJobIssues(jobId)
  const { data: glossary = [] } = useGlossaries(jobId || undefined)
  const editMutation = useEditBlock(jobId)
  const exportMutation = useExportJob(jobId)
  const scoreQeMutation = useScoreJobQe(jobId)
  const refineMutation = useRefineBlock(jobId)

  const [viewMode, setViewMode] = useState<'segments' | 'reading_flow'>('segments')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [showRichPreview, setShowRichPreview] = useState(true)
  const [showSourcePage, setShowSourcePage] = useState(true)
  const [refineProvider, setRefineProvider] = useState<string>('')
  const [undoBeforeRefine, setUndoBeforeRefine] = useState<Record<string, string>>({})
  const [refineCritiqueNote, setRefineCritiqueNote] = useState<Record<string, string>>({})
  const [draftsByJob, setDraftsByJob] = useState<Record<string, Record<string, string>>>(() => ({
    [jobId]: readDrafts(jobId),
  }))
  const drafts = draftsByJob[jobId] ?? readDrafts(jobId)

  const staleIdSet = useMemo(
    () => new Set(stalePlan?.stale_block_ids ?? []),
    [stalePlan?.stale_block_ids]
  )

  useEffect(() => {
    // Reset per-job transient selection and undo state when switching jobs
    // oxlint-disable-next-line react/set-state-in-effect
    setSelectedId(null)
    setUndoBeforeRefine({})
    setRefineCritiqueNote({})
  }, [jobId])

  const updateDrafts = useCallback(
    (updater: (prev: Record<string, string>) => Record<string, string>) => {
      setDraftsByJob((all) => {
        const current = all[jobId] ?? readDrafts(jobId)
        const next = updater(current)
        try {
          if (Object.keys(next).length === 0) sessionStorage.removeItem(DRAFT_PREFIX + jobId)
          else sessionStorage.setItem(DRAFT_PREFIX + jobId, JSON.stringify(next))
        } catch {
          // ignore storage refusal
        }
        return { ...all, [jobId]: next }
      })
    },
    [jobId]
  )

  const issuesByBlock = useMemo(() => {
    const map = new Map<string, string[]>()
    for (const iss of issues) {
      if (!iss.block_id) continue
      const arr = map.get(iss.block_id) ?? []
      arr.push(`[${iss.gate}] ${iss.message}`)
      map.set(iss.block_id, arr)
    }
    return map
  }, [issues])

  const activeIndex = useMemo(() => {
    if (blocks.length === 0) return -1
    const idx = blocks.findIndex((b) => b.block_id === selectedId)
    return idx >= 0 ? idx : 0
  }, [blocks, selectedId])

  const activeBlock: BlockRecord | null = activeIndex >= 0 ? blocks[activeIndex] : null

  const segmentListRef = useRef<HTMLDivElement | null>(null)
  const readingFlowRef = useRef<HTMLDivElement | null>(null)

  // oxlint-disable-next-line react/incompatible-library
  const segmentVirtualizer = useVirtualizer({
    count: viewMode === 'segments' ? blocks.length : 0,
    getScrollElement: () => segmentListRef.current,
    estimateSize: () => 88,
    overscan: 10,
  })

  // oxlint-disable-next-line react/incompatible-library
  const readingVirtualizer = useVirtualizer({
    count: viewMode === 'reading_flow' ? blocks.length : 0,
    getScrollElement: () => readingFlowRef.current,
    estimateSize: () => 180,
    overscan: 6,
  })

  useEffect(() => {
    if (viewMode === 'segments' && activeIndex >= 0 && activeIndex < blocks.length) {
      segmentVirtualizer.scrollToIndex(activeIndex, { align: 'auto' })
    }
  }, [activeIndex, blocks.length, segmentVirtualizer, viewMode])

  const activeDraft = activeBlock
    ? drafts[activeBlock.block_id] ?? activeBlock.translated_text ?? ''
    : ''
  const deferredDraft = useDeferredValue(activeDraft)

  const matchedTerms = useMemo(() => {
    if (!activeBlock) return []
    const lower = activeBlock.source_text.toLowerCase()
    return glossary.filter((g) => lower.includes(g.source_term.toLowerCase()))
  }, [activeBlock, glossary])

  const handleSave = useCallback(
    (blk: BlockRecord) => {
      const nextText = drafts[blk.block_id] ?? blk.translated_text ?? ''
      editMutation.mutate(
        { blockId: blk.block_id, translatedText: nextText },
        {
          onSuccess: () => {
            updateDrafts((prev) => {
              if (prev[blk.block_id] !== nextText) return prev
              const next = { ...prev }
              delete next[blk.block_id]
              return next
            })
            setPreviewRev((r) => r + 1)
            toast.push(
              isZh ? `已保存并重验 ${blk.block_id}` : `Saved & re-verified ${blk.block_id}`,
              'success'
            )
          },
          onError: (err) => toast.push(err.message, 'error'),
        }
      )
    },
    [drafts, editMutation, isZh, toast, updateDrafts]
  )

  const stepBlock = useCallback(
    (delta: number) => {
      if (blocks.length === 0 || activeIndex < 0) return
      const nextIdx = Math.max(0, Math.min(blocks.length - 1, activeIndex + delta))
      setSelectedId(blocks[nextIdx].block_id)
    },
    [activeIndex, blocks]
  )

  // Keyboard ergonomics: Ctrl+S / Cmd+S to save; Alt+Up/Down or J/K outside inputs to navigate
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        if (activeBlock && activeBlock.translatable) {
          e.preventDefault()
          handleSave(activeBlock)
        }
        return
      }
      if (e.altKey && e.key === 'ArrowDown') {
        e.preventDefault()
        stepBlock(1)
        return
      }
      if (e.altKey && e.key === 'ArrowUp') {
        e.preventDefault()
        stepBlock(-1)
        return
      }
      const active = document.activeElement
      const inInput =
        active instanceof HTMLInputElement ||
        active instanceof HTMLTextAreaElement ||
        (active as HTMLElement | null)?.isContentEditable
      if (!inInput && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === 'j') {
          e.preventDefault()
          stepBlock(1)
        } else if (e.key === 'k') {
          e.preventDefault()
          stepBlock(-1)
        }
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [activeBlock, handleSave, stepBlock])

  const isPdfJob = summary?.job.source_format.toLowerCase() === 'pdf'
  const activePage = activeBlock?.page ?? null

  return (
    <div className="flex h-[calc(100vh-1rem)] min-h-[600px] flex-col">
      {/* Top Toolbar */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 bg-card px-4 py-2.5">
        <div className="flex items-center gap-2">
          <SidebarTrigger className="hidden size-7 md:inline-flex" aria-label={t.nav.toggleNavigation} />
          <Button variant="ghost" size="sm" asChild className="h-8 px-2 text-xs">
            <Link to={`/jobs/${encodeURIComponent(jobId)}`}>
              <ArrowLeft />
              {t.nav.currentJob}
            </Link>
          </Button>
          <div className="flex items-center gap-1.5 text-sm font-semibold">
            <SplitSquareVertical className="size-4 text-primary" />
            <span>{t.nav.reviewWorkbench}</span>
            <Badge variant="secondary" className="font-mono text-[11px]">
              {blocks.length}
            </Badge>
          </div>
          {viewMode === 'segments' ? (
            <div className="hidden items-center gap-1 text-[11px] text-muted-foreground lg:flex">
              <Button
                variant="ghost"
                size="icon"
                className="size-6"
                disabled={activeIndex <= 0}
                onClick={() => stepBlock(-1)}
                title="Alt+↑ / K"
              >
                <ChevronUp className="size-3.5" />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className="size-6"
                disabled={activeIndex < 0 || activeIndex >= blocks.length - 1}
                onClick={() => stepBlock(1)}
                title="Alt+↓ / J"
              >
                <ChevronDown className="size-3.5" />
              </Button>
              <span className="font-mono">Ctrl+S</span>
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* View Mode Toggle: Segments vs Reading Flow */}
          <div className="flex items-center gap-0.5 rounded-lg border border-border/70 bg-background p-0.5">
            <button
              type="button"
              onClick={() => setViewMode('segments')}
              className={cn(
                'inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors',
                viewMode === 'segments'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              <List className="size-3" />
              {isZh ? '分块审校' : 'Segments'}
            </button>
            <button
              type="button"
              onClick={() => setViewMode('reading_flow')}
              className={cn(
                'inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors',
                viewMode === 'reading_flow'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              <BookOpen className="size-3" />
              {isZh ? '阅读流' : 'Reading Flow'}
            </button>
          </div>

          {/* Sort Mode Toggle: Document Order vs QE Risk Descending */}
          <div className="flex items-center gap-0.5 rounded-lg border border-border/70 bg-background p-0.5">
            <button
              type="button"
              onClick={() => setSortBy('seq')}
              className={cn(
                'inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors',
                sortBy === 'seq'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              {isZh ? '原文顺序' : 'Order'}
            </button>
            <button
              type="button"
              onClick={() => setSortBy('risk')}
              className={cn(
                'inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors',
                sortBy === 'risk'
                  ? 'bg-amber-600 text-white'
                  : 'text-muted-foreground hover:text-foreground'
              )}
              title={isZh ? '将风险最高、评分最低的译文块置顶' : 'Sort highest-risk blocks to the top'}
            >
              <ArrowDownWideNarrow className="size-3" />
              {isZh ? '风险排序' : 'Risk ↓'}
            </button>
          </div>

          {/* Unified QE Summary & Scan Trigger */}
          <Button
            variant="outline"
            size="sm"
            className="h-8 gap-1.5 text-xs"
            disabled={scoreQeMutation.isPending}
            title={
              qeSummary && qeSummary.scored_blocks > 0
                ? isZh
                  ? `当前 QE 均分 ${Math.round(qeSummary.avg_score * 100)} (${qeSummary.backend}) · 点击重新体检并按风险排序`
                  : `Avg QE ${Math.round(qeSummary.avg_score * 100)} (${qeSummary.backend}) · click to rescan & sort by risk`
                : isZh
                  ? '运行语义质量体检并按风险置顶'
                  : 'Run semantic QE scan and sort by risk'
            }
            onClick={() =>
              scoreQeMutation.mutate(
                { backend: 'auto' },
                {
                  onSuccess: (res) => {
                    setSortBy('risk')
                    toast.push(
                      isZh
                        ? `QE 体检完成：已评 ${res.scored_blocks} 块，发现 ${res.critical_risk_blocks + res.high_risk_blocks} 个高风险块`
                        : `QE scan finished: scored ${res.scored_blocks} block(s), ${res.critical_risk_blocks + res.high_risk_blocks} high-risk`,
                      'success'
                    )
                  },
                  onError: (err) => toast.push(err.message, 'error'),
                }
              )
            }
          >
            {scoreQeMutation.isPending ? (
              <Loader2 className="animate-spin" />
            ) : (
              <ShieldAlert className="text-amber-600" />
            )}
            {qeSummary && qeSummary.scored_blocks > 0 ? (
              <span className="font-mono">
                QE {Math.round(qeSummary.avg_score * 100)}
                {qeSummary.critical_risk_blocks + qeSummary.high_risk_blocks > 0
                  ? ` · ${qeSummary.critical_risk_blocks + qeSummary.high_risk_blocks}!`
                  : ''}
              </span>
            ) : (
              <span>{isZh ? 'QE 体检' : 'Run QE'}</span>
            )}
          </Button>

          {stalePlan && stalePlan.stale_blocks > 0 ? (
            <Link
              to={`/jobs/${encodeURIComponent(jobId)}`}
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-indigo-500/35 bg-indigo-500/10 px-2.5 text-xs font-medium text-indigo-900 hover:bg-indigo-500/15 dark:text-indigo-200"
              title={
                isZh
                  ? '术语或全书记忆已更新，点击返回任务总控一键增量重编译'
                  : 'Glossary or Book Memory changed; click to run incremental recompile in Mission Control'
              }
            >
              <span>
                {isZh ? `过期 ${stalePlan.stale_blocks} 块` : `${stalePlan.stale_blocks} stale`}
              </span>
            </Link>
          ) : null}

          {/* Filter Pills */}
          <div className="flex items-center gap-1 rounded-lg border border-border/70 bg-background p-0.5">
            {(
              [
                ['all', isZh ? '全部' : 'All'],
                ['needs_review', isZh ? '待审校' : 'Review'],
                ['pending', isZh ? '待译' : 'Pending'],
                ['verified', isZh ? '已通过' : 'Verified'],
              ] as const
            ).map(([f, label]) => (
              <button
                key={f}
                type="button"
                onClick={() => setBlockFilter(f)}
                className={cn(
                  'rounded-md px-2 py-1 text-xs font-medium transition-colors',
                  blockFilter === f
                    ? 'bg-primary text-primary-foreground'
                    : 'text-muted-foreground hover:text-foreground'
                )}
              >
                {label}
              </button>
            ))}
          </div>

          {viewMode === 'segments' && isPdfJob ? (
            <Button
              variant={showSourcePage ? 'secondary' : 'outline'}
              size="sm"
              className={cn('h-8 text-xs', showSourcePage && 'border border-foreground/20')}
              aria-pressed={showSourcePage}
              title={
                isZh
                  ? '显示或收起右侧「原页 PNG / 本页译文 PDF」对照栏'
                  : 'Toggle right-hand Source PNG / Live Page PDF pane'
              }
              onClick={() => setShowSourcePage((v) => !v)}
            >
              <FileImage />
              {isZh ? '右侧对照栏' : 'PDF Pane'}
            </Button>
          ) : null}

          {viewMode === 'segments' ? (
            <Button
              variant={showRichPreview ? 'secondary' : 'outline'}
              size="sm"
              className={cn('h-8 text-xs', showRichPreview && 'border border-foreground/20')}
              aria-pressed={showRichPreview}
              title={
                isZh
                  ? '显示或收起编辑器下方的单块公式与排版实时预览'
                  : 'Toggle inline math & rich-text preview below the editor'
              }
              onClick={() => setShowRichPreview((v) => !v)}
            >
              <Eye />
              {isZh ? '块内预览' : 'Inline Preview'}
            </Button>
          ) : null}

          <Button
            variant="secondary"
            size="sm"
            className="h-8 text-xs"
            disabled={exportMutation.isPending}
            onClick={() => {
              const defaultLayout = summary
                ? resolveDefaultExportLayout(
                    summary.job.source_format,
                    summary.job.config,
                    Boolean(sysInfo?.facsimile_available)
                  )
                : 'single'
              exportMutation.mutate(
                { export_format: 'pdf', layout: defaultLayout },
                {
                  onSuccess: (res) =>
                    toast.push(
                      res.fallback_used
                        ? isZh
                          ? `原版保真异常已降级为 Typst 重排：${artifactFilename(res.artifact)}`
                          : `Facsimile fell back to Typst reflow: ${artifactFilename(res.artifact)}`
                        : isZh
                          ? `已重新编译 PDF 成品：${artifactFilename(res.artifact)}`
                          : `PDF re-compiled: ${artifactFilename(res.artifact)}`,
                      res.fallback_used ? 'info' : 'success'
                    ),
                  onError: (err) => toast.push(err.message, 'error'),
                }
              )
            }}
          >
            <FileOutput />
            {isZh ? '重新导出 PDF' : 'Re-export PDF'}
          </Button>
        </div>
      </header>

      {isLoading ? (
        <div className="p-6 text-sm text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</div>
      ) : blocks.length === 0 ? (
        <div className="flex flex-1 items-center justify-center p-8 text-sm text-muted-foreground">
          {isZh ? '当前筛选条件下没有译文块。' : 'No blocks match the current filter.'}
        </div>
      ) : viewMode === 'reading_flow' ? (
        <div ref={readingFlowRef} className="mx-auto w-full max-w-4xl flex-1 overflow-y-auto p-6">
          <div
            className="relative w-full"
            style={{ height: `${readingVirtualizer.getTotalSize()}px` }}
          >
            {readingVirtualizer.getVirtualItems().map((vRow) => {
              const blk = blocks[vRow.index]
              if (!blk) return null
              const tr = drafts[blk.block_id] ?? blk.translated_text ?? ''
              const blkIssues = issuesByBlock.get(blk.block_id) ?? []
              return (
                <div
                  key={blk.block_id}
                  data-index={vRow.index}
                  ref={readingVirtualizer.measureElement}
                  className="absolute left-0 top-0 w-full pb-4"
                  style={{ transform: `translateY(${vRow.start}px)` }}
                >
                  <article
                    onClick={() => {
                      setSelectedId(blk.block_id)
                      setViewMode('segments')
                    }}
                    className="reading-segment cursor-pointer rounded-xl border border-border/60 bg-card p-4 transition-colors"
                  >
                    <div className="mb-2 flex items-center justify-between text-[11px] text-muted-foreground">
                      <span className="font-mono">
                        {blk.block_id} · {blk.block_type}
                        {blk.page ? ` · p.${blk.page}` : ''}
                      </span>
                      <div className="flex items-center gap-1.5">
                        {typeof blk.qe_score === 'number' ? (
                          <Badge
                            variant="outline"
                            className={cn('font-mono text-[10px]', qeRiskBadgeTone(blk.qe_risk_level))}
                          >
                            QE {Math.round(blk.qe_score * 100)}
                          </Badge>
                        ) : null}
                        <Badge variant="outline" className="text-[10px]">
                          {formatBlockStatusLabel(blk.status, isZh)}
                        </Badge>
                      </div>
                    </div>
                    <div className="grid gap-4 md:grid-cols-2">
                      <div className="text-xs text-muted-foreground">
                        <React.Suspense fallback={<p>{blk.source_text}</p>}>
                          <RichText text={blk.source_text} source density="compact" />
                        </React.Suspense>
                      </div>
                      <div className="font-serif text-sm text-foreground">
                        <React.Suspense fallback={<p>{tr || '—'}</p>}>
                          <RichText text={tr || '—'} source={false} density="compact" />
                        </React.Suspense>
                      </div>
                    </div>
                    {blkIssues.length > 0 ? (
                      <p className="mt-2 text-xs text-destructive">{blkIssues.join(' · ')}</p>
                    ) : null}
                  </article>
                </div>
              )
            })}
          </div>
        </div>
      ) : (
        <ResizablePanelGroup orientation="horizontal" className="min-h-0 flex-1">
          {/* Left Panel: Virtualized Block List */}
          <ResizablePanel defaultSize={28} minSize={20}>
            <div ref={segmentListRef} className="h-full overflow-y-auto bg-card/50">
              <div
                className="relative w-full"
                style={{ height: `${segmentVirtualizer.getTotalSize()}px` }}
              >
                {segmentVirtualizer.getVirtualItems().map((vRow) => {
                  const blk = blocks[vRow.index]
                  if (!blk) return null
                  const isSelected = activeBlock?.block_id === blk.block_id
                  const blkIssues = issuesByBlock.get(blk.block_id) ?? []
                  const dirty =
                    drafts[blk.block_id] !== undefined &&
                    drafts[blk.block_id] !== (blk.translated_text ?? '')
                  return (
                    <div
                      key={blk.block_id}
                      data-index={vRow.index}
                      ref={segmentVirtualizer.measureElement}
                      className="absolute left-0 top-0 w-full border-b border-border/70"
                      style={{ transform: `translateY(${vRow.start}px)` }}
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedId(blk.block_id)}
                        className={cn(
                          'w-full px-3.5 py-3 text-left transition-colors',
                          isSelected ? 'bg-accent/80' : 'hover:bg-muted/35'
                        )}
                      >
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <span className="font-mono text-muted-foreground">
                            {blk.block_id} · {blk.block_type}
                            {blk.page ? ` · p.${blk.page}` : ''}
                          </span>
                          <div className="flex items-center gap-1.5">
                            {dirty ? (
                              <span className="size-2 rounded-full bg-amber-500" title="Unsaved" />
                            ) : null}
                            {typeof blk.qe_score === 'number' ? (
                              <Badge
                                variant="outline"
                                className={cn(
                                  'font-mono text-[10px]',
                                  qeRiskBadgeTone(blk.qe_risk_level)
                                )}
                                title={blk.qe_summary || undefined}
                              >
                                {Math.round(blk.qe_score * 100)}
                              </Badge>
                            ) : null}
                            <Badge
                              variant="outline"
                              className={cn(
                                'text-[10px]',
                                blk.status === 'verified'
                                  ? 'border-emerald-600/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
                                  : blk.status === 'needs_review'
                                    ? 'border-amber-600/25 bg-amber-500/10 text-amber-700 dark:text-amber-400'
                                    : ''
                              )}
                            >
                              {formatBlockStatusLabel(blk.status, isZh)}
                            </Badge>
                          </div>
                        </div>
                        <p className="mt-1.5 line-clamp-2 text-xs text-foreground">
                          {blk.source_text}
                        </p>
                        {blkIssues.length > 0 ? (
                          <p className="mt-1 line-clamp-1 text-[11px] text-destructive">
                            {blkIssues[0]}
                          </p>
                        ) : null}
                      </button>
                    </div>
                  )
                })}
              </div>
            </div>
          </ResizablePanel>

          <ResizableHandle withHandle />

          {/* Center Panel: Editorial Bilingual Editor + KaTeX Preview + Glossary Hints */}
          <ResizablePanel defaultSize={isPdfJob && showSourcePage ? 44 : 72} minSize={32}>
            {activeBlock ? (
              <div className="flex h-full flex-col overflow-y-auto p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs text-muted-foreground">
                    <span>
                      {activeBlock.block_id} · {activeBlock.block_type} · {activeBlock.section_id}
                      {activePage ? ` · p.${activePage}` : ''} · rev {activeBlock.revision}
                    </span>
                    {staleIdSet.has(activeBlock.block_id) ? (
                      <Badge
                        variant="outline"
                        className="h-4 border-indigo-500/40 bg-indigo-500/10 px-1.5 text-[10px] text-indigo-800 dark:text-indigo-200"
                      >
                        {isZh ? '已过期 · 待增量重译' : 'Stale'}
                      </Badge>
                    ) : null}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {activeBlock.status === 'verified' ? (
                      <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-emerald-700 dark:text-emerald-400">
                        <CheckCircle2 className="size-3.5" />
                        {isZh ? '门禁已通过' : 'Verified'}
                      </span>
                    ) : null}
                    {activeBlock.translatable ? (
                      <>
                        {undoBeforeRefine[activeBlock.block_id] !== undefined ? (
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => {
                              const prevText = undoBeforeRefine[activeBlock.block_id]
                              updateDrafts((prev) => ({ ...prev, [activeBlock.block_id]: prevText }))
                              setUndoBeforeRefine((prev) => {
                                const next = { ...prev }
                                delete next[activeBlock.block_id]
                                return next
                              })
                            }}
                          >
                            <RotateCcw />
                            {isZh ? '撤销 AI 改写' : 'Undo AI'}
                          </Button>
                        ) : null}
                        {providers.filter((p) => (p.role ?? 'fast') !== 'vision').length > 1 ? (
                          <Select
                            value={refineProvider || '__default__'}
                            onValueChange={(v) => setRefineProvider(v === '__default__' ? '' : v)}
                          >
                            <SelectTrigger
                              aria-label={isZh ? '选择精修模型' : 'Refine provider'}
                              className="h-8 w-44 text-xs"
                            >
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              <SelectItem value="__default__">
                                {isZh ? '默认模型' : 'Default model'}
                              </SelectItem>
                              {[
                                ...providers.filter((p) => p.role === 'strong'),
                                ...providers.filter((p) => (p.role ?? 'fast') === 'fast'),
                              ].map((p) => (
                                <SelectItem key={p.name} value={p.name}>
                                  {p.name} ({p.model}){p.role === 'strong' ? ' [Strong]' : ''}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                        ) : null}
                        <Button
                          variant="outline"
                          size="sm"
                          disabled={refineMutation.isPending}
                          onClick={() => {
                            const previous = activeDraft
                            refineMutation.mutate(
                              {
                                blockId: activeBlock.block_id,
                                apply: false,
                                provider: refineProvider || undefined,
                              },
                              {
                                onSuccess: (res) => {
                                  setUndoBeforeRefine((prev) => ({
                                    ...prev,
                                    [activeBlock.block_id]: previous,
                                  }))
                                  setRefineCritiqueNote((prev) => ({
                                    ...prev,
                                    [activeBlock.block_id]: res.qe_score.summary,
                                  }))
                                  if (res.revised_translation.trim()) {
                                    updateDrafts((prev) => ({
                                      ...prev,
                                      [activeBlock.block_id]: res.revised_translation,
                                    }))
                                  }
                                  toast.push(
                                    isZh
                                      ? `AI 精修建议已填入草稿箱（QE ${Math.round(res.qe_score.score * 100)}），核对后按 Ctrl+S 保存`
                                      : `AI refinement loaded into editor (QE ${Math.round(res.qe_score.score * 100)}); press Ctrl+S to save`,
                                    'success'
                                  )
                                },
                                onError: (err) => toast.push(err.message, 'error'),
                              }
                            )
                          }}
                        >
                          {refineMutation.isPending ? (
                            <Loader2 className="animate-spin" />
                          ) : (
                            <Sparkles />
                          )}
                          {isZh ? 'AI 精修此块' : 'AI Refine'}
                        </Button>
                        <Button
                          size="sm"
                          disabled={editMutation.isPending}
                          onClick={() => handleSave(activeBlock)}
                        >
                          {drafts[activeBlock.block_id] !== undefined ? <Save /> : <Check />}
                          {isZh ? '保存并重验' : 'Save & Verify'}
                        </Button>
                      </>
                    ) : null}
                  </div>
                </div>

                {/* Source text */}
                <div className="mb-4 rounded-xl border border-border/80 bg-muted/25 p-4">
                  <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wider text-muted-foreground">
                    {isZh ? '原文（Source）' : 'Source'}
                  </div>
                  <React.Suspense
                    fallback={<pre className="whitespace-pre-wrap text-sm">{activeBlock.source_text}</pre>}
                  >
                    <RichText text={activeBlock.source_text} source />
                  </React.Suspense>
                </div>

                {/* Gate Issues for this block */}
                {(issuesByBlock.get(activeBlock.block_id) ?? []).length > 0 ? (
                  <div className="mb-4 space-y-1.5 rounded-xl border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
                    {(issuesByBlock.get(activeBlock.block_id) ?? []).map((msg, i) => (
                      <div key={i} className="flex items-start gap-2">
                        <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                        <span>{msg}</span>
                      </div>
                    ))}
                  </div>
                ) : null}

                {/* QE Semantic Risk & Error Span Highlights */}
                {typeof activeBlock.qe_score === 'number' &&
                ((activeBlock.qe_error_spans?.length ?? 0) > 0 ||
                  activeBlock.qe_risk_level !== 'low' ||
                  refineCritiqueNote[activeBlock.block_id]) ? (
                  <div className="mb-4 space-y-2 rounded-xl border border-amber-500/35 bg-amber-500/5 p-3.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 font-semibold">
                        <ShieldAlert className="size-3.5 text-amber-600 dark:text-amber-400" />
                        <span>{isZh ? 'QE 语义质量诊断' : 'QE Semantic Diagnosis'}</span>
                        <Badge
                          variant="outline"
                          className={cn(
                            'font-mono text-[10px]',
                            qeRiskBadgeTone(activeBlock.qe_risk_level)
                          )}
                        >
                          {Math.round(activeBlock.qe_score * 100)} / 100 · {activeBlock.qe_risk_level}
                        </Badge>
                      </div>
                      {activeBlock.qe_backend ? (
                        <span className="font-mono text-[10px] text-muted-foreground">
                          {activeBlock.qe_backend}
                        </span>
                      ) : null}
                    </div>
                    {refineCritiqueNote[activeBlock.block_id] || activeBlock.qe_summary ? (
                      <p className="text-muted-foreground">
                        {refineCritiqueNote[activeBlock.block_id] || activeBlock.qe_summary}
                      </p>
                    ) : null}
                    {(activeBlock.qe_error_spans?.length ?? 0) > 0 && activeBlock.translated_text ? (
                      <div className="space-y-2">
                        <div className="rounded-lg border border-border/70 bg-background/80 p-2.5 font-serif text-sm leading-relaxed">
                          {sliceHighlightedSegments(
                            activeBlock.translated_text,
                            activeBlock.qe_error_spans
                          ).map((seg, idx) =>
                            seg.span ? (
                              <mark
                                key={idx}
                                className={qeSpanHighlightClass(seg.span.severity)}
                                title={`${qeSpanCategoryLabel(seg.span.category, isZh)}: ${seg.span.note}`}
                              >
                                {seg.text}
                              </mark>
                            ) : (
                              <React.Fragment key={idx}>{seg.text}</React.Fragment>
                            )
                          )}
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {(activeBlock.qe_error_spans ?? []).map((sp, i) => (
                            <span
                              key={i}
                              className="inline-flex max-w-full flex-wrap items-center gap-1 rounded-md border border-border/80 bg-card px-2 py-0.5 text-[11px]"
                            >
                              <span className="shrink-0 whitespace-nowrap font-semibold">
                                [{qeSpanCategoryLabel(sp.category, isZh)}]
                              </span>
                              <span className="max-w-44 truncate font-mono text-muted-foreground">
                                {sp.text}
                              </span>
                              {sp.note ? <span className="text-muted-foreground">· {sp.note}</span> : null}
                            </span>
                          ))}
                        </div>
                      </div>
                    ) : null}
                  </div>
                ) : null}

                {/* Inline Anchor Safety Notice */}
                <div className="mb-3">
                  <AnchorIntegrityNotice
                    source={activeBlock.source_text}
                    draft={activeDraft}
                    onInsertTag={(tag) =>
                      updateDrafts((prev) => ({
                        ...prev,
                        [activeBlock.block_id]: `${activeDraft}${tag}`,
                      }))
                    }
                  />
                </div>

                {/* Target Editor */}
                <div className="space-y-2">
                  <div className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">
                    {isZh ? '译文编辑（Target · Ctrl+S 保存）' : 'Target Translation (Ctrl+S to save)'}
                  </div>
                  <Textarea
                    value={activeDraft}
                    disabled={!activeBlock.translatable}
                    onChange={(e) =>
                      updateDrafts((prev) => ({ ...prev, [activeBlock.block_id]: e.target.value }))
                    }
                    rows={Math.max(5, Math.min(14, Math.ceil(activeDraft.length / 55)))}
                    className="font-serif text-sm leading-relaxed"
                  />
                </div>

                {/* Live KaTeX / Markdown Rich Preview */}
                {showRichPreview && activeDraft.trim() ? (
                  <div className="mt-4 rounded-xl border border-border/70 bg-card p-4">
                    <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wider text-muted-foreground">
                      {isZh ? '排版与公式实时预览' : 'Editorial & KaTeX Preview'}
                    </div>
                    <React.Suspense fallback={<p className="text-sm">{deferredDraft}</p>}>
                      <RichText text={deferredDraft} source={false} />
                    </React.Suspense>
                  </div>
                ) : null}

                {/* Matched Glossary Terms */}
                {matchedTerms.length > 0 ? (
                  <div className="mt-4 rounded-xl border border-border/70 bg-muted/20 p-3.5">
                    <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold">
                      <BookOpen className="size-3.5 text-primary" />
                      {isZh ? '本段命中的术语锁' : 'Matched Glossary Terms'}
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {matchedTerms.map((term) => (
                        <button
                          key={term.id}
                          type="button"
                          onClick={() =>
                            updateDrafts((prev) => ({
                              ...prev,
                              [activeBlock.block_id]: `${activeDraft}${term.target_term}`,
                            }))
                          }
                          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-card px-2.5 py-1 text-xs hover:bg-secondary"
                          title={isZh ? '点击插入译文' : 'Click to insert'}
                        >
                          <span className="font-medium">{term.source_term}</span>
                          <span className="text-muted-foreground">→</span>
                          <span className="font-semibold text-primary">{term.target_term}</span>
                          {term.strict ? (
                            <Badge variant="secondary" className="text-[10px]">
                              strict
                            </Badge>
                          ) : null}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </ResizablePanel>

          {/* Optional Right Panel: Source PDF Page PNG or Single-Page Live Translated PDF */}
          {isPdfJob && showSourcePage ? (
            <>
              <ResizableHandle withHandle />
              <ResizablePanel defaultSize={30} minSize={20}>
                <div className="flex h-full flex-col bg-muted/20">
                  <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-border/70 px-3 py-2 text-xs">
                    <div className="inline-flex rounded-md border border-border bg-background p-0.5 text-[11px]">
                      <button
                        type="button"
                        onClick={() => setRightPaneMode('source')}
                        className={cn(
                          'inline-flex items-center gap-1 rounded px-2 py-0.5 font-medium transition-colors',
                          rightPaneMode === 'source'
                            ? 'bg-primary text-primary-foreground'
                            : 'text-muted-foreground hover:text-foreground'
                        )}
                      >
                        <FileImage className="size-3" />
                        {isZh ? '原页 PNG' : 'Source'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setRightPaneMode('live_pdf')}
                        className={cn(
                          'inline-flex items-center gap-1 rounded px-2 py-0.5 font-medium transition-colors',
                          rightPaneMode === 'live_pdf'
                            ? 'bg-primary text-primary-foreground'
                            : 'text-muted-foreground hover:text-foreground'
                        )}
                      >
                        <FileText className="size-3" />
                        {isZh ? '本页译文 PDF' : 'Live PDF'}
                      </button>
                    </div>
                    <div className="flex items-center gap-1.5">
                      {rightPaneMode === 'live_pdf' && activePage ? (
                        <Button
                          variant="ghost"
                          size="icon"
                          className="size-6"
                          title={isZh ? '重新编译本页译文 PDF' : 'Recompile single-page PDF'}
                          onClick={() => setPreviewRev((r) => r + 1)}
                        >
                          <RefreshCw className="size-3" />
                        </Button>
                      ) : null}
                      <span className="font-mono text-muted-foreground">
                        {activePage ? `p.${activePage}` : '—'}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-1 items-start justify-center overflow-y-auto p-3">
                    {activePage ? (
                      rightPaneMode === 'source' ? (
                        <SourcePageImage
                          key={`${jobId}-${activePage}`}
                          src={sourcePageImageUrl(jobId, activePage)}
                          pageNum={activePage}
                          isZh={isZh}
                          onSwitchToLivePdf={() => setRightPaneMode('live_pdf')}
                        />
                      ) : (
                        <PdfBlobFrame
                          key={`${jobId}-${activePage}-${previewRev}`}
                          src={pagePreviewPdfUrl(jobId, activePage, previewRev)}
                          title={`Live translated PDF preview page ${activePage}`}
                          loadingLabel={isZh ? '正在编译本页译文 PDF…' : 'Compiling page PDF…'}
                          errorLabel={isZh ? '本页 PDF 预览编译失败' : 'Failed to compile page PDF'}
                          retryLabel={isZh ? '重试' : 'Retry'}
                          className="h-full min-h-[520px] w-full overflow-hidden rounded-lg border border-border shadow-sm"
                        />
                      )
                    ) : (
                      <p className="p-6 text-center text-xs text-muted-foreground">
                        {isZh ? '当前块无关联 PDF 页码。' : 'No source page linked to this block.'}
                      </p>
                    )}
                  </div>
                </div>
              </ResizablePanel>
            </>
          ) : null}
        </ResizablePanelGroup>
      )}
    </div>
  )
}

import { useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  ArrowUpRight,
  CheckCheck,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Edit3,
  Eye,
  FileOutput,
  Loader2,
  RefreshCw,
  Save,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Card } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from '@/components/ui/sheet'
import { Textarea } from '@/components/ui/textarea'
import { useToast } from '@/components/ui/useToast'
import { cn } from '@/lib/utils'
import {
  artifactDownloadUrl,
  triggerBrowserDownload,
  type ArtifactRecord,
  type ExportFormat,
  type GateResultRecord,
  type LayoutVariant,
} from '@/api/client'
import {
  useEditBlock,
  useExportJob,
  useJobBlocks,
  useJobIssues,
  useJobStale,
  useJobSummary,
  useRunJob,
  useSystemInfo,
} from '@/queries/useUbtQueries'
import { useI18n } from '@/i18n/useI18n'
import { StaleRecompileBanner } from '@/components/content/StaleRecompileBanner'
import { AnchorIntegrityNotice } from '@/views/review/AnchorIntegrityNotice'
import {
  artifactFilename,
  formatArtifactSize,
  formatLayoutLabel,
  isFacsimileLayout,
  isPreviewableArtifact,
  resolveDefaultExportLayout,
} from './artifactHelpers'
import { PreviewDrawer } from './PreviewDrawer'

const HARD_GATES = [
  { key: 'completeness_and_language', labelEn: 'Completeness & Target Language', labelZh: '译文完整性与目标语言' },
  { key: 'math_compile', labelEn: 'Math & LaTeX Compilation', labelZh: '数学公式与 LaTeX 编译' },
  { key: 'reference_conservation', labelEn: 'Reference & Code Conservation', labelZh: '引用、脚注与行内代码守恒' },
  { key: 'table_structure', labelEn: 'Table Structure Integrity', labelZh: '表格行列结构完整性' },
  { key: 'glossary_enforcement', labelEn: 'Strict Glossary Enforcement', labelZh: '严格术语锁一致性' },
  { key: 'artifact_integrity', labelEn: 'Compiled Artifact Integrity', labelZh: '出版成品完整性检查' },
] as const

type CheckStatus = 'pass' | 'warn' | 'fail'

const STATUS_TONE: Record<CheckStatus, string> = {
  pass: 'text-emerald-700 dark:text-emerald-400',
  warn: 'text-amber-700 dark:text-amber-400',
  fail: 'text-destructive',
}

const STATUS_BAR: Record<CheckStatus, string> = {
  pass: 'bg-emerald-600 dark:bg-emerald-500',
  warn: 'bg-amber-600 dark:bg-amber-500',
  fail: 'bg-destructive',
}

export function QualityGateView() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()
  const navigate = useNavigate()
  const { jobId = '' } = useParams<{ jobId: string }>()

  const { data: summary, isLoading, error, refetch } = useJobSummary(jobId)
  const { data: sysInfo } = useSystemInfo()
  const { data: stalePlan } = useJobStale(jobId)
  const { data: issues = [] } = useJobIssues(jobId)
  const { data: blocks = [] } = useJobBlocks(jobId, 'all')
  const editBlockMutation = useEditBlock(jobId)
  const exportMutation = useExportJob(jobId)
  const runMutation = useRunJob(jobId)

  const [copiedId, setCopiedId] = useState(false)
  const [expandedGate, setExpandedGate] = useState<string | null>(null)
  const [previewItem, setPreviewItem] = useState<ArtifactRecord | null>(null)
  const [quickEditBlockId, setQuickEditBlockId] = useState<string | null>(null)
  const [quickEditDraft, setQuickEditDraft] = useState('')
  const [exportFormat, setExportFormat] = useState<ExportFormat>('pdf')
  const [fontFamily, setFontFamily] = useState('')
  const [fallbackToReflow, setFallbackToReflow] = useState(true)
  const [lastFallbackNotice, setLastFallbackNotice] = useState<string | null>(null)
  const [layoutByJob, setLayoutByJob] = useState<Record<string, LayoutVariant>>({})
  const [allowIssuesByJob, setAllowIssuesByJob] = useState<Record<string, boolean>>({})
  const facsimileAvailable = Boolean(sysInfo?.facsimile_available)
  const isPdfSource = summary?.job.source_format.toLowerCase() === 'pdf'
  const defaultLayout: LayoutVariant = summary
    ? resolveDefaultExportLayout(summary.job.source_format, summary.job.config, facsimileAvailable)
    : 'single'
  const rawLayout = (jobId && layoutByJob[jobId]) || defaultLayout
  const layout: LayoutVariant =
    exportFormat !== 'pdf' && isFacsimileLayout(rawLayout) ? 'single' : rawLayout
  const setLayout = (next: LayoutVariant) => {
    if (!jobId) return
    setLayoutByJob((prev) => ({ ...prev, [jobId]: next }))
  }
  const allowIssues = Boolean(jobId && allowIssuesByJob[jobId])
  const setAllowIssues = (checked: boolean) => {
    if (!jobId) return
    setAllowIssuesByJob((prev) => ({ ...prev, [jobId]: checked }))
  }

  const quickEditBlock = quickEditBlockId
    ? blocks.find((b) => b.block_id === quickEditBlockId) ?? null
    : null

  const openQuickEdit = (blockId: string) => {
    const blk = blocks.find((b) => b.block_id === blockId)
    setQuickEditBlockId(blockId)
    setQuickEditDraft(blk?.translated_text ?? '')
  }

  const saveQuickEdit = () => {
    if (!quickEditBlockId) return
    editBlockMutation.mutate(
      { blockId: quickEditBlockId, translatedText: quickEditDraft },
      {
        onSuccess: () => {
          toast.push(
            isZh ? `已保存并重验 ${quickEditBlockId}` : `Saved & re-verified ${quickEditBlockId}`,
            'success'
          )
          setQuickEditBlockId(null)
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
    )
  }

  const handleCopyJobId = () => {
    navigator.clipboard
      .writeText(jobId)
      .then(() => {
        setCopiedId(true)
        toast.push(t.quality.jobIdCopied, 'success')
        setTimeout(() => setCopiedId(false), 1500)
      })
      .catch(() => {
        toast.push(isZh ? '无法访问剪贴板' : 'Clipboard unavailable', 'error')
      })
  }

  const handleExport = () => {
    setLastFallbackNotice(null)
    exportMutation.mutate(
      {
        export_format: exportFormat,
        layout,
        allow_issues: allowIssues,
        font_family: fontFamily.trim() || null,
        fallback_to_reflow: fallbackToReflow,
      },
      {
        onSuccess: (res) => {
          if (res.fallback_used) {
            setLastFallbackNotice(
              isZh
                ? `原版保真导出遇到异常，已自动降级为 Typst 重排成品（${artifactFilename(res.artifact)}）：${res.fallback_reason}`
                : `Facsimile export failed and gracefully fell back to Typst reflow (${artifactFilename(res.artifact)}): ${res.fallback_reason}`
            )
          }
          toast.push(
            res.fallback_used
              ? isZh
                ? `原版保真异常已自动降级为 Typst 重排：${artifactFilename(res.artifact)}（${res.fallback_reason}）`
                : `Facsimile fell back to Typst reflow: ${artifactFilename(res.artifact)} (${res.fallback_reason})`
              : isZh
                ? `导出成功：${artifactFilename(res.artifact)}`
                : `Exported ${artifactFilename(res.artifact)}`,
            res.fallback_used ? 'info' : 'success'
          )
        },
        onError: (err) => {
          toast.push(err.message, 'error')
        },
      }
    )
  }

  if (isLoading) {
    return (
      <div className="mx-auto w-full max-w-5xl p-6 text-sm text-muted-foreground">
        {isZh ? '加载中…' : 'Loading…'}
      </div>
    )
  }

  if (error || !summary) {
    return (
      <div className="mx-auto flex w-full max-w-5xl flex-col items-start gap-3 p-6">
        <p className="text-sm text-destructive">{error?.message ?? t.mission.noActiveJobTitle}</p>
        <Button variant="outline" size="sm" onClick={() => navigate('/jobs')}>
          <ArrowLeft />
          {t.nav.missionControl}
        </Button>
      </div>
    )
  }

  const issuesByGate = new Map<string, GateResultRecord[]>()
  for (const iss of issues) {
    const arr = issuesByGate.get(iss.gate) ?? []
    arr.push(iss)
    issuesByGate.set(iss.gate, arr)
  }

  const isTrialScope =
    Boolean(summary.job.config?.trial_scope) &&
    Number(summary.job.config?.remaining_section_count ?? 0) > 0
  const repairableBlockCount = isTrialScope
    ? summary.needs_review_blocks
    : summary.needs_review_blocks + summary.pending_blocks

  const allPassed =
    summary.open_critical_issues === 0 &&
    summary.open_major_issues === 0 &&
    summary.needs_review_blocks === 0
  const isFullyTranslated =
    summary.translatable_blocks === 0 ||
    (summary.verified_blocks >= summary.translatable_blocks && !isTrialScope)
  const readyToPublish = allPassed && isFullyTranslated
  const quickEditIssues = quickEditBlockId
    ? issues.filter((iss) => iss.block_id === quickEditBlockId)
    : []

  const verifiedRatio =
    summary.translatable_blocks > 0
      ? summary.verified_blocks / summary.translatable_blocks
      : 1

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 p-4 sm:p-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="ghost"
              size="sm"
              className="-ml-2 h-7 px-2 text-xs text-muted-foreground"
              onClick={() => navigate(`/jobs/${encodeURIComponent(jobId)}`)}
            >
              <ArrowLeft />
              {t.nav.currentJob}
            </Button>
            <button
              type="button"
              onClick={handleCopyJobId}
              className="inline-flex items-center gap-1 rounded border border-border bg-muted/40 px-2 py-0.5 font-mono text-xs text-muted-foreground hover:text-foreground"
            >
              {jobId}
              {copiedId ? <CheckCheck className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
            </button>
          </div>
          <h1 className="flex items-center gap-2 text-xl font-semibold tracking-[-0.02em]">
            <ShieldCheck className="size-5 text-primary" />
            {summary.job.title} · {t.nav.qualityGate}
          </h1>
          <p className="text-xs text-muted-foreground">
            {summary.job.source_format.toUpperCase()} → {summary.job.target_lang} ·{' '}
            {summary.verified_blocks}/{summary.translatable_blocks} ({Math.round(verifiedRatio * 100)}%)
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {repairableBlockCount > 0 ? (
            <Button
              variant="outline"
              size="sm"
              className="border-amber-500/40"
              disabled={runMutation.isPending || summary.job.status === 'running'}
              onClick={() =>
                runMutation.mutate(
                  { dryRun: false, repairFlagged: true },
                  {
                    onSuccess: (res) =>
                      toast.push(
                        res.already_running
                          ? isZh
                            ? '重译任务已在运行中，请稍候…'
                            : 'Repair is already running…'
                          : isZh
                            ? '已启动单块重译，正在后台逐块修复并自动刷新…'
                            : 'Started single-block repair; page will refresh automatically…',
                        res.already_running ? 'info' : 'success'
                      ),
                    onError: (err) => toast.push(err.message, 'error'),
                  }
                )
              }
            >
              {runMutation.isPending || summary.job.status === 'running' ? (
                <Loader2 className="animate-spin" />
              ) : (
                <Sparkles />
              )}
              {runMutation.isPending || summary.job.status === 'running'
                ? isZh
                  ? '正在单块重译修复中…'
                  : 'Repairing blocks…'
                : isZh
                  ? `一键重译告警块 (${repairableBlockCount})`
                  : `Auto-repair (${repairableBlockCount})`}
            </Button>
          ) : null}
          <Button variant="outline" size="sm" onClick={() => void refetch()}>
            <RefreshCw />
            {isZh ? '刷新' : 'Refresh'}
          </Button>
          <Button size="sm" onClick={() => navigate(`/jobs/${encodeURIComponent(jobId)}/review`)}>
            {t.nav.reviewWorkbench}
            <ArrowUpRight />
          </Button>
        </div>
      </div>

      <StaleRecompileBanner
        jobId={jobId}
        stalePlan={stalePlan}
        isRunning={summary.job.status === 'running'}
        isZh={isZh}
      />

      {/* Verdict Summary Banner */}
      <Card className="p-5 shadow-card">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3">
            {readyToPublish ? (
              <CheckCircle2 className="mt-0.5 size-6 shrink-0 text-emerald-600 dark:text-emerald-400" />
            ) : allPassed ? (
              <ShieldCheck className="mt-0.5 size-6 shrink-0 text-sky-600 dark:text-sky-400" />
            ) : (
              <AlertTriangle className="mt-0.5 size-6 shrink-0 text-amber-600 dark:text-amber-400" />
            )}
            <div className="space-y-1">
              <h2 className="text-base font-semibold">
                {readyToPublish
                  ? isZh
                    ? '6 项硬不变量门禁全部通过，可安全出版交付'
                    : 'All 6 Hard-Invariant Gates Passed — Ready to Publish'
                  : allPassed
                    ? isZh
                      ? `已译块暂通过门禁（全书进度 ${summary.verified_blocks}/${summary.translatable_blocks}，尚未全部翻译）`
                      : `Translated blocks pass gates (${summary.verified_blocks}/${summary.translatable_blocks} complete — translation still partial)`
                    : isZh
                      ? `发现 ${summary.open_critical_issues} 项严重 / ${summary.open_major_issues} 项重要问题，建议在审校工作台修复`
                      : `${summary.open_critical_issues} critical / ${summary.open_major_issues} major findings open`}
              </h2>
              <p className="text-xs text-muted-foreground">
                {isZh
                  ? `已完成译文块 ${summary.verified_blocks}/${summary.translatable_blocks}，待人工审校 ${summary.needs_review_blocks} 块，工作单元 ${summary.completed_work_units}/${summary.total_work_units}`
                  : `Verified ${summary.verified_blocks}/${summary.translatable_blocks} blocks · Needs review: ${summary.needs_review_blocks} · Work units: ${summary.completed_work_units}/${summary.total_work_units}`}
              </p>
            </div>
          </div>

          <Badge
            variant="outline"
            className={cn(
              'shrink-0 px-3 py-1 text-xs font-semibold',
              readyToPublish
                ? 'border-emerald-600/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
                : allPassed
                  ? 'border-sky-600/30 bg-sky-500/10 text-sky-700 dark:text-sky-300'
                  : 'border-amber-600/30 bg-amber-500/10 text-amber-700 dark:text-amber-400'
            )}
          >
            {readyToPublish
              ? t.quality.pillarStatusPass
              : allPassed
                ? isZh
                  ? '部分完成'
                  : 'Partial'
                : t.quality.pillarStatusWarn}
          </Badge>
        </div>
      </Card>

      {/* 6 Hard-Invariant Gate Pillars */}
      <section className="space-y-2.5">
        <h2 className="text-sm font-semibold tracking-[-0.01em]">
          {isZh ? '确定性硬不变量质量门禁（6 项）' : 'Deterministic Hard-Invariant Gates (6)'}
        </h2>
        <div className="grid items-start gap-3 md:grid-cols-2">
          {HARD_GATES.map((gate) => {
            const gateIssues = issuesByGate.get(gate.key) ?? []
            const hasCritical = gateIssues.some((i) => i.severity === 'critical')
            const status: CheckStatus =
              gateIssues.length === 0 ? 'pass' : hasCritical ? 'fail' : 'warn'
            const open = expandedGate === gate.key
            const ratio = gateIssues.length === 0 ? 1 : Math.max(0.15, 1 - gateIssues.length / Math.max(1, summary.translatable_blocks))

            return (
              <Card key={gate.key} className="overflow-hidden shadow-card">
                <button
                  type="button"
                  onClick={() => setExpandedGate(open ? null : gate.key)}
                  className="flex w-full flex-col gap-2 p-4 text-left transition-colors hover:bg-muted/25"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium">
                      {isZh ? gate.labelZh : gate.labelEn}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className={cn('text-xs font-semibold', STATUS_TONE[status])}>
                        {gateIssues.length === 0
                          ? t.quality.pillarStatusPass
                          : `${gateIssues.length} ${isZh ? '项异常' : 'issue(s)'}`}
                      </span>
                      {open ? (
                        <ChevronDown className="size-4 text-muted-foreground" />
                      ) : (
                        <ChevronRight className="size-4 text-muted-foreground" />
                      )}
                    </div>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                    <div
                      className={cn('h-full rounded-full transition-all', STATUS_BAR[status])}
                      style={{ width: `${Math.round(ratio * 100)}%` }}
                    />
                  </div>
                </button>
                {open ? (
                  <div className="border-t border-border/70 bg-muted/20 px-4 py-3 text-xs">
                    {gateIssues.length === 0 ? (
                      <p className="text-muted-foreground">
                        {isZh ? '该门禁无异常，所有译文块均满足硬不变量约束。' : 'No violations detected for this invariant.'}
                      </p>
                    ) : (
                      <ul className="space-y-1.5">
                        {gateIssues.map((iss) => (
                          <li key={iss.id} className="flex items-start justify-between gap-2">
                            <span>
                              <span className="font-mono font-semibold uppercase">
                                {iss.severity}
                              </span>
                              {iss.block_id ? ` (${iss.block_id})` : ''}: {iss.message}
                            </span>
                            {iss.block_id ? (
                              <div className="flex shrink-0 items-center gap-2">
                                <Button
                                  variant="outline"
                                  size="sm"
                                  className="h-6 px-2 text-[11px]"
                                  onClick={() => openQuickEdit(iss.block_id!)}
                                >
                                  <Edit3 className="size-3" />
                                  {isZh ? '快速精修' : 'Quick Fix'}
                                </Button>
                                <Button
                                  variant="link"
                                  size="sm"
                                  className="h-auto p-0 text-xs"
                                  onClick={() => navigate(`/jobs/${encodeURIComponent(jobId)}/review`)}
                                >
                                  {isZh ? '审校台' : 'Workbench'}
                                </Button>
                              </div>
                            ) : null}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                ) : null}
              </Card>
            )
          })}
        </div>
      </section>

      {/* Compile & Export + Deliverables with PreviewDrawer */}
      <Card className="p-5 shadow-card">
        <div className="mb-4 flex items-center gap-2">
          <FileOutput className="size-4 text-primary" />
          <h2 className="text-sm font-semibold">
            {isZh ? '编译出版成品与在线预览' : 'Compile Deliverables & Inline Preview'}
          </h2>
        </div>

        <div className="flex flex-wrap items-end gap-3">
          <div className="space-y-1">
            <label className="text-xs text-muted-foreground">
              {isZh ? '导出格式' : 'Format'}
            </label>
            <Select value={exportFormat} onValueChange={(v) => setExportFormat(v as ExportFormat)}>
              <SelectTrigger className="w-32">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="pdf">PDF</SelectItem>
                <SelectItem value="epub">EPUB 3</SelectItem>
                <SelectItem value="html">HTML</SelectItem>
                <SelectItem value="markdown">Markdown</SelectItem>
                <SelectItem value="docx">DOCX</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-1">
            <label className="text-xs text-muted-foreground">
              {isZh ? '排版布局 / PDF 引擎' : 'Layout / PDF Engine'}
            </label>
            <Select value={layout} onValueChange={(v) => setLayout(v as LayoutVariant)}>
              <SelectTrigger className="w-60">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="single">
                  {isZh ? '单栏出版排版（Typst 重排）' : 'Single Column (Typst Reflow)'}
                </SelectItem>
                <SelectItem value="two-col">
                  {isZh ? '学术双栏排版（Typst 重排）' : 'Two-Column Academic (Typst Reflow)'}
                </SelectItem>
                <SelectItem value="bilingual">
                  {isZh ? '双语对照排版（Typst 重排）' : 'Bilingual Side-by-Side (Typst Reflow)'}
                </SelectItem>
                {exportFormat === 'pdf' ? (
                  <>
                    <SelectItem value="facsimile" disabled={!isPdfSource}>
                      {isZh
                        ? '原版保真覆写（BabelDOC）'
                        : 'Original-Layout Facsimile (BabelDOC)'}
                    </SelectItem>
                    <SelectItem value="facsimile-bilingual" disabled={!isPdfSource}>
                      {isZh
                        ? '原版双语对照（BabelDOC）'
                        : 'Original-Layout Bilingual (BabelDOC)'}
                    </SelectItem>
                  </>
                ) : null}
              </SelectContent>
            </Select>
          </div>

          {exportFormat === 'pdf' ? (
            <div className="space-y-1">
              <label className="text-xs text-muted-foreground">
                {isZh ? '主字体覆盖（可选）' : 'Font Family (optional)'}
              </label>
              <Input
                className="h-9 w-44 font-mono text-xs"
                value={fontFamily}
                onChange={(e) => setFontFamily(e.target.value)}
                placeholder="Noto Serif CJK SC"
              />
            </div>
          ) : null}

          {exportFormat === 'pdf' && isFacsimileLayout(layout) ? (
            <label className="flex items-center gap-2 pb-2 text-xs text-muted-foreground">
              <Checkbox
                checked={fallbackToReflow}
                onCheckedChange={(checked) => setFallbackToReflow(Boolean(checked))}
              />
              {isZh ? '保真异常自动降级 Typst' : 'Fallback to Typst on failure'}
            </label>
          ) : null}

          <label className="flex items-center gap-2 pb-2 text-xs text-muted-foreground">
            <Checkbox
              checked={allowIssues}
              onCheckedChange={(checked) => setAllowIssues(Boolean(checked))}
            />
            {isZh ? '忽略未解决告警强制导出' : 'Allow open issues'}
          </label>

          <Button
            onClick={handleExport}
            disabled={
              exportMutation.isPending ||
              (exportFormat === 'pdf' && isFacsimileLayout(layout) && !facsimileAvailable)
            }
          >
            {exportMutation.isPending
              ? isZh
                ? '正在编译…'
                : 'Compiling…'
              : isZh
                ? '编译导出'
                : 'Export'}
          </Button>
        </div>

        {lastFallbackNotice ? (
          <p className="mt-2.5 flex items-center gap-1.5 rounded-md border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
            <AlertTriangle className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            {lastFallbackNotice}
          </p>
        ) : null}

        {exportFormat === 'pdf' && isFacsimileLayout(layout) ? (
          facsimileAvailable ? (
            <p className="mt-2.5 rounded-md border border-primary/25 bg-primary/5 px-3 py-2 text-xs text-foreground">
              {isZh
                ? 'BabelDOC 原版保真引擎将直接复用 UBT 已验证的译文与审校修改（零重复 LLM 扣费），在原 PDF 坐标上生成单语覆写或原页双语对照成品。'
                : 'BabelDOC facsimile engine reuses your verified UBT translations & workbench edits (zero duplicate LLM cost) to render layout-preserving mono or bilingual PDF.'}
            </p>
          ) : (
            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
              <span>
                {isZh
                  ? '尚未安装可选扩展 BabelDOC：请先运行 uv sync --extra facsimile，或一键切换为 Typst 出版重排导出。'
                  : 'Optional BabelDOC extra is not installed: run uv sync --extra facsimile, or switch to Typst publication reflow.'}
              </span>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-6 px-2 text-[11px]"
                onClick={() => setLayout('single')}
              >
                {isZh ? '切回 Typst 重排' : 'Switch to Typst Reflow'}
              </Button>
            </div>
          )
        ) : null}

        {allowIssues ? (
          <p className="mt-2.5 flex items-center gap-1.5 rounded-md border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
            <AlertTriangle className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            {isZh
              ? '警告：强制导出将跳过未解决的质量门禁告警，成品可能包含漏译、公式异常或术语不一致。'
              : 'Warning: forcing export bypasses open quality gate issues; the deliverable may contain missing translations, math errors, or glossary drift.'}
          </p>
        ) : null}

        {summary.artifacts.length > 0 ? (
          <div className="mt-5 divide-y divide-border rounded-lg border border-border">
            {summary.artifacts.map((art) => (
              <div
                key={art.artifact_id}
                className="flex flex-wrap items-center justify-between gap-3 px-4 py-3"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2 text-sm font-medium">
                    <Badge variant="secondary" className="font-mono text-[11px] uppercase">
                      {art.format}
                    </Badge>
                    <span>{formatLayoutLabel(art.layout_variant, isZh, art.format)}</span>
                    <span className="font-mono text-xs text-muted-foreground">
                      {formatArtifactSize(art.size_bytes)}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate font-mono text-xs text-muted-foreground">
                    {artifactFilename(art)}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {isPreviewableArtifact(art) ? (
                    <Button variant="outline" size="sm" onClick={() => setPreviewItem(art)}>
                      <Eye />
                      {t.quality.previewAction}
                    </Button>
                  ) : null}
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() =>
                      triggerBrowserDownload(
                        artifactDownloadUrl(jobId, art.artifact_id),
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
        ) : (
          <p className="mt-4 text-xs text-muted-foreground">
            {isZh ? '尚未生成成品，点击上方「编译导出」即可生成 PDF / EPUB / HTML 等文件。' : 'No deliverables compiled yet. Choose a format and layout above to export.'}
          </p>
        )}
      </Card>

      {previewItem ? (
        <PreviewDrawer jobId={jobId} item={previewItem} onClose={() => setPreviewItem(null)} />
      ) : null}

      {/* In-place Post-Edit Drawer (Quick Fix without leaving Quality Gate) */}
      <Sheet open={Boolean(quickEditBlockId)} onOpenChange={(open) => !open && setQuickEditBlockId(null)}>
        <SheetContent side="right" className="flex w-full flex-col gap-4 overflow-y-auto sm:max-w-xl">
          <SheetHeader>
            <SheetTitle className="font-mono text-sm">
              {isZh ? `原地快速精修 · ${quickEditBlockId ?? ''}` : `Quick Post-Edit · ${quickEditBlockId ?? ''}`}
            </SheetTitle>
            <SheetDescription className="text-xs">
              {isZh
                ? '修改后将自动重跑全部 6 项硬不变量门禁并更新质量状态。'
                : 'Saving automatically re-runs all 6 hard-invariant gates and updates this report.'}
            </SheetDescription>
          </SheetHeader>

          {quickEditBlock ? (
            <div className="space-y-4">
              {quickEditIssues.length > 0 ? (
                <div className="space-y-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-950 dark:text-amber-200">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="size-3.5 shrink-0" />
                    {isZh
                      ? `待修复门禁告警（${quickEditIssues.length} 项）`
                      : `Active Gate Finding(s) (${quickEditIssues.length})`}
                  </div>
                  <ul className="space-y-1 pl-5 list-disc">
                    {quickEditIssues.map((iss) => (
                      <li key={iss.id} className="leading-relaxed">
                        <span className="font-mono text-[10px] font-semibold uppercase">
                          [{iss.severity}]
                        </span>{' '}
                        {iss.message}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}

              <div className="rounded-lg border border-border/80 bg-muted/30 p-3 text-xs">
                <div className="mb-1 font-mono text-[11px] text-muted-foreground">
                  {isZh ? '原文' : 'Source'}
                </div>
                <pre className="whitespace-pre-wrap font-sans leading-relaxed">
                  {quickEditBlock.source_text}
                </pre>
              </div>

              <AnchorIntegrityNotice
                source={quickEditBlock.source_text}
                draft={quickEditDraft}
                onInsertTag={(tag) => setQuickEditDraft((prev) => `${prev}${tag}`)}
              />

              <div className="space-y-1.5">
                <label
                  htmlFor="quick-edit-translation"
                  className="block font-mono text-[11px] text-muted-foreground"
                >
                  {isZh ? '译文' : 'Translation'}
                </label>
                <Textarea
                  id="quick-edit-translation"
                  autoFocus
                  value={quickEditDraft}
                  onChange={(e) => setQuickEditDraft(e.target.value)}
                  rows={8}
                  className="font-serif text-sm leading-relaxed"
                />
              </div>

              <div className="flex justify-end gap-2">
                <Button variant="ghost" size="sm" onClick={() => setQuickEditBlockId(null)}>
                  {t.common.cancel}
                </Button>
                <Button size="sm" disabled={editBlockMutation.isPending} onClick={saveQuickEdit}>
                  <Save />
                  {isZh ? '保存并重验' : 'Save & Verify'}
                </Button>
              </div>
            </div>
          ) : (
            <p className="text-xs text-muted-foreground">{isZh ? '加载块数据中…' : 'Loading block…'}</p>
          )}
        </SheetContent>
      </Sheet>
    </div>
  )
}

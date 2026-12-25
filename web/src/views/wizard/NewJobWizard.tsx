import React, { useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  FileText,
  Loader2,
  RefreshCw,
  Sparkles,
  UploadCloud,
  X,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { Alert, AlertDescription } from '@/components/ui/Alert'
import { useToast } from '@/components/ui/useToast'
import { cn } from '@/lib/utils'
import { type AssessResponse, type PdfParserMode, type PdfRenderMode } from '@/api/client'
import {
  useAssessUpload,
  useCreateJobFromPath,
  useProviders,
  useSystemInfo,
  useUploadJob,
} from '@/queries/useUbtQueries'
import { useI18n } from '@/i18n/useI18n'
import { ChoiceSelect, FieldLabel, WizardSection } from './WizardPrimitives'
import { describePdfModeReason, formatFileSize, isPdfSourceName } from './wizardHelpers'

const LANGUAGES: ReadonlyArray<{ value: string; label: string }> = [
  { value: 'zh', label: '简体中文 (zh)' },
  { value: 'zh-tw', label: '繁體中文 (zh-tw)' },
  { value: 'en', label: 'English (en)' },
  { value: 'ja', label: '日本語 (ja)' },
  { value: 'ko', label: '한국어 (ko)' },
  { value: 'de', label: 'Deutsch (de)' },
  { value: 'fr', label: 'Français (fr)' },
  { value: 'es', label: 'Español (es)' },
  { value: 'ru', label: 'Русский (ru)' },
]

export function NewJobWizard() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()
  const navigate = useNavigate()

  const { data: sysInfo } = useSystemInfo()
  const { data: providers = [] } = useProviders()
  const assessMutation = useAssessUpload()
  const uploadMutation = useUploadJob()
  const pathMutation = useCreateJobFromPath()

  const fileInputRef = useRef<HTMLInputElement>(null)
  const glossaryInputRef = useRef<HTMLInputElement>(null)
  const assessReqIdRef = useRef(0)

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [glossaryFile, setGlossaryFile] = useState<File | null>(null)
  const [assessment, setAssessment] = useState<AssessResponse | null>(null)
  const [isDragOver, setIsDragOver] = useState(false)
  const [showServerPath, setShowServerPath] = useState(false)
  const [serverPath, setServerPath] = useState('')

  const [targetLang, setTargetLang] = useState('zh')
  const [profile, setProfile] = useState('general')
  const [pdfParser, setPdfParser] = useState<PdfParserMode>('auto')
  const [pdfRenderMode, setPdfRenderMode] = useState<PdfRenderMode>('reflow')
  const userTouchedPdfModeRef = useRef(false)
  const [selectedProvider, setSelectedProvider] = useState('__default__')
  const [enableCascadeOverride, setEnableCascadeOverride] = useState<boolean | null>(null)
  const [strongProvider, setStrongProvider] = useState('__env__')
  const [strongModelInput, setStrongModelInput] = useState('')
  const [pages, setPages] = useState('')
  const [pdfPassword, setPdfPassword] = useState('')
  const [scopeMode, setScopeMode] = useState<'full' | 'trial2' | 'custom'>('full')
  const [customSectionIds, setCustomSectionIds] = useState<string[]>([])
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [runLlm, setRunLlm] = useState(true)
  const [dryRun, setDryRun] = useState(false)

  const defaultCascadeOn = Boolean(sysInfo?.cascade_enabled && sysInfo?.strong_model)
  const effectiveEnableCascade = enableCascadeOverride ?? defaultCascadeOn
  const resolvedStrongProvider = strongProvider === '__env__' ? undefined : strongProvider
  const resolvedStrongModel = strongModelInput.trim() || undefined

  const apiKeyMissing = sysInfo?.api_key_configured === false && providers.length === 0
  const isSubmitting = uploadMutation.isPending || pathMutation.isPending
  const submitError = uploadMutation.error?.message ?? pathMutation.error?.message ?? null

  const runAssess = (file: File, nextPages = pages, nextPass = pdfPassword) => {
    const reqId = ++assessReqIdRef.current
    assessMutation.mutate(
      { file, pages: nextPages, pdfPassword: nextPass },
      {
        onSuccess: (res) => {
          if (assessReqIdRef.current === reqId) {
            setAssessment(res)
            setScopeMode('full')
            setCustomSectionIds((res.sections ?? []).slice(0, 2).map((s) => s.section_id))
            if (!userTouchedPdfModeRef.current && res.recommended_pdf_mode) {
              setPdfRenderMode(res.recommended_pdf_mode)
            }
          }
        },
        onError: () => {
          if (assessReqIdRef.current === reqId) setAssessment(null)
        },
      }
    )
  }

  const handleFilePick = (file: File | null) => {
    if (!file) return
    setSelectedFile(file)
    setShowServerPath(false)
    setServerPath('')
    setAssessment(null)
    userTouchedPdfModeRef.current = false
    if (!isPdfSourceName(file.name)) {
      setPdfRenderMode('reflow')
    }
    runAssess(file)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(false)
    handleFilePick(e.dataTransfer.files?.[0] ?? null)
  }

  const resolvedProvider = selectedProvider === '__default__' ? undefined : selectedProvider
  const isPdfSelected = showServerPath
    ? !serverPath.trim() || isPdfSourceName(serverPath)
    : !selectedFile || isPdfSourceName(selectedFile.name)
  const facsimileAvailable = Boolean(
    assessment?.facsimile_available ?? sysInfo?.facsimile_available
  )

  const handleSelectPdfMode = (mode: PdfRenderMode) => {
    userTouchedPdfModeRef.current = true
    setPdfRenderMode(mode)
    if (mode === 'facsimile' && facsimileAvailable && pdfParser !== 'auto' && pdfParser !== 'facsimile') {
      setPdfParser('auto')
    }
  }

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const effectiveRenderMode: PdfRenderMode = isPdfSelected ? pdfRenderMode : 'reflow'
    const cascadeActive = runLlm && !dryRun && effectiveEnableCascade
    const assessedSections = assessment?.sections ?? []
    const trialSectionsVal =
      !isPdfSelected && assessedSections.length >= 3 && scopeMode === 'trial2' ? 2 : undefined
    const sectionIdsVal =
      !isPdfSelected &&
      assessedSections.length >= 3 &&
      scopeMode === 'custom' &&
      customSectionIds.length > 0 &&
      customSectionIds.length < assessedSections.length
        ? customSectionIds
        : undefined
    if (showServerPath) {
      if (!serverPath.trim()) return
      pathMutation.mutate(
        {
          source_path: serverPath.trim(),
          target_lang: targetLang,
          profile,
          pdf_parser: pdfParser,
          pdf_render_mode: effectiveRenderMode,
          pages: pages.trim() || null,
          pdf_password: pdfPassword || null,
          provider: resolvedProvider ?? null,
          strong_provider: cascadeActive ? (resolvedStrongProvider ?? null) : null,
          strong_model: cascadeActive ? (resolvedStrongModel ?? null) : null,
          enable_cascade: runLlm && !dryRun ? effectiveEnableCascade : false,
          run_llm: runLlm,
          dry_run: dryRun,
        },
        {
          onSuccess: (summary) => {
            toast.push(
              isZh ? `已创建翻译任务：${summary.job.title}` : `Created job: ${summary.job.title}`,
              'success'
            )
            navigate(`/jobs/${encodeURIComponent(summary.job.job_id)}`)
          },
        }
      )
      return
    }

    if (!selectedFile) return
    uploadMutation.mutate(
      {
        file: selectedFile,
        targetLang,
        profile,
        pdfParser,
        pdfRenderMode: effectiveRenderMode,
        pages,
        pdfPassword,
        trialSections: trialSectionsVal,
        sectionIds: sectionIdsVal,
        provider: resolvedProvider,
        strongProvider: cascadeActive ? resolvedStrongProvider : undefined,
        strongModel: cascadeActive ? resolvedStrongModel : undefined,
        enableCascade: runLlm && !dryRun ? effectiveEnableCascade : false,
        glossaryFile,
        runLlm,
        dryRun,
      },
      {
        onSuccess: (summary) => {
          toast.push(
            isZh ? `已创建翻译任务：${summary.job.title}` : `Created job: ${summary.job.title}`,
            'success'
          )
          navigate(`/jobs/${encodeURIComponent(summary.job.job_id)}`)
        },
      }
    )
  }

  const profileOptions = [
    { value: 'general', label: isZh ? '通用出版（general）' : 'General Publication (general)' },
    { value: 'academic', label: isZh ? '学术论文与专著（academic）' : 'Academic & Papers (academic)' },
    { value: 'technical', label: isZh ? '技术文档与代码书籍（technical）' : 'Technical & Code (technical)' },
    { value: 'literary', label: isZh ? '文学与社科译著（literary）' : 'Literary & Editorial (literary)' },
  ]

  const parserOptions = [
    {
      value: 'auto',
      label: isZh
        ? '自动路由（auto：原版保真走 BabelDOC 单源 IL，扫描页走 Vision，其余走 Fast）'
        : 'Auto routing (single-source BabelDOC for facsimile, Vision for scans, else Fast)',
    },
    {
      value: 'facsimile',
      label: isZh
        ? 'Facsimile 单源保真引擎（BabelDOC 原生段落抽取 · 100% 精准回填无错位）'
        : 'Facsimile canonical IL parser (BabelDOC single-source · 100% exact hit rate)',
    },
    {
      value: 'vision',
      label: isZh
        ? 'Vision 文档视觉引擎（推荐：扫描 PDF / 复杂公式表格 · 200 DPI 原图裁剪）'
        : 'Vision Document VLM + 200 DPI figure crops (best for scans & dense formulas)',
    },
    {
      value: 'fast',
      label: isZh
        ? 'Fast 轻量快速引擎（无 VLM 依赖 · 纯文本数字 PDF 极速提取）'
        : 'Fast digital PDF parser (zero-VLM lightweight extractor)',
    },
  ]

  const translationProviders = providers.filter((p) => (p.role ?? 'fast') !== 'vision')
  const strongFirstProviders = [
    ...translationProviders.filter((p) => p.role === 'strong'),
    ...translationProviders.filter((p) => p.role !== 'strong'),
  ]

  const providerOptions = [
    {
      value: '__default__',
      label: isZh
        ? `跟随系统默认快译模型（${sysInfo?.model ?? 'default'}）`
        : `Use default fast provider (${sysInfo?.model ?? 'default'})`,
    },
    ...translationProviders.map((p) => ({
      value: p.name,
      label: `${p.name} · ${p.model}${p.role === 'strong' ? ' [Strong]' : ''}${p.is_default && (p.role ?? 'fast') === 'fast' ? (isZh ? ' [默认]' : ' [default]') : ''}`,
    })),
  ]

  return (
    <div className="mx-auto w-full max-w-4xl p-4 sm:p-6 lg:p-8">
      <header className="mb-6 space-y-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="text-2xl font-semibold tracking-[-0.025em] text-foreground">
            {t.wizard.title}
          </h1>
          <Badge variant="outline" className="font-mono text-[11px]">
            PDF · EPUB · DOCX · HTML · MD
          </Badge>
        </div>
        <p className="text-sm text-muted-foreground">{t.wizard.subtitle}</p>
      </header>

      {apiKeyMissing && runLlm && !dryRun ? (
        <Alert className="mb-6 border-amber-500/35 bg-amber-500/10 text-amber-900 dark:text-amber-200">
          <AlertTriangle className="size-4 text-amber-600 dark:text-amber-400" />
          <AlertDescription className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span>
              {isZh
                ? '尚未配置模型供应商或 API Key。你可以直接前往「系统设置 → 模型与供应商」图形化添加，或开启演练模式（Dry-run）。'
                : 'No LLM provider or API key configured yet. Configure one in System Settings → Models & Providers, or enable Dry-run rehearsal.'}
            </span>
            <div className="flex items-center gap-2">
              <Button variant="outline" size="sm" className="h-7 text-xs" asChild>
                <Link to="/system?tab=models">{isZh ? '去配置模型' : 'Configure Model'}</Link>
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-7 text-xs"
                onClick={() => setDryRun(true)}
              >
                {isZh ? '一键开启演练模式' : 'Enable Dry-run'}
              </Button>
            </div>
          </AlertDescription>
        </Alert>
      ) : null}

      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-2xl border border-border/80 bg-card p-5 shadow-card sm:p-7"
      >
        {/* Step 01: Source Document + Live Preflight */}
        <WizardSection
          step={1}
          title={t.wizard.stepFile}
          meta={
            <button
              type="button"
              onClick={() => setShowServerPath((v) => !v)}
              className="text-xs font-medium text-primary underline-offset-4 hover:underline"
            >
              {showServerPath
                ? isZh
                  ? '切换回本地文件上传'
                  : 'Switch to file upload'
                : isZh
                  ? '或输入服务器本地路径'
                  : 'Or enter server file path'}
            </button>
          }
        >
          {showServerPath ? (
            <div className="space-y-2">
              <FieldLabel htmlFor="ubt-server-path">
                {isZh ? '服务器文件路径' : 'Server source file path'}
              </FieldLabel>
              <Input
                id="ubt-server-path"
                value={serverPath}
                onChange={(e) => setServerPath(e.target.value)}
                placeholder="/data/books/sample.pdf"
                className="font-mono text-xs"
              />
            </div>
          ) : (
            <div className="space-y-3">
              <div
                onDragOver={(e) => {
                  e.preventDefault()
                  setIsDragOver(true)
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={cn(
                  'flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors',
                  isDragOver
                    ? 'border-primary bg-primary/5'
                    : 'border-border/80 bg-background/50 hover:border-primary/50 hover:bg-muted/30'
                )}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.epub,.docx,.html,.htm,.xhtml,.md,.markdown,.txt"
                  className="hidden"
                  onChange={(e) => handleFilePick(e.target.files?.[0] ?? null)}
                />
                {selectedFile ? (
                  <div className="flex items-center gap-3">
                    <span className="flex size-10 items-center justify-center rounded-lg bg-primary/10 text-primary">
                      <FileText className="size-5" />
                    </span>
                    <div className="text-left">
                      <div className="text-sm font-medium text-foreground">{selectedFile.name}</div>
                      <div className="font-mono text-xs text-muted-foreground">
                        {formatFileSize(selectedFile.size)}
                      </div>
                    </div>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      className="size-8"
                      onClick={(e) => {
                        e.stopPropagation()
                        setSelectedFile(null)
                        setAssessment(null)
                      }}
                    >
                      <X className="size-4" />
                    </Button>
                  </div>
                ) : (
                  <>
                    <UploadCloud className="mb-2.5 size-8 text-muted-foreground" />
                    <p className="text-sm font-medium text-foreground">
                      {isZh ? '点击选择或拖放书籍文件到此处' : 'Drop a book file here or click to browse'}
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      {isZh
                        ? '支持 PDF、EPUB、DOCX、HTML、Markdown（统一解析为不可变 AST 与 Typst 出版重排）'
                        : 'Supports PDF, EPUB, DOCX, HTML, Markdown — compiled into immutable AST & Typst typesetting'}
                    </p>
                  </>
                )}
              </div>

              {/* Live Preflight Assessment Card */}
              {selectedFile ? (
                <div className="rounded-xl border border-border/70 bg-muted/25 p-3.5 text-xs">
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-semibold text-foreground">
                      <Sparkles className="size-3.5 text-primary" />
                      {isZh ? '本地预检估算' : 'Local Preflight Estimate'}
                    </span>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-6 px-2 text-[11px]"
                      disabled={assessMutation.isPending}
                      onClick={() => runAssess(selectedFile)}
                    >
                      <RefreshCw className={assessMutation.isPending ? 'animate-spin' : ''} />
                      {isZh ? '重新预检' : 'Re-assess'}
                    </Button>
                  </div>
                  {assessMutation.isPending ? (
                    <p className="text-muted-foreground">
                      {isZh ? '正在解析文档结构与预估 Token…' : 'Inspecting structure & estimating tokens…'}
                    </p>
                  ) : assessment ? (
                    assessment.encrypted ? (
                      <p className="text-amber-700 dark:text-amber-400">
                        {isZh
                          ? '检测到加密 PDF，请在下方高级选项中输入 PDF 密码后重新预检或提交。'
                          : 'Encrypted PDF detected — enter PDF password in Advanced Options below.'}
                      </p>
                    ) : (
                      <div className="space-y-2.5">
                        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                          <div>
                            <div className="text-[11px] text-muted-foreground">{isZh ? '格式 / 页数' : 'Format / Pages'}</div>
                            <div className="font-mono font-semibold">
                              {assessment.format.toUpperCase()}
                              {assessment.page_count ? ` · ${assessment.page_count}p` : ''}
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-muted-foreground">{isZh ? '待译文本块' : 'Translatable Blocks'}</div>
                            <div className="font-mono font-semibold">{assessment.estimated_blocks}</div>
                          </div>
                          <div>
                            <div className="text-[11px] text-muted-foreground">{isZh ? '预估总 Token' : 'Est. Tokens'}</div>
                            <div className="font-mono font-semibold">
                              ~{assessment.estimated_tokens.toLocaleString()}
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-muted-foreground">{isZh ? '推荐解析器' : 'Recommended Parser'}</div>
                            <div className="font-mono font-semibold">{assessment.recommended_parser}</div>
                          </div>
                        </div>
                        {assessment.format === 'pdf' ? (
                          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2 text-[11px]">
                            <span className="text-muted-foreground">
                              {describePdfModeReason(assessment.recommended_pdf_mode_reason, isZh)}
                            </span>
                            <Badge variant="secondary" className="font-mono text-[10px]">
                              {assessment.recommended_pdf_mode === 'facsimile'
                                ? isZh
                                  ? '推荐：原版保真 (BabelDOC)'
                                  : 'Recommended: Facsimile (BabelDOC)'
                                : isZh
                                  ? '推荐：出版重排 (Typst)'
                                  : 'Recommended: Reflow (Typst)'}
                            </Badge>
                          </div>
                        ) : null}
                        {assessment.format !== 'pdf' && (assessment.sections?.length ?? 0) >= 3 ? (
                          <div className="space-y-2 border-t border-border/60 pt-2.5 text-xs">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-medium text-foreground">
                                {isZh
                                  ? `章节试译范围（共 ${assessment.sections!.length} 章）`
                                  : `Chapter Scope (${assessment.sections!.length} sections)`}
                              </span>
                              <div className="inline-flex rounded-md border border-border bg-background p-0.5 text-[11px]">
                                {(
                                  [
                                    ['full', isZh ? '全书' : 'Full Book'],
                                    ['trial2', isZh ? '仅试译前 2 章' : 'Trial First 2'],
                                    ['custom', isZh ? '自定义章节' : 'Custom'],
                                  ] as const
                                ).map(([val, lbl]) => (
                                  <button
                                    key={val}
                                    type="button"
                                    onClick={() => setScopeMode(val)}
                                    className={cn(
                                      'rounded px-2 py-0.5 font-medium transition-colors',
                                      scopeMode === val
                                        ? 'bg-primary text-primary-foreground'
                                        : 'text-muted-foreground hover:text-foreground'
                                    )}
                                  >
                                    {lbl}
                                  </button>
                                ))}
                              </div>
                            </div>
                            {scopeMode === 'trial2' ? (
                              <p className="text-[11px] text-muted-foreground">
                                {isZh
                                  ? '先翻译前 2 章校准全书记忆与文风术语，满意后在任务总控一键无缝展开剩余章节（零重复扣费）。'
                                  : 'Translate only the first 2 sections first to verify style & Book Memory, then expand to the rest in 1 click with zero rework.'}
                              </p>
                            ) : null}
                            {scopeMode === 'custom' ? (
                              <div className="max-h-36 space-y-1 overflow-y-auto rounded-md border border-border/70 bg-background p-2">
                                {assessment.sections!.map((sec) => {
                                  const checked = customSectionIds.includes(sec.section_id)
                                  return (
                                    <label
                                      key={sec.section_id}
                                      className="flex cursor-pointer items-center justify-between gap-2 rounded px-1.5 py-1 text-[11px] hover:bg-muted/40"
                                    >
                                      <span className="flex min-w-0 items-center gap-2">
                                        <input
                                          type="checkbox"
                                          checked={checked}
                                          onChange={(ev) =>
                                            setCustomSectionIds((prev) =>
                                              ev.target.checked
                                                ? [...prev, sec.section_id]
                                                : prev.filter((id) => id !== sec.section_id)
                                            )
                                          }
                                        />
                                        <span className="truncate font-medium">{sec.title}</span>
                                      </span>
                                      <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                                        {sec.estimated_blocks} blk
                                      </span>
                                    </label>
                                  )
                                })}
                              </div>
                            ) : null}
                          </div>
                        ) : null}
                      </div>
                    )
                  ) : (
                    <p className="text-muted-foreground">
                      {assessMutation.error?.message ?? (isZh ? '无法预检该文件。' : 'Preflight unavailable.')}
                    </p>
                  )}
                </div>
              ) : null}
            </div>
          )}
        </WizardSection>

        {/* Step 02: Translation & Compiler Configuration */}
        <WizardSection step={2} title={t.wizard.stepDelivery}>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-2">
              <FieldLabel htmlFor="ubt-target-lang">{t.wizard.targetLang}</FieldLabel>
              <ChoiceSelect
                id="ubt-target-lang"
                value={targetLang}
                onValueChange={setTargetLang}
                options={LANGUAGES}
              />
            </div>

            <div className="space-y-2">
              <FieldLabel htmlFor="ubt-profile">
                {isZh ? '译文风格领域（Profile）' : 'Style Profile'}
              </FieldLabel>
              <ChoiceSelect
                id="ubt-profile"
                value={profile}
                onValueChange={setProfile}
                options={profileOptions}
              />
            </div>

            <div className="space-y-2">
              <FieldLabel htmlFor="ubt-provider">
                {isZh ? '翻译模型供应商' : 'LLM Provider'}
              </FieldLabel>
              <ChoiceSelect
                id="ubt-provider"
                value={selectedProvider}
                onValueChange={setSelectedProvider}
                options={providerOptions}
              />
            </div>

            {isPdfSelected ? (
              <div className="space-y-2">
                <FieldLabel htmlFor="ubt-pdf-parser">
                  {isZh ? 'PDF 语义解析引擎' : 'PDF Semantic Parser'}
                </FieldLabel>
                <ChoiceSelect
                  id="ubt-pdf-parser"
                  value={pdfParser}
                  onValueChange={(v) => setPdfParser(v as PdfParserMode)}
                  options={parserOptions}
                />
              </div>
            ) : null}
          </div>

          {/* Dual-Engine PDF Delivery Mode Switcher (auto-recommended by preflight, 1-click switch) */}
          {isPdfSelected ? (
            <div className="mt-4 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <FieldLabel>
                  {isZh ? 'PDF 出版交付引擎（可随时在导出页切换）' : 'PDF Delivery Engine (switchable at export)'}
                </FieldLabel>
                {assessment?.format === 'pdf' ? (
                  <span className="text-[11px] text-muted-foreground">
                    {isZh ? '已按文档特征自动预选' : 'Auto-selected from preflight'}
                  </span>
                ) : null}
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <button
                  type="button"
                  onClick={() => handleSelectPdfMode('facsimile')}
                  className={cn(
                    'flex flex-col items-start gap-1 rounded-xl border p-3.5 text-left transition-colors',
                    pdfRenderMode === 'facsimile'
                      ? 'border-primary bg-primary/5 ring-1 ring-primary/30'
                      : 'border-border/80 bg-background/50 hover:border-primary/40'
                  )}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="text-sm font-semibold">
                      {isZh ? '原版保真覆写 · BabelDOC' : 'Facsimile Overlay · BabelDOC'}
                    </span>
                    {assessment?.recommended_pdf_mode === 'facsimile' ? (
                      <Badge variant="default" className="text-[10px]">
                        {isZh ? '推荐' : 'Recommended'}
                      </Badge>
                    ) : null}
                  </div>
                  <p className="text-xs text-muted-foreground">
                    {isZh
                      ? '1:1 保留原版排版、双栏、矢量图表与公式，支持单语覆写和原页双语对照（零重复扣费复用 UBT 译文）。'
                      : '1:1 original layout, columns, vector charts & formulas — mono overlay or side-by-side bilingual reusing UBT translations.'}
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => handleSelectPdfMode('reflow')}
                  className={cn(
                    'flex flex-col items-start gap-1 rounded-xl border p-3.5 text-left transition-colors',
                    pdfRenderMode === 'reflow'
                      ? 'border-primary bg-primary/5 ring-1 ring-primary/30'
                      : 'border-border/80 bg-background/50 hover:border-primary/40'
                  )}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="text-sm font-semibold">
                      {isZh ? '出版级重排 · Typst + MiTeX' : 'Publication Reflow · Typst + MiTeX'}
                    </span>
                    {assessment?.recommended_pdf_mode === 'reflow' ? (
                      <Badge variant="default" className="text-[10px]">
                        {isZh ? '推荐' : 'Recommended'}
                      </Badge>
                    ) : null}
                  </div>
                  <p className="text-xs text-muted-foreground">
                    {isZh
                      ? '流式出版重排与离线 MiTeX 公式编译，适合长篇书籍、扫描件及 EPUB/HTML/DOCX 多格式输出。'
                      : 'Clean editorial reflow with offline MiTeX math — ideal for long books, scans, and multi-format EPUB/HTML/DOCX export.'}
                  </p>
                </button>
              </div>
              {pdfRenderMode === 'facsimile' && !facsimileAvailable ? (
                <p className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
                  {isZh
                    ? '提示：当前环境尚未安装可选扩展 BabelDOC（uv sync --extra facsimile）。建单与翻译可正常执行，安装后即可直接导出原版保真 PDF，或随时切换 Typst 重排导出。'
                    : 'Note: optional BabelDOC extra is not installed yet (uv sync --extra facsimile). Translation will still run normally; install it before exporting facsimile PDF, or switch to Typst reflow anytime.'}
                </p>
              ) : null}
            </div>
          ) : null}

          {/* Collapsible Advanced Options: Page Range, PDF Password, Per-Book Glossary */}
          <Collapsible open={advancedOpen} onOpenChange={setAdvancedOpen} className="mt-4">
            <CollapsibleTrigger asChild>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="-ml-2 h-8 gap-1.5 text-xs text-muted-foreground"
              >
                <ChevronDown
                  className={cn('size-3.5 transition-transform', advancedOpen && 'rotate-180')}
                />
                {isZh ? '高级选项（页码范围 / PDF 密码 / 单书术语表）' : 'Advanced Options (Page Range / PDF Password / Per-Book Glossary)'}
              </Button>
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-3">
              <div className="grid gap-4 rounded-xl border border-border/70 bg-background/50 p-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <FieldLabel htmlFor="ubt-pages">
                  {isZh ? '页码范围（可选，试翻前几页）' : 'Page Range (optional)'}
                </FieldLabel>
                <Input
                  id="ubt-pages"
                  value={pages}
                  onChange={(e) => setPages(e.target.value)}
                  placeholder="1-5, 10, 15-20"
                  className="font-mono text-xs"
                />
              </div>

              <div className="space-y-1.5">
                <FieldLabel htmlFor="ubt-pdf-pass">
                  {isZh ? 'PDF 解密密码（可选）' : 'PDF Password (optional)'}
                </FieldLabel>
                <Input
                  id="ubt-pdf-pass"
                  type="password"
                  value={pdfPassword}
                  onChange={(e) => setPdfPassword(e.target.value)}
                  placeholder="••••••"
                  className="font-mono text-xs"
                />
              </div>

              {!showServerPath ? (
                <div className="space-y-1.5 sm:col-span-2">
                  <FieldLabel htmlFor="ubt-book-glossary">
                    {isZh ? '单书专属术语表（可选，支持 .csv / .json）' : 'Per-book Glossary File (optional .csv / .json)'}
                  </FieldLabel>
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      ref={glossaryInputRef}
                      id="ubt-book-glossary"
                      type="file"
                      accept=".csv,.json"
                      className="hidden"
                      onChange={(e) => setGlossaryFile(e.target.files?.[0] ?? null)}
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      className="h-8 text-xs"
                      onClick={() => glossaryInputRef.current?.click()}
                    >
                      {glossaryFile
                        ? glossaryFile.name
                        : isZh
                          ? '选择术语表文件'
                          : 'Choose glossary file'}
                    </Button>
                    {glossaryFile ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        className="h-8 text-xs"
                        onClick={() => setGlossaryFile(null)}
                      >
                        <X className="size-3.5" />
                      </Button>
                    ) : null}
                  </div>
                </div>
              ) : null}
              </div>
            </CollapsibleContent>
          </Collapsible>
        </WizardSection>

        {/* Step 03: Execution Mode */}
        <WizardSection
          step={3}
          title={isZh ? '执行与调度方式' : 'Execution Mode'}
          meta={
            sysInfo ? (
              <span className="font-mono text-xs">
                {sysInfo.model} · {sysInfo.api_key_configured ? 'API Key OK' : 'Dry-run / MCP'}
              </span>
            ) : null
          }
        >
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="flex items-center justify-between gap-3 rounded-xl border border-border/80 bg-background/50 p-3.5">
              <div className="space-y-0.5">
                <div className="text-sm font-medium">
                  {isZh ? '建单后自动启动内置 LLM 并发翻译' : 'Auto-start built-in LLM worker'}
                </div>
                <div className="text-xs text-muted-foreground">
                  {isZh
                    ? '关闭后仅完成解析切块，可供外部 MCP Agent 领取翻译'
                    : 'Turn off to only parse & plan WorkUnits for external MCP agents'}
                </div>
              </div>
              <Switch checked={runLlm} onCheckedChange={setRunLlm} />
            </label>

            <label className="flex items-center justify-between gap-3 rounded-xl border border-border/80 bg-background/50 p-3.5">
              <div className="space-y-0.5">
                <div className="text-sm font-medium">
                  {isZh ? '演练模式（Dry-run，不消耗 Token）' : 'Dry-run rehearsal (no LLM cost)'}
                </div>
                <div className="text-xs text-muted-foreground">
                  {isZh
                    ? '使用内置 Mock 客户端跑完门禁检查与 Typst 排版导出'
                    : 'Run full gates and Typst compilation with built-in mock translator'}
                </div>
              </div>
              <Switch checked={dryRun} onCheckedChange={setDryRun} disabled={!runLlm} />
            </label>
          </div>

          {runLlm && !dryRun ? (
            <div className="mt-3 rounded-xl border border-border/80 bg-background/40 p-3.5">
              <label className="flex items-center justify-between gap-3">
                <div className="space-y-0.5">
                  <div className="text-sm font-medium">
                    {isZh
                      ? 'Stage-B 强模型级联润色（快慢双模型路由）'
                      : 'Stage-B Strong-Model Cascade Polish'}
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {isZh
                      ? '快模型高并发初译后，由强模型成组精修目录、标题与低 QE 高风险块（零回退保护）'
                      : 'After fast-model bulk translation, escalate headings, TOC, and low-QE blocks to a strong model in one grouped pass'}
                  </div>
                </div>
                <Switch
                  checked={effectiveEnableCascade}
                  onCheckedChange={(v) => setEnableCascadeOverride(v)}
                />
              </label>

              {effectiveEnableCascade ? (
                <div className="mt-3 grid gap-3 border-t border-border/60 pt-3 sm:grid-cols-2">
                  <div className="space-y-1">
                    <label
                      htmlFor="wizard-strong-provider"
                      className="text-xs font-medium text-muted-foreground"
                    >
                      {isZh ? '强模型供应商' : 'Strong Model Provider'}
                    </label>
                    <ChoiceSelect
                      id="wizard-strong-provider"
                      value={strongProvider}
                      onValueChange={setStrongProvider}
                      options={[
                        {
                          value: '__env__',
                          label: sysInfo?.strong_model
                            ? isZh
                              ? `系统默认强模型 (${sysInfo.strong_model})`
                              : `Default strong model (${sysInfo.strong_model})`
                            : isZh
                              ? '自定义模型名（复用主端点）'
                              : 'Custom model name (same endpoint)',
                        },
                        ...strongFirstProviders.map((p) => ({
                          value: p.name,
                          label: `${p.name} · ${p.model}${p.role === 'strong' ? ' [Strong]' : ''}`,
                        })),
                      ]}
                    />
                  </div>
                  <div className="space-y-1">
                    <label
                      htmlFor="wizard-strong-model"
                      className="text-xs font-medium text-muted-foreground"
                    >
                      {isZh ? '或指定强模型名（可选）' : 'Strong Model Override (optional)'}
                    </label>
                    <Input
                      id="wizard-strong-model"
                      className="h-9 font-mono text-xs"
                      value={strongModelInput}
                      onChange={(e) => setStrongModelInput(e.target.value)}
                      disabled={strongProvider !== '__env__'}
                      placeholder={sysInfo?.strong_model || 'e.g. bonsai25-27b / gpt-4.1'}
                    />
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
        </WizardSection>

        {submitError ? (
          <Alert variant="destructive">
            <AlertTriangle className="size-4" />
            <AlertDescription className="text-xs">{submitError}</AlertDescription>
          </Alert>
        ) : null}

        <div className="flex items-center justify-end gap-3 border-t border-border/70 pt-5">
          <Button type="button" variant="ghost" onClick={() => navigate('/jobs')}>
            {t.nav.missionControl}
          </Button>
          <Button
            type="submit"
            disabled={isSubmitting || (showServerPath ? !serverPath.trim() : !selectedFile)}
          >
            {isSubmitting ? <Loader2 className="animate-spin" /> : null}
            {isSubmitting
              ? isZh
                ? '正在解析并建单…'
                : 'Parsing & Creating…'
              : t.wizard.startCompile}
            {!isSubmitting ? <ArrowRight /> : null}
          </Button>
        </div>
      </form>
    </div>
  )
}

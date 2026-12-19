import React, { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  Check,
  CheckCircle2,
  Eye,
  FileOutput,
  Save,
  SplitSquareVertical,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from '@/components/ui/resizable'
import { Textarea } from '@/components/ui/textarea'
import { useToast } from '@/components/ui/useToast'
import { cn } from '@/lib/utils'
import { type BlockRecord } from '@/api/client'
import {
  useEditBlock,
  useExportJob,
  useGlossaries,
  useJobBlocks,
  useJobIssues,
} from '@/queries/useUbtQueries'
import { type BlockFilter, useUiStore } from '@/store/uiStore'
import { useI18n } from '@/i18n/useI18n'
import { AnchorIntegrityNotice } from './AnchorIntegrityNotice'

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

export function ReviewWorkbench() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()
  const { jobId = '' } = useParams<{ jobId: string }>()

  const blockFilter = useUiStore((s) => s.blockFilter)
  const setBlockFilter = useUiStore((s) => s.setBlockFilter)

  const { data: blocks = [], isLoading } = useJobBlocks(jobId, blockFilter)
  const { data: issues = [] } = useJobIssues(jobId)
  const { data: glossary = [] } = useGlossaries()
  const editMutation = useEditBlock(jobId)
  const exportMutation = useExportJob(jobId)

  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [showRichPreview, setShowRichPreview] = useState(true)
  const [draftsByJob, setDraftsByJob] = useState<Record<string, Record<string, string>>>(() => ({
    [jobId]: readDrafts(jobId),
  }))
  const drafts = draftsByJob[jobId] ?? readDrafts(jobId)

  const updateDrafts = (updater: (prev: Record<string, string>) => Record<string, string>) => {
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
  }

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

  const activeBlock = useMemo<BlockRecord | null>(() => {
    if (blocks.length === 0) return null
    return blocks.find((b) => b.block_id === selectedId) ?? blocks[0]
  }, [blocks, selectedId])

  const activeDraft = activeBlock
    ? drafts[activeBlock.block_id] ?? activeBlock.translated_text ?? ''
    : ''

  const matchedTerms = useMemo(() => {
    if (!activeBlock) return []
    const lower = activeBlock.source_text.toLowerCase()
    return glossary.filter((g) => lower.includes(g.source_term.toLowerCase()))
  }, [activeBlock, glossary])

  const handleSave = (blk: BlockRecord) => {
    const nextText = drafts[blk.block_id] ?? blk.translated_text ?? ''
    editMutation.mutate(
      { blockId: blk.block_id, translatedText: nextText },
      {
        onSuccess: () => {
          updateDrafts((prev) => {
            const next = { ...prev }
            delete next[blk.block_id]
            return next
          })
          toast.push(
            isZh ? `已保存并重验 ${blk.block_id}` : `Saved & re-verified ${blk.block_id}`,
            'success'
          )
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
    )
  }

  return (
    <div className="flex h-[calc(100vh-1rem)] min-h-[600px] flex-col">
      {/* Top Toolbar */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 bg-card px-4 py-2.5">
        <div className="flex items-center gap-3">
          <Button variant="ghost" size="sm" asChild className="-ml-2 h-8 text-xs">
            <Link to={`/jobs/${jobId}`}>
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
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg border border-border/70 bg-background p-0.5">
            {(['all', 'needs_review', 'pending', 'verified'] as BlockFilter[]).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setBlockFilter(f)}
                className={cn(
                  'rounded-md px-2.5 py-1 text-xs font-medium transition-colors',
                  blockFilter === f
                    ? 'bg-primary text-primary-foreground'
                    : 'text-muted-foreground hover:text-foreground'
                )}
              >
                {f}
              </button>
            ))}
          </div>

          <Button
            variant="outline"
            size="sm"
            className="h-8 text-xs"
            onClick={() => setShowRichPreview((v) => !v)}
          >
            <Eye />
            {showRichPreview ? (isZh ? '隐藏排版预览' : 'Hide Preview') : isZh ? '排版预览' : 'Preview'}
          </Button>

          <Button
            variant="secondary"
            size="sm"
            className="h-8 text-xs"
            disabled={exportMutation.isPending}
            onClick={() =>
              exportMutation.mutate(
                { export_format: 'pdf', layout: 'single' },
                {
                  onSuccess: () =>
                    toast.push(isZh ? '已重新编译 PDF 成品' : 'PDF re-compiled', 'success'),
                  onError: (err) => toast.push(err.message, 'error'),
                }
              )
            }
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
      ) : (
        <ResizablePanelGroup orientation="horizontal" className="min-h-0 flex-1">
          {/* Left Panel: Block List */}
          <ResizablePanel defaultSize={34} minSize={22}>
            <div className="h-full divide-y divide-border/70 overflow-y-auto bg-card/50">
              {blocks.map((blk) => {
                const isSelected = activeBlock?.block_id === blk.block_id
                const blkIssues = issuesByBlock.get(blk.block_id) ?? []
                const dirty =
                  drafts[blk.block_id] !== undefined &&
                  drafts[blk.block_id] !== (blk.translated_text ?? '')
                return (
                  <button
                    key={blk.block_id}
                    type="button"
                    onClick={() => setSelectedId(blk.block_id)}
                    className={cn(
                      'w-full px-4 py-3 text-left transition-colors',
                      isSelected ? 'bg-accent/80' : 'hover:bg-muted/35'
                    )}
                  >
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="font-mono text-muted-foreground">
                        {blk.block_id} · {blk.block_type} · rev {blk.revision}
                      </span>
                      <div className="flex items-center gap-1.5">
                        {dirty ? (
                          <span className="size-2 rounded-full bg-amber-500" title="Unsaved" />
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
                          {blk.status}
                        </Badge>
                      </div>
                    </div>
                    <p className="mt-1.5 line-clamp-2 text-xs text-foreground">{blk.source_text}</p>
                    {blkIssues.length > 0 ? (
                      <p className="mt-1 line-clamp-1 text-[11px] text-destructive">
                        {blkIssues[0]}
                      </p>
                    ) : null}
                  </button>
                )
              })}
            </div>
          </ResizablePanel>

          <ResizableHandle withHandle />

          {/* Right Panel: Editorial Bilingual Editor + KaTeX Preview + Glossary Hints */}
          <ResizablePanel defaultSize={66} minSize={40}>
            {activeBlock ? (
              <div className="flex h-full flex-col overflow-y-auto p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="font-mono text-xs text-muted-foreground">
                    {activeBlock.block_id} · {activeBlock.block_type} · section{' '}
                    {activeBlock.section_id} · rev {activeBlock.revision}
                  </div>
                  <div className="flex items-center gap-2">
                    {activeBlock.status === 'verified' ? (
                      <span className="inline-flex items-center gap-1 text-xs text-emerald-700 dark:text-emerald-400">
                        <CheckCircle2 className="size-3.5" />
                        {isZh ? '门禁已通过' : 'Verified'}
                      </span>
                    ) : null}
                    {activeBlock.translatable ? (
                      <Button
                        size="sm"
                        disabled={editMutation.isPending}
                        onClick={() => handleSave(activeBlock)}
                      >
                        {drafts[activeBlock.block_id] !== undefined ? <Save /> : <Check />}
                        {isZh ? '保存并重验' : 'Save & Verify'}
                      </Button>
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
                    {isZh ? '译文编辑（Target）' : 'Target Translation'}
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
                    <React.Suspense fallback={<p className="text-sm">{activeDraft}</p>}>
                      <RichText text={activeDraft} source={false} />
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
        </ResizablePanelGroup>
      )}
    </div>
  )
}

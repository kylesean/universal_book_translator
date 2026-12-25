import { useState } from 'react'
import { BookOpen, Loader2, Plus, Sparkles, Save } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useToast } from '@/components/ui/useToast'
import {
  useBookMemory,
  useGlossaryCandidates,
  usePrescanBookMemory,
  useUpdateBookMemory,
  useUpsertGlossary,
} from '@/queries/useUbtQueries'

interface BookMemoryPanelProps {
  jobId: string
  isZh: boolean
}

export function BookMemoryPanel({ jobId, isZh }: BookMemoryPanelProps) {
  const toast = useToast()
  const { data: memory, isLoading } = useBookMemory(jobId)
  const { data: candidates = [] } = useGlossaryCandidates(jobId)
  const updateMemory = useUpdateBookMemory(jobId)
  const prescanMemory = usePrescanBookMemory(jobId)
  const upsertGlossary = useUpsertGlossary()

  const [summaryDraft, setSummaryDraft] = useState<string | null>(null)
  const [styleDraft, setStyleDraft] = useState<string | null>(null)
  const [candidateTargets, setCandidateTargets] = useState<Record<string, string>>({})

  const effectiveSummary = summaryDraft ?? memory?.book_summary ?? ''
  const effectiveStyle = styleDraft ?? memory?.style_guide ?? ''
  const dirty =
    (summaryDraft !== null && summaryDraft !== (memory?.book_summary ?? '')) ||
    (styleDraft !== null && styleDraft !== (memory?.style_guide ?? ''))

  if (isLoading) {
    return (
      <Card className="shadow-card">
        <CardContent className="p-4 text-xs text-muted-foreground">
          {isZh ? '加载全书记忆中…' : 'Loading Book Memory…'}
        </CardContent>
      </Card>
    )
  }

  return (
    <Card className="shadow-card">
      <CardContent className="space-y-4 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <BookOpen className="size-4 text-primary" />
            <span className="text-sm font-semibold">
              {isZh ? '全书记忆与术语候选' : 'Book Memory & Term Candidates'}
            </span>
            {memory ? (
              <Badge variant="outline" className="font-mono text-[10px]">
                {memory.source} · v{memory.revision} · {memory.entities.length}{' '}
                {isZh ? '实体' : 'entities'}
              </Badge>
            ) : null}
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              disabled={prescanMemory.isPending}
              onClick={() =>
                prescanMemory.mutate(
                  { force: true },
                  {
                    onSuccess: () => {
                      setSummaryDraft(null)
                      setStyleDraft(null)
                      toast.push(
                        isZh
                          ? '全书记忆 LLM 预扫描已刷新'
                          : 'Book Memory LLM prescan refreshed',
                        'success'
                      )
                    },
                    onError: (err) => toast.push(err.message, 'error'),
                  }
                )
              }
            >
              {prescanMemory.isPending ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Sparkles className="size-3.5" />
              )}
              {isZh ? 'AI 预扫描' : 'AI Prescan'}
            </Button>
            <Button
              size="sm"
              disabled={!dirty || updateMemory.isPending}
              onClick={() =>
                updateMemory.mutate(
                  {
                    book_summary: effectiveSummary,
                    style_guide: effectiveStyle,
                  },
                  {
                    onSuccess: () => {
                      setSummaryDraft(null)
                      setStyleDraft(null)
                      toast.push(
                        isZh
                          ? '全书记忆已保存（若影响已译块，顶部将提示一键增量重译）'
                          : 'Book Memory saved (stale blocks will be flagged for incremental recompile)',
                        'success'
                      )
                    },
                    onError: (err) => toast.push(err.message, 'error'),
                  }
                )
              }
            >
              <Save className="size-3.5" />
              {isZh ? '保存记忆' : 'Save Memory'}
            </Button>
          </div>
        </div>

        <div className="grid gap-3 md:grid-cols-2">
          <div className="space-y-1.5">
            <Label className="text-xs">{isZh ? '全书摘要' : 'Book Summary'}</Label>
            <textarea
              className="min-h-20 w-full rounded-md border border-input bg-background px-3 py-2 text-xs leading-relaxed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              value={effectiveSummary}
              onChange={(e) => setSummaryDraft(e.target.value)}
              placeholder={isZh ? '核心主题、学科背景、译文语境…' : 'Core subject, domain context…'}
            />
          </div>
          <div className="space-y-1.5">
            <Label className="text-xs">{isZh ? '译文风格指南' : 'Style Guide'}</Label>
            <textarea
              className="min-h-20 w-full rounded-md border border-input bg-background px-3 py-2 text-xs leading-relaxed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              value={effectiveStyle}
              onChange={(e) => setStyleDraft(e.target.value)}
              placeholder={isZh ? '人称、标点、术语保留策略…' : 'Tone, punctuation, term retention…'}
            />
          </div>
        </div>

        {memory && memory.entities.length > 0 ? (
          <div className="space-y-1.5">
            <div className="text-xs font-medium text-muted-foreground">
              {isZh ? '全书实体账本（前 16 项）' : 'Shared Entity Ledger (top 16)'}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {memory.entities.slice(0, 16).map((ent) => (
                <Badge key={`${ent.source}:${ent.target}`} variant="secondary" className="text-[11px]">
                  <span className="font-mono">{ent.source}</span>
                  {ent.target ? <span className="ml-1 text-primary">→ {ent.target}</span> : null}
                </Badge>
              ))}
            </div>
          </div>
        ) : null}

        {candidates.length > 0 ? (
          <div className="space-y-2 border-t border-border/70 pt-3">
            <div className="text-xs font-medium text-muted-foreground">
              {isZh
                ? '自动挖掘的高频术语候选（填入目标译名即可加入本任务术语表并触发增量重编译）'
                : 'Mined High-Frequency Term Candidates (enter target term to add to job glossary & trigger incremental recompile)'}
            </div>
            <div className="grid gap-2 sm:grid-cols-2">
              {candidates.slice(0, 8).map((cand) => {
                const targetVal = candidateTargets[cand.term] ?? ''
                return (
                  <div
                    key={cand.term}
                    className="flex items-center gap-1.5 rounded-md border border-border/70 bg-muted/20 px-2.5 py-1.5 text-xs"
                  >
                    <span className="min-w-0 flex-1 truncate font-mono" title={cand.term}>
                      {cand.term}
                    </span>
                    <Badge variant="outline" className="shrink-0 font-mono text-[10px]">
                      ×{cand.occurrences}
                    </Badge>
                    <Input
                      className="h-7 w-28 text-xs"
                      value={targetVal}
                      onChange={(e) =>
                        setCandidateTargets((prev) => ({ ...prev, [cand.term]: e.target.value }))
                      }
                      placeholder={isZh ? '译名…' : 'Target…'}
                    />
                    <Button
                      size="icon"
                      variant="ghost"
                      className="size-7 shrink-0"
                      disabled={!targetVal.trim() || upsertGlossary.isPending}
                      onClick={() =>
                        upsertGlossary.mutate(
                          {
                            scope: jobId,
                            source_term: cand.term,
                            target_term: targetVal.trim(),
                            strict: true,
                            notes: '',
                          },
                          {
                            onSuccess: () => {
                              setCandidateTargets((prev) => ({ ...prev, [cand.term]: '' }))
                              toast.push(
                                isZh
                                  ? `已添加术语「${cand.term} → ${targetVal.trim()}」，受影响块已标为过期`
                                  : `Added term "${cand.term} -> ${targetVal.trim()}"; affected blocks marked stale`,
                                'success'
                              )
                            },
                            onError: (err) => toast.push(err.message, 'error'),
                          }
                        )
                      }
                    >
                      <Plus className="size-3.5" />
                    </Button>
                  </div>
                )
              })}
            </div>
          </div>
        ) : null}
      </CardContent>
    </Card>
  )
}

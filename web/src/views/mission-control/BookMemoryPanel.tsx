import { useState } from 'react'
import { BookOpen, ChevronDown, ChevronUp, Loader2, Lock, Plus, Save, Sparkles, Unlock } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useToast } from '@/components/ui/useToast'
import type { EntityEntry } from '@/api/client'
import {
  useBookMemory,
  useGlossaryCandidates,
  usePrescanBookMemory,
  useUpdateBookMemory,
  useUpsertBookMemoryEntities,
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
  const upsertEntities = useUpsertBookMemoryEntities(jobId)
  const prescanMemory = usePrescanBookMemory(jobId)
  const upsertGlossary = useUpsertGlossary()

  const [summaryDraft, setSummaryDraft] = useState<string | null>(null)
  const [styleDraft, setStyleDraft] = useState<string | null>(null)
  const [candidateTargets, setCandidateTargets] = useState<Record<string, string>>({})
  const [showAllEntities, setShowAllEntities] = useState(false)
  const [newEntSource, setNewEntSource] = useState('')
  const [newEntTarget, setNewEntTarget] = useState('')
  const [editingEntity, setEditingEntity] = useState<EntityEntry | null>(null)
  const [editEntTarget, setEditEntTarget] = useState('')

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

  const entities = memory?.entities ?? []
  const visibleEntities = showAllEntities ? entities : entities.slice(0, 16)

  const handleAddEntity = () => {
    const src = newEntSource.trim()
    const trg = newEntTarget.trim()
    if (!src || !trg) return
    upsertEntities.mutate(
      {
        entities: [
          { source: src, target: trg, category: 'term', locked: true, notes: '', occurrences: 1 },
        ],
        override_locked: true,
      },
      {
        onSuccess: () => {
          setNewEntSource('')
          setNewEntTarget('')
          toast.push(
            isZh
              ? `已锁定实体「${src} → ${trg}」，受影响块已标为过期`
              : `Locked entity "${src} -> ${trg}"; affected blocks marked stale`,
            'success'
          )
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
    )
  }

  const handleSaveEditedEntity = () => {
    if (!editingEntity) return
    const trg = editEntTarget.trim()
    upsertEntities.mutate(
      {
        entities: [
          {
            source: editingEntity.source,
            target: trg,
            category: editingEntity.category ?? 'term',
            locked: true,
            notes: editingEntity.notes ?? '',
            occurrences: editingEntity.occurrences ?? 1,
          },
        ],
        override_locked: true,
      },
      {
        onSuccess: () => {
          setEditingEntity(null)
          toast.push(
            isZh
              ? `已更新并锁定实体「${editingEntity.source} → ${trg}」`
              : `Updated & locked entity "${editingEntity.source} -> ${trg}"`,
            'success'
          )
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
    )
  }

  const handleToggleLock = (ent: EntityEntry) => {
    upsertEntities.mutate(
      {
        entities: [
          {
            source: ent.source,
            target: ent.target,
            category: ent.category ?? 'term',
            locked: !ent.locked,
            notes: ent.notes ?? '',
            occurrences: ent.occurrences ?? 1,
          },
        ],
        override_locked: true,
      },
      {
        onSuccess: () => {
          toast.push(
            isZh
              ? `已${ent.locked ? '解锁' : '锁定'}实体「${ent.source}」`
              : `${ent.locked ? 'Unlocked' : 'Locked'} entity "${ent.source}"`,
            'info'
          )
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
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
                {memory.source} · v{memory.revision} · {entities.length}{' '}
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
            <Label htmlFor="book-memory-summary" className="text-xs">
              {isZh ? '全书摘要' : 'Book Summary'}
            </Label>
            <textarea
              id="book-memory-summary"
              rows={4}
              className="min-h-24 w-full rounded-md border border-input bg-background px-3 py-2 text-xs leading-relaxed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              value={effectiveSummary}
              onChange={(e) => setSummaryDraft(e.target.value)}
              placeholder={isZh ? '核心主题、学科背景、译文语境…' : 'Core subject, domain context…'}
            />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="book-memory-style" className="text-xs">
              {isZh ? '译文风格指南' : 'Style Guide'}
            </Label>
            <textarea
              id="book-memory-style"
              rows={4}
              className="min-h-24 w-full rounded-md border border-input bg-background px-3 py-2 text-xs leading-relaxed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              value={effectiveStyle}
              onChange={(e) => setStyleDraft(e.target.value)}
              placeholder={isZh ? '人称、标点、术语保留策略…' : 'Tone, punctuation, term retention…'}
            />
          </div>
        </div>

        {/* Editable Entity Ledger */}
        <div className="space-y-2 border-t border-border/70 pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-muted-foreground">
              {isZh
                ? `全书实体账本（共 ${entities.length} 项 · 点击可修改译名或锁定）`
                : `Shared Entity Ledger (${entities.length} · click to edit target or toggle lock)`}
            </span>
            {entities.length > 16 ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-6 px-2 text-[11px]"
                onClick={() => setShowAllEntities((v) => !v)}
              >
                {showAllEntities ? (
                  <ChevronUp className="size-3" />
                ) : (
                  <ChevronDown className="size-3" />
                )}
                {showAllEntities
                  ? isZh
                    ? '收起'
                    : 'Collapse'
                  : isZh
                    ? `展开全部 (${entities.length})`
                    : `Show all (${entities.length})`}
              </Button>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <Input
              className="h-7 w-40 font-mono text-xs"
              value={newEntSource}
              onChange={(e) => setNewEntSource(e.target.value)}
              placeholder={isZh ? '原文实体（如 MoE）' : 'Source entity'}
            />
            <Input
              className="h-7 w-44 text-xs"
              value={newEntTarget}
              onChange={(e) => setNewEntTarget(e.target.value)}
              placeholder={isZh ? '锁定译名（如 混合专家）' : 'Locked target'}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleAddEntity()
              }}
            />
            <Button
              type="button"
              size="sm"
              variant="outline"
              className="h-7 text-xs"
              disabled={!newEntSource.trim() || !newEntTarget.trim() || upsertEntities.isPending}
              onClick={handleAddEntity}
            >
              <Plus className="size-3.5" />
              {isZh ? '添加锁定实体' : 'Add Entity'}
            </Button>
          </div>

          {editingEntity ? (
            <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-primary/30 bg-primary/5 px-2.5 py-1.5 text-xs">
              <span className="font-mono font-medium">{editingEntity.source} →</span>
              <Input
                className="h-7 w-44 text-xs"
                value={editEntTarget}
                onChange={(e) => setEditEntTarget(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleSaveEditedEntity()
                }}
              />
              <Button
                type="button"
                size="sm"
                className="h-7 text-xs"
                disabled={upsertEntities.isPending}
                onClick={handleSaveEditedEntity}
              >
                {isZh ? '保存锁定' : 'Save'}
              </Button>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className="h-7 text-xs"
                onClick={() => setEditingEntity(null)}
              >
                {isZh ? '取消' : 'Cancel'}
              </Button>
            </div>
          ) : null}

          {visibleEntities.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {visibleEntities.map((ent) => (
                <div
                  key={`${ent.source}:${ent.target}`}
                  className="inline-flex items-center gap-1 rounded-md border border-border/80 bg-secondary/50 px-2 py-0.5 text-[11px]"
                >
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 hover:text-primary"
                    onClick={() => {
                      setEditingEntity(ent)
                      setEditEntTarget(ent.target)
                    }}
                  >
                    <span className="font-mono">{ent.source}</span>
                    {ent.target ? <span className="text-primary">→ {ent.target}</span> : null}
                  </button>
                  <button
                    type="button"
                    className="ml-0.5 text-muted-foreground hover:text-foreground"
                    title={ent.locked ? (isZh ? '点击解锁' : 'Unlock') : isZh ? '点击锁定' : 'Lock'}
                    onClick={() => handleToggleLock(ent)}
                  >
                    {ent.locked ? <Lock className="size-2.5 text-primary" /> : <Unlock className="size-2.5" />}
                  </button>
                </div>
              ))}
            </div>
          ) : null}
        </div>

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

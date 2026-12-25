import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  BookA,
  Check,
  Copy,
  Download,
  Layers,
  Pencil,
  Plus,
  Search,
  Trash2,
  Upload,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from '@/components/ui/empty'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { useToast } from '@/components/ui/useToast'
import { api, triggerBrowserDownload, type GlossaryTerm } from '@/api/client'
import { hasStructuredMarkup } from '@/lib/markup'
import {
  useBulkEvictTm,
  useDeleteGlossary,
  useDeleteTm,
  useGlossaries,
  useImportGlossary,
  useImportTm,
  useTmEntries,
  useUpsertGlossary,
} from '@/queries/useUbtQueries'
import { useI18n } from '@/i18n/useI18n'

const LazyRichText = React.lazy(() =>
  import('@/components/content/RichText').then((m) => ({ default: m.RichText }))
)

function FastPassage({ text, source }: { text: string; source: boolean }) {
  if (!hasStructuredMarkup(text)) {
    return <p className="whitespace-pre-wrap text-xs leading-relaxed text-foreground/90">{text}</p>
  }
  return (
    <React.Suspense
      fallback={
        <p className="whitespace-pre-wrap text-xs leading-relaxed text-foreground/90">{text}</p>
      }
    >
      <LazyRichText text={text} source={source} density="compact" />
    </React.Suspense>
  )
}

function TmPassage({ text, source }: { text: string; source: boolean }) {
  const [copied, setCopied] = useState(false)
  const copy = async (e: React.MouseEvent) => {
    e.stopPropagation()
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1400)
    } catch {
      // ignore clipboard errors
    }
  }
  return (
    <div className="group/passage relative w-full text-left">
      <div className="line-clamp-4 pr-7">
        <FastPassage text={text} source={source} />
      </div>
      <button
        type="button"
        onClick={(e) => void copy(e)}
        className="absolute right-0 top-0 hidden size-6 items-center justify-center rounded text-muted-foreground transition hover:bg-muted hover:text-foreground group-hover/passage:flex"
      >
        {copied ? <Check className="size-3.5 text-emerald-600" /> : <Copy className="size-3.5" />}
      </button>
    </div>
  )
}

export function LanguageAssetsView() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()

  const glossaryImportRef = useRef<HTMLInputElement>(null)
  const tmImportRef = useRef<HTMLInputElement>(null)

  const [activeTab, setActiveTab] = useState('glossary')
  const [glossarySearch, setGlossarySearch] = useState('')
  const [tmSearch, setTmSearch] = useState('')
  const [debouncedTmSearch, setDebouncedTmSearch] = useState('')
  const [dialogOpen, setDialogOpen] = useState(false)
  const [editingTerm, setEditingTerm] = useState<GlossaryTerm | null>(null)
  const [termScope, setTermScope] = useState('global')
  const [sourceTerm, setSourceTerm] = useState('')
  const [targetTerm, setTargetTerm] = useState('')
  const [strict, setStrict] = useState(true)
  const [notes, setNotes] = useState('')
  const [confirmDeleteTmId, setConfirmDeleteTmId] = useState<number | null>(null)
  const [confirmBulkEvict, setConfirmBulkEvict] = useState(false)

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedTmSearch(tmSearch), 250)
    return () => window.clearTimeout(timer)
  }, [tmSearch])

  const { data: terms = [], isLoading: glossaryLoading } = useGlossaries()
  const { data: tmEntries = [], isLoading: tmLoading } = useTmEntries(debouncedTmSearch)

  const upsertMutation = useUpsertGlossary()
  const deleteTermMutation = useDeleteGlossary()
  const importGlossaryMutation = useImportGlossary()
  const deleteTmMutation = useDeleteTm()
  const importTmMutation = useImportTm()
  const bulkEvictMutation = useBulkEvictTm()

  const filteredTerms = useMemo(() => {
    const q = glossarySearch.trim().toLowerCase()
    if (!q) return terms
    return terms.filter((item) =>
      `${item.source_term} ${item.target_term} ${item.notes} ${item.scope}`.toLowerCase().includes(q)
    )
  }, [terms, glossarySearch])

  const openAddDialog = () => {
    setEditingTerm(null)
    setTermScope('global')
    setSourceTerm('')
    setTargetTerm('')
    setStrict(true)
    setNotes('')
    setDialogOpen(true)
  }

  const openEditDialog = (term: GlossaryTerm) => {
    setEditingTerm(term)
    setTermScope(term.scope)
    setSourceTerm(term.source_term)
    setTargetTerm(term.target_term)
    setStrict(term.strict)
    setNotes(term.notes)
    setDialogOpen(true)
  }

  const handleSaveTerm = (e: React.FormEvent) => {
    e.preventDefault()
    if (!sourceTerm.trim() || !targetTerm.trim()) return
    upsertMutation.mutate(
      {
        scope: termScope || 'global',
        source_term: sourceTerm.trim(),
        target_term: targetTerm.trim(),
        strict,
        notes: notes.trim(),
      },
      {
        onSuccess: () => {
          toast.push(
            isZh
              ? `已保存术语「${sourceTerm.trim()} → ${targetTerm.trim()}」：含该术语的已译任务已标为过期，可在任务总控一键增量重编译`
              : `Saved term "${sourceTerm.trim()} -> ${targetTerm.trim()}": matching translated jobs are now flagged for 1-click incremental recompile`,
            'success'
          )
          setDialogOpen(false)
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
    )
  }

  return (
    <div className="mx-auto w-full max-w-6xl space-y-5 p-4 sm:p-6">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-semibold tracking-[-0.02em]">
            <BookA className="size-5 text-primary" />
            {t.nav.languageAssets}
          </h1>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {isZh
              ? '全局术语锁与翻译记忆库（支持 CSV / JSON / TMX 导入导出）'
              : 'Global glossary locks & Translation Memory (CSV / JSON / TMX import & export)'}
          </p>
        </div>
        {activeTab === 'glossary' ? (
          <Button size="sm" onClick={openAddDialog}>
            <Plus />
            {isZh ? '新增术语' : 'Add Term'}
          </Button>
        ) : null}
      </header>

      <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
        <TabsList>
          <TabsTrigger value="glossary" className="gap-1.5">
            <BookA className="size-3.5" />
            {isZh ? '术语表' : 'Glossary'} ({terms.length})
          </TabsTrigger>
          <TabsTrigger value="tm" className="gap-1.5">
            <Layers className="size-3.5" />
            {isZh ? '翻译记忆库 (TM)' : 'Translation Memory'} ({tmEntries.length})
          </TabsTrigger>
        </TabsList>

        <TabsContent value="glossary" className="space-y-3 pt-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="relative w-full max-w-sm">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 size-3.5 text-muted-foreground" />
              <Input
                value={glossarySearch}
                onChange={(e) => setGlossarySearch(e.target.value)}
                placeholder={isZh ? '搜索源术语、目标译法或备注…' : 'Filter source, target, or notes…'}
                className="h-8 pl-8 text-xs"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={glossaryImportRef}
                type="file"
                accept=".json,.csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (!f) return
                  importGlossaryMutation.mutate(
                    { file: f, scope: 'global' },
                    {
                      onSuccess: (res) =>
                        toast.push(
                          isZh ? `成功导入 ${res.imported} 条术语` : `Imported ${res.imported} terms`,
                          'success'
                        ),
                      onError: (err) => toast.push(err.message, 'error'),
                    }
                  )
                  e.target.value = ''
                }}
              />
              <Button
                variant="outline"
                size="sm"
                className="h-8 text-xs"
                disabled={importGlossaryMutation.isPending}
                onClick={() => glossaryImportRef.current?.click()}
              >
                <Upload />
                {isZh ? '导入 JSON/CSV' : 'Import'}
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="h-8 text-xs"
                onClick={() => triggerBrowserDownload(api.exportGlossaryUrl(), 'ubt_glossary.json')}
              >
                <Download />
                {isZh ? '导出 JSON' : 'Export'}
              </Button>
              <span className="text-xs text-muted-foreground tabular-nums">
                {filteredTerms.length} / {terms.length}
              </span>
            </div>
          </div>

          <div className="overflow-hidden rounded-xl border border-border/80 bg-card shadow-card">
            {glossaryLoading ? (
              <p className="p-6 text-sm text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</p>
            ) : filteredTerms.length === 0 ? (
              <Empty className="py-12">
                <EmptyHeader>
                  <EmptyTitle>{isZh ? '暂无术语条目' : 'No glossary terms yet'}</EmptyTitle>
                  <EmptyDescription>
                    {isZh
                      ? '添加或批量导入严格术语后，翻译与审校门禁会自动校验每段译文的一致性。'
                      : 'Add or import strict terms to enforce consistent terminology across every job.'}
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>{isZh ? '原文术语' : 'Source Term'}</TableHead>
                    <TableHead>{isZh ? '目标译法' : 'Target Term'}</TableHead>
                    <TableHead>{isZh ? '范围 / 模式' : 'Scope / Mode'}</TableHead>
                    <TableHead>{isZh ? '备注' : 'Notes'}</TableHead>
                    <TableHead className="w-24 text-right" />
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {filteredTerms.map((item) => (
                    <TableRow key={item.id}>
                      <TableCell className="font-medium">{item.source_term}</TableCell>
                      <TableCell className="font-medium text-primary">{item.target_term}</TableCell>
                      <TableCell>
                        <div className="flex items-center gap-1.5">
                          <Badge variant="outline" className="font-mono text-[10px]">
                            {item.scope}
                          </Badge>
                          {item.strict ? (
                            <Badge variant="secondary" className="text-[10px]">
                              strict
                            </Badge>
                          ) : null}
                        </div>
                      </TableCell>
                      <TableCell className="max-w-xs truncate text-xs text-muted-foreground">
                        {item.notes || '—'}
                      </TableCell>
                      <TableCell className="text-right">
                        <div className="inline-flex items-center gap-1">
                          <Button
                            variant="ghost"
                            size="icon"
                            className="size-7 text-muted-foreground hover:text-foreground"
                            onClick={() => openEditDialog(item)}
                            title={isZh ? '编辑术语' : 'Edit term'}
                            aria-label={isZh ? `编辑术语 ${item.source_term}` : `Edit term ${item.source_term}`}
                          >
                            <Pencil className="size-3.5" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="size-7 text-muted-foreground hover:text-destructive"
                            onClick={() =>
                              deleteTermMutation.mutate(item.id, {
                                onSuccess: () =>
                                  toast.push(isZh ? '已删除术语' : 'Term deleted', 'success'),
                              })
                            }
                            title={isZh ? '删除术语' : 'Delete term'}
                            aria-label={isZh ? `删除术语 ${item.source_term}` : `Delete term ${item.source_term}`}
                          >
                            <Trash2 className="size-3.5" />
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </div>
        </TabsContent>

        <TabsContent value="tm" className="space-y-3 pt-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="relative w-full max-w-sm">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 size-3.5 text-muted-foreground" />
              <Input
                value={tmSearch}
                onChange={(e) => setTmSearch(e.target.value)}
                placeholder={isZh ? '搜索翻译记忆库原文或译文…' : 'Search TM source or target text…'}
                className="h-8 pl-8 text-xs"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={tmImportRef}
                type="file"
                accept=".json,.tmx,.xml"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (!f) return
                  importTmMutation.mutate(
                    { file: f },
                    {
                      onSuccess: (res) =>
                        toast.push(
                          isZh ? `成功导入 ${res.imported} 条翻译记忆` : `Imported ${res.imported} TM entries`,
                          'success'
                        ),
                      onError: (err) => toast.push(err.message, 'error'),
                    }
                  )
                  e.target.value = ''
                }}
              />
              <Button
                variant="outline"
                size="sm"
                className="h-8 text-xs"
                disabled={importTmMutation.isPending}
                onClick={() => tmImportRef.current?.click()}
              >
                <Upload />
                {isZh ? '导入 JSON/TMX' : 'Import'}
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="h-8 text-xs"
                disabled={tmEntries.length === 0}
                onClick={() => triggerBrowserDownload(api.exportTmUrl(tmSearch), 'ubt_tm.json')}
              >
                <Download />
                {isZh ? '导出 JSON' : 'Export'}
              </Button>
              {tmEntries.length > 0 ? (
                <Button
                  variant="outline"
                  size="sm"
                  className="h-8 text-xs text-destructive hover:text-destructive"
                  onClick={() => setConfirmBulkEvict(true)}
                >
                  <Trash2 />
                  {tmSearch.trim()
                    ? isZh
                      ? '清空匹配项'
                      : 'Evict Matching'
                    : isZh
                      ? '清空全部 TM'
                      : 'Evict All'}
                </Button>
              ) : null}
              <span className="text-xs text-muted-foreground tabular-nums">
                {tmEntries.length} {isZh ? '条记忆' : 'entries'}
              </span>
            </div>
          </div>

          <div className="overflow-hidden rounded-xl border border-border/80 bg-card shadow-card">
            {tmLoading ? (
              <p className="p-6 text-sm text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</p>
            ) : tmEntries.length === 0 ? (
              <Empty className="py-12">
                <EmptyHeader>
                  <EmptyTitle>{isZh ? '翻译记忆库为空' : 'Translation Memory is empty'}</EmptyTitle>
                  <EmptyDescription>
                    {isZh
                      ? '每当译文块通过硬不变量门禁验证后，系统会自动沉淀至 SQLite TM，也支持导入已有 TMX / JSON。'
                      : 'Verified translations are stored here automatically; you can also import TMX or JSON.'}
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="w-24">{isZh ? '语言对' : 'Pair'}</TableHead>
                    <TableHead>{isZh ? '原文' : 'Source'}</TableHead>
                    <TableHead>{isZh ? '已验证译文' : 'Verified Target'}</TableHead>
                    <TableHead className="w-14 text-right" />
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {tmEntries.map((entry) => (
                    <TableRow key={entry.id}>
                      <TableCell className="align-top font-mono text-xs text-muted-foreground">
                        {entry.source_lang} → {entry.target_lang}
                      </TableCell>
                      <TableCell className="max-w-md align-top text-xs">
                        <TmPassage text={entry.source_text} source />
                      </TableCell>
                      <TableCell className="max-w-md align-top text-xs">
                        <TmPassage text={entry.target_text} source={false} />
                      </TableCell>
                      <TableCell className="align-top text-right">
                        <Button
                          variant="ghost"
                          size="icon"
                          className="size-7 text-muted-foreground hover:text-destructive"
                          onClick={() => setConfirmDeleteTmId(entry.id)}
                          title={isZh ? '删除此条翻译记忆' : 'Delete TM entry'}
                          aria-label={isZh ? '删除此条翻译记忆' : 'Delete TM entry'}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </div>
        </TabsContent>
      </Tabs>

      {/* Add / Edit Glossary Term Dialog */}
      <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>
              {editingTerm
                ? isZh
                  ? '编辑术语'
                  : 'Edit Glossary Term'
                : isZh
                  ? '新增全局术语'
                  : 'Add Glossary Term'}
            </DialogTitle>
            <DialogDescription>
              {isZh
                ? '严格术语会在翻译阶段注入提示词，并由硬不变量门禁自动检查。'
                : 'Strict terms are injected into translation prompts and enforced by the glossary gate.'}
            </DialogDescription>
          </DialogHeader>
          <form onSubmit={handleSaveTerm} className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="term-source">{isZh ? '原文术语' : 'Source Term'}</Label>
              <Input
                id="term-source"
                value={sourceTerm}
                onChange={(e) => setSourceTerm(e.target.value)}
                disabled={Boolean(editingTerm)}
                placeholder="Transformer"
                required
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="term-target">{isZh ? '目标译法' : 'Target Term'}</Label>
              <Input
                id="term-target"
                value={targetTerm}
                onChange={(e) => setTargetTerm(e.target.value)}
                placeholder="变换器"
                required
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="term-notes">{isZh ? '备注（可选）' : 'Notes (optional)'}</Label>
              <Input
                id="term-notes"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder={isZh ? '领域说明或使用场景' : 'Domain context'}
              />
            </div>
            <label className="flex items-center gap-2 text-xs">
              <Checkbox checked={strict} onCheckedChange={(v) => setStrict(Boolean(v))} />
              {isZh ? '开启严格锁（未匹配译法时在门禁中标为异常）' : 'Strict enforcement (flag gate issue if violated)'}
            </label>
            <DialogFooter>
              <Button type="button" variant="ghost" onClick={() => setDialogOpen(false)}>
                {t.common.cancel}
              </Button>
              <Button type="submit" disabled={upsertMutation.isPending}>
                {isZh ? '保存术语' : 'Save Term'}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <ConfirmDialog
        open={confirmDeleteTmId !== null}
        title={isZh ? '确认移除该条翻译记忆？' : 'Evict this TM entry?'}
        body={
          isZh
            ? '移除后后续任务将不会再自动复用该条译文缓存。'
            : 'Future jobs will no longer prefill this cached translation.'
        }
        confirmLabel={isZh ? '移除' : 'Evict'}
        cancelLabel={t.common.cancel}
        danger
        onConfirm={() => {
          if (confirmDeleteTmId !== null) {
            deleteTmMutation.mutate(confirmDeleteTmId, {
              onSuccess: () => toast.push(isZh ? '已移除翻译记忆' : 'TM entry evicted', 'success'),
            })
            setConfirmDeleteTmId(null)
          }
        }}
        onCancel={() => setConfirmDeleteTmId(null)}
      />

      <ConfirmDialog
        open={confirmBulkEvict}
        title={
          tmSearch.trim()
            ? isZh
              ? `确认清空匹配「${tmSearch.trim()}」的翻译记忆？`
              : `Evict TM entries matching "${tmSearch.trim()}"?`
            : isZh
              ? '确认清空全部翻译记忆库？'
              : 'Evict all Translation Memory entries?'
        }
        body={
          isZh
            ? '该操作将从 SQLite 中永久删除匹配的记忆条目，无法撤销。'
            : 'Matching TM entries will be permanently deleted from SQLite.'
        }
        confirmLabel={isZh ? '确认清空' : 'Evict'}
        cancelLabel={t.common.cancel}
        danger
        onConfirm={() => {
          setConfirmBulkEvict(false)
          bulkEvictMutation.mutate(
            { query: tmSearch.trim() || undefined },
            {
              onSuccess: (res) =>
                toast.push(
                  isZh ? `已清理 ${res.deleted} 条翻译记忆` : `Evicted ${res.deleted} TM entries`,
                  'success'
                ),
              onError: (err) => toast.push(err.message, 'error'),
            }
          )
        }}
        onCancel={() => setConfirmBulkEvict(false)}
      />
    </div>
  )
}

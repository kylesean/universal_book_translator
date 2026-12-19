import React, { useMemo, useState } from 'react'
import {
  BookA,
  Check,
  Copy,
  Layers,
  Plus,
  Search,
  Trash2,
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
import { RichText } from '@/components/content/RichText'
import {
  useDeleteGlossary,
  useDeleteTm,
  useGlossaries,
  useTmEntries,
  useUpsertGlossary,
} from '@/queries/useUbtQueries'
import { useI18n } from '@/i18n/useI18n'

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
        <RichText text={text} source={source} density="compact" />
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

  const [glossarySearch, setGlossarySearch] = useState('')
  const [tmSearch, setTmSearch] = useState('')
  const [addOpen, setAddOpen] = useState(false)
  const [sourceTerm, setSourceTerm] = useState('')
  const [targetTerm, setTargetTerm] = useState('')
  const [strict, setStrict] = useState(true)
  const [notes, setNotes] = useState('')
  const [confirmDeleteTmId, setConfirmDeleteTmId] = useState<number | null>(null)

  const { data: terms = [], isLoading: glossaryLoading } = useGlossaries()
  const { data: tmEntries = [], isLoading: tmLoading } = useTmEntries(tmSearch)
  const upsertMutation = useUpsertGlossary()
  const deleteTermMutation = useDeleteGlossary()
  const deleteTmMutation = useDeleteTm()

  const filteredTerms = useMemo(() => {
    const q = glossarySearch.trim().toLowerCase()
    if (!q) return terms
    return terms.filter((item) =>
      `${item.source_term} ${item.target_term} ${item.notes} ${item.scope}`.toLowerCase().includes(q)
    )
  }, [terms, glossarySearch])

  const handleAddTerm = (e: React.FormEvent) => {
    e.preventDefault()
    if (!sourceTerm.trim() || !targetTerm.trim()) return
    upsertMutation.mutate(
      {
        scope: 'global',
        source_term: sourceTerm.trim(),
        target_term: targetTerm.trim(),
        strict,
        notes: notes.trim(),
      },
      {
        onSuccess: () => {
          toast.push(
            isZh ? `已保存术语：${sourceTerm.trim()} → ${targetTerm.trim()}` : `Saved term ${sourceTerm.trim()}`,
            'success'
          )
          setSourceTerm('')
          setTargetTerm('')
          setNotes('')
          setStrict(true)
          setAddOpen(false)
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
              ? '管理全局术语锁（硬不变量门禁强制校验）与 SQLite 翻译记忆库（TM 自动预填充）'
              : 'Manage strict glossary locks (enforced by hard-invariant gates) and exact Translation Memory'}
          </p>
        </div>
        <Button size="sm" onClick={() => setAddOpen(true)}>
          <Plus />
          {isZh ? '新增术语' : 'Add Term'}
        </Button>
      </header>

      <Tabs defaultValue="glossary" className="w-full">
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
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="relative w-full max-w-sm">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 size-3.5 text-muted-foreground" />
              <Input
                value={glossarySearch}
                onChange={(e) => setGlossarySearch(e.target.value)}
                placeholder={isZh ? '搜索源术语、目标译法或备注…' : 'Filter source, target, or notes…'}
                className="h-8 pl-8 text-xs"
              />
            </div>
            <span className="text-xs text-muted-foreground tabular-nums">
              {filteredTerms.length} / {terms.length}
            </span>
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
                      ? '添加严格术语后，翻译与审校门禁会自动校验每段译文的一致性。'
                      : 'Add strict terms to enforce consistent terminology across every translation job.'}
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
                    <TableHead className="w-14 text-right" />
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

        <TabsContent value="tm" className="space-y-3 pt-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="relative w-full max-w-sm">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 size-3.5 text-muted-foreground" />
              <Input
                value={tmSearch}
                onChange={(e) => setTmSearch(e.target.value)}
                placeholder={isZh ? '搜索翻译记忆库原文或译文…' : 'Search TM source or target text…'}
                className="h-8 pl-8 text-xs"
              />
            </div>
            <span className="text-xs text-muted-foreground tabular-nums">
              {tmEntries.length} {isZh ? '条记忆' : 'entries'}
            </span>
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
                      ? '每当译文块通过硬不变量门禁验证后，系统会自动沉淀至 SQLite TM 以便后续复用。'
                      : 'Verified translations are automatically stored here for instant exact-match reuse.'}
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

      <Dialog open={addOpen} onOpenChange={setAddOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{isZh ? '新增全局术语' : 'Add Glossary Term'}</DialogTitle>
            <DialogDescription>
              {isZh
                ? '严格术语会在翻译阶段注入提示词，并由硬不变量门禁自动检查。'
                : 'Strict terms are injected into translation prompts and enforced by the glossary gate.'}
            </DialogDescription>
          </DialogHeader>
          <form onSubmit={handleAddTerm} className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="term-source">{isZh ? '原文术语' : 'Source Term'}</Label>
              <Input
                id="term-source"
                value={sourceTerm}
                onChange={(e) => setSourceTerm(e.target.value)}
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
              <Button type="button" variant="ghost" onClick={() => setAddOpen(false)}>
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
          isZh ? '移除后后续任务将不会再自动复用该条译文缓存。' : 'Future jobs will no longer prefill this cached translation.'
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
    </div>
  )
}

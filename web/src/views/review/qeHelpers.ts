import type { QeErrorSpan } from '@/api/client'

export interface HighlightedSegment {
  text: string
  span?: QeErrorSpan
}

export function qeRiskBadgeTone(riskLevel: string | null | undefined): string {
  switch (riskLevel) {
    case 'critical':
      return 'border-destructive/35 bg-destructive/15 text-destructive'
    case 'high':
      return 'border-amber-600/35 bg-amber-500/15 text-amber-800 dark:text-amber-300'
    case 'medium':
      return 'border-sky-600/35 bg-sky-500/10 text-sky-800 dark:text-sky-300'
    case 'low':
      return 'border-emerald-600/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
    default:
      return 'border-border bg-muted/40 text-muted-foreground'
  }
}

export function qeSpanHighlightClass(severity: string): string {
  switch (severity) {
    case 'critical':
      return 'rounded bg-destructive/20 px-0.5 text-destructive underline decoration-destructive decoration-wavy underline-offset-2'
    case 'major':
      return 'rounded bg-amber-500/20 px-0.5 text-amber-950 underline decoration-amber-600 decoration-wavy underline-offset-2 dark:text-amber-100'
    default:
      return 'rounded bg-sky-500/15 px-0.5 text-sky-950 underline decoration-sky-500 underline-offset-2 dark:text-sky-100'
  }
}

export function qeSpanCategoryLabel(category: string, isZh: boolean): string {
  const key = category.trim().toLowerCase()
  switch (key) {
    case 'omission':
      return isZh ? '漏译' : 'Omission'
    case 'mistranslation':
      return isZh ? '误译' : 'Mistranslation'
    case 'hallucination':
      return isZh ? '幻觉增译' : 'Hallucination'
    case 'terminology':
      return isZh ? '术语漂移' : 'Terminology'
    case 'untranslate':
      return isZh ? '未译残留' : 'Untranslated'
    case 'fluency':
      return isZh ? '流畅度/重复' : 'Fluency'
    default:
      return isZh ? '语义偏差' : 'Accuracy'
  }
}

export function sliceHighlightedSegments(
  text: string,
  spans: ReadonlyArray<QeErrorSpan> | undefined
): HighlightedSegment[] {
  if (!text) return []
  if (!spans || spans.length === 0) return [{ text }]

  const valid = spans
    .map((sp) => ({
      span: sp,
      start: Math.max(0, Math.min(text.length, Math.trunc(sp.start))),
      end: Math.max(0, Math.min(text.length, Math.trunc(sp.end))),
    }))
    .filter((item) => item.end > item.start)
    .sort((a, b) => a.start - b.start || b.end - a.end)

  if (valid.length === 0) return [{ text }]

  const segments: HighlightedSegment[] = []
  let cursor = 0
  for (const item of valid) {
    if (item.start < cursor) continue
    if (item.start > cursor) {
      segments.push({ text: text.slice(cursor, item.start) })
    }
    segments.push({ text: text.slice(item.start, item.end), span: item.span })
    cursor = item.end
  }
  if (cursor < text.length) {
    segments.push({ text: text.slice(cursor) })
  }
  return segments
}

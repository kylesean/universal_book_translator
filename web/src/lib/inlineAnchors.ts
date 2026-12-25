/**
 * Helpers for UBT native PDF inline anchors (`<f1/>`, `<n1/>`, `<x1/>`),
 * BabelDOC rigid placeholders (`{v0}`, `{v1}`), and paired style spans
 * (`<b1>...</b1>`, `<i1>...</i1>`, `<c1>...</c1>`, etc.).
 */

const RIGID_ANCHOR_RE = /<([fnx])(\d+)\s*\/>/gi
const BABELDOC_RIGID_RE = /\{v(\d+)\}/gi
const PAIRED_TAG_RE = /<(\/?)([bicars])(\d+)>/gi
const BOLD_PAIR_RE = /<b(\d+)>([\s\S]*?)<\/b\1>/gi
const ITALIC_PAIR_RE = /<i(\d+)>([\s\S]*?)<\/i\1>/gi
const PLAIN_PAIR_RE = /<([cars])(\d+)>([\s\S]*?)<\/\1\2>/gi
const ANY_INLINE_ANCHOR_RE = /(?:<(?:[fnx]\d+\s*\/|\/?[bicars]\d+)>|\{v\d+\})/i

const ANCHOR_TOKEN_PREFIX = '⟦UBT_ANCHOR:'
const ANCHOR_TOKEN_SUFFIX = '⟧'
const ANCHOR_TOKEN_EXACT_RE = /^⟦UBT_ANCHOR:([fnxv])(\d+)⟧$/i

export interface InlineAnchorCheck {
  missingRigid: string[]
  unpairedTags: string[]
}

export function hasInlineAnchors(text: string): boolean {
  return ANY_INLINE_ANCHOR_RE.test(text)
}

/**
 * Compare rigid inline anchors in `source` against `target` and verify paired
 * style tags in `target` are balanced.
 */
export function checkInlineAnchors(source: string, target: string): InlineAnchorCheck {
  const sourceRigid: string[] = []
  const sourceCounts = new Map<string, number>()
  const record = (map: Map<string, number>, tag: string, orderList?: string[]) => {
    if (orderList && !map.has(tag)) orderList.push(tag)
    map.set(tag, (map.get(tag) ?? 0) + 1)
  }

  for (const match of source.matchAll(RIGID_ANCHOR_RE)) {
    record(sourceCounts, `<${match[1].toLowerCase()}${match[2]}/>`, sourceRigid)
  }
  for (const match of source.matchAll(BABELDOC_RIGID_RE)) {
    record(sourceCounts, `{v${match[1]}}`, sourceRigid)
  }

  const targetCounts = new Map<string, number>()
  for (const match of target.matchAll(RIGID_ANCHOR_RE)) {
    record(targetCounts, `<${match[1].toLowerCase()}${match[2]}/>`)
  }
  for (const match of target.matchAll(BABELDOC_RIGID_RE)) {
    record(targetCounts, `{v${match[1]}}`)
  }

  const missingRigid = sourceRigid.filter(
    (tag) => (targetCounts.get(tag) ?? 0) < (sourceCounts.get(tag) ?? 0),
  )

  const openCounts = new Map<string, number>()
  const closeCounts = new Map<string, number>()
  for (const match of target.matchAll(PAIRED_TAG_RE)) {
    const isClose = match[1] === '/'
    const key = `${match[2].toLowerCase()}${match[3]}`
    if (isClose) {
      closeCounts.set(key, (closeCounts.get(key) ?? 0) + 1)
    } else {
      openCounts.set(key, (openCounts.get(key) ?? 0) + 1)
    }
  }

  const unpairedTags: string[] = []
  const allPairedKeys = new Set([...openCounts.keys(), ...closeCounts.keys()])
  for (const key of allPairedKeys) {
    if ((openCounts.get(key) ?? 0) !== (closeCounts.get(key) ?? 0)) {
      unpairedTags.push(`<${key}>`)
    }
  }

  return { missingRigid, unpairedTags }
}

/**
 * Transform UBT & BabelDOC inline anchors into Markdown-safe tokens so `ReactMarkdown`
 * renders bold/italic styling cleanly and never silently drops `<f1/>` or `{v0}` tags.
 */
export function prepareInlineAnchorsForMarkdown(text: string): string {
  if (!hasInlineAnchors(text)) return text
  let out = text
  // Iteratively unwrap nested style tags (e.g. `<b1><i2>...</i2></b1>`).
  for (let pass = 0; pass < 4; pass++) {
    const next = out
      .replace(BOLD_PAIR_RE, '**$2**')
      .replace(ITALIC_PAIR_RE, '*$2*')
      .replace(PLAIN_PAIR_RE, '$3')
    if (next === out) break
    out = next
  }
  // Convert rigid anchors into inline code sentinels rendered as badges in RichText.
  out = out.replace(RIGID_ANCHOR_RE, (_full, kind: string, num: string) => {
    return `\`${ANCHOR_TOKEN_PREFIX}${kind.toLowerCase()}${num}${ANCHOR_TOKEN_SUFFIX}\``
  })
  out = out.replace(BABELDOC_RIGID_RE, (_full, num: string) => {
    return `\`${ANCHOR_TOKEN_PREFIX}v${num}${ANCHOR_TOKEN_SUFFIX}\``
  })
  return out
}

export function parseAnchorBadgeToken(
  raw: string,
): { kind: 'f' | 'n' | 'x' | 'v'; id: string; rawTag: string } | null {
  const m = ANCHOR_TOKEN_EXACT_RE.exec(raw.trim())
  if (!m) return null
  const kind = m[1].toLowerCase() as 'f' | 'n' | 'x' | 'v'
  const num = m[2]
  return {
    kind,
    id: `${kind}${num}`,
    rawTag: kind === 'v' ? `{v${num}}` : `<${kind}${num}/>`,
  }
}

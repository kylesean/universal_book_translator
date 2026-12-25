import { describe, expect, it } from 'bun:test'
import {
  ApiError,
  artifactDownloadUrl,
  sourcePageImageUrl,
  type ArtifactRecord,
  type JobEventFrame,
} from '@/api/client'
import {
  checkInlineAnchors,
  hasInlineAnchors,
  parseAnchorBadgeToken,
  prepareInlineAnchorsForMarkdown,
} from '@/lib/inlineAnchors'
import {
  classifyEventLevel,
  describeEvent,
  formatBlockStatusLabel,
  formatJobStatusLabel,
  statusBadgeTone,
} from '@/views/mission-control/eventHelpers'
import {
  artifactFilename,
  formatArtifactSize,
  formatLayoutLabel,
  isFacsimileLayout,
  isPreviewableArtifact,
  resolveDefaultExportLayout,
} from '@/views/quality-gate/artifactHelpers'
import {
  describePdfModeReason,
  formatFileSize,
  isPdfSourceName,
} from '@/views/wizard/wizardHelpers'
import { toneForStatus } from '@/views/doctor/status'
import {
  qeRiskBadgeTone,
  qeSpanCategoryLabel,
  sliceHighlightedSegments,
} from '@/views/review/qeHelpers'

describe('MissionControl eventHelpers', () => {
  it('renders plural work_unit_ids for work_claimed events in both languages', () => {
    const ev: JobEventFrame = {
      seq: 10,
      job_id: 'job_0123456789ab',
      kind: 'work_claimed',
      payload: {
        worker_id: 'llm-worker-0',
        work_unit_ids: ['job_0123456789ab_wu_0000', 'job_0123456789ab_wu_0001'],
      },
      created_at: '2026-12-21T00:00:00Z',
    }
    expect(describeEvent(ev, true)).toContain('job_0123456789ab_wu_0000, job_0123456789ab_wu_0001')
    expect(describeEvent(ev, false)).toBe(
      'Worker llm-worker-0 claimed job_0123456789ab_wu_0000, job_0123456789ab_wu_0001'
    )
    expect(classifyEventLevel(ev)).toBe('INFO')
  })

  it('describes tm_prefilled and classifies work_released as WARN', () => {
    const prefill: JobEventFrame = {
      seq: 2,
      job_id: 'job_0123456789ab',
      kind: 'tm_prefilled',
      payload: { blocks: 14 },
      created_at: '2026-12-21T00:00:00Z',
    }
    expect(describeEvent(prefill, true)).toContain('14')
    expect(describeEvent(prefill, false)).toContain('14')

    const recompile: JobEventFrame = {
      seq: 25,
      job_id: 'job_0123456789ab',
      kind: 'incremental_recompile_planned',
      payload: { stale_blocks: 3, work_units: 1 },
      created_at: '2026-12-25T00:00:00Z',
    }
    expect(classifyEventLevel(recompile)).toBe('INFO')
    expect(describeEvent(recompile, true)).toContain('3')
    expect(describeEvent(recompile, false)).toContain('3')

    const released: JobEventFrame = {
      seq: 3,
      job_id: 'job_0123456789ab',
      kind: 'work_released',
      payload: { work_unit_id: 'wu_0001', status: 'pending', error: 'timeout' },
      created_at: '2026-12-21T00:00:00Z',
    }
    expect(classifyEventLevel(released)).toBe('ERROR')
    expect(describeEvent(released, false)).toContain('wu_0001')

    const releasedNoErr: JobEventFrame = {
      seq: 4,
      job_id: 'job_0123456789ab',
      kind: 'work_released',
      payload: { work_unit_id: 'wu_0002', status: 'pending', error: '' },
      created_at: '2026-12-21T00:00:00Z',
    }
    expect(classifyEventLevel(releasedNoErr)).toBe('WARN')

    const created: JobEventFrame = {
      seq: 1,
      job_id: 'job_0123456789ab',
      kind: 'job_created',
      payload: { title: 'Switch Transformers', blocks: 42 },
      created_at: '2026-12-25T00:00:00Z',
    }
    expect(classifyEventLevel(created)).toBe('INFO')
    expect(describeEvent(created, true)).toContain('42')
    expect(describeEvent(created, false)).toContain('Switch Transformers')

    const cascadeOk: JobEventFrame = {
      seq: 26,
      job_id: 'job_0123456789ab',
      kind: 'cascade_escalated',
      payload: { strong_model: 'bonsai25-27b', candidates: 5, accepted: 4, failed: 0, avg_qe_after: 0.96 },
      created_at: '2026-12-25T00:00:00Z',
    }
    expect(classifyEventLevel(cascadeOk)).toBe('INFO')
    expect(describeEvent(cascadeOk, true)).toContain('bonsai25-27b')

    const cascadePartial: JobEventFrame = {
      ...cascadeOk,
      seq: 27,
      payload: { ...cascadeOk.payload, failed: 1 },
    }
    expect(classifyEventLevel(cascadePartial)).toBe('WARN')
  })

  it('describes book_memory_updated events in both languages and handles empty payloads', () => {
    const memEv: JobEventFrame = {
      seq: 5,
      job_id: 'job_0123456789ab',
      kind: 'book_memory_updated',
      payload: { source: 'llm', revision: 2, chapters: 4, entities: 18 },
      created_at: '2026-12-24T00:00:00Z',
    }
    expect(classifyEventLevel(memEv)).toBe('INFO')
    expect(describeEvent(memEv, true)).toBe('全书记忆已更新（llm · v2）：4 个章节，18 个实体')
    expect(describeEvent(memEv, false)).toBe(
      'Book memory updated (llm, v2): 4 chapter(s), 18 entity(ies)'
    )

    const emptyEv: JobEventFrame = {
      seq: 6,
      job_id: 'job_0123456789ab',
      kind: 'book_memory_updated',
      payload: {},
      created_at: '2026-12-24T00:00:00Z',
    }
    expect(describeEvent(emptyEv, true)).toContain('unknown · v0')
    expect(describeEvent(emptyEv, false)).toContain('unknown, v0')

    const malformedEv: JobEventFrame = {
      seq: 7,
      job_id: 'job_0123456789ab',
      kind: 'book_memory_updated',
      payload: {
        source: '   ',
        revision: 'bad',
        chapters: -3,
        entities: { unexpected: true },
      },
      created_at: '2026-12-24T00:00:00Z',
    }
    expect(describeEvent(malformedEv, true)).toBe('全书记忆已更新（unknown · v0）：0 个章节，0 个实体')
    expect(describeEvent(malformedEv, false)).toBe(
      'Book memory updated (unknown, v0): 0 chapter(s), 0 entity(ies)'
    )

    const trimmedEv: JobEventFrame = {
      seq: 8,
      job_id: 'job_0123456789ab',
      kind: 'book_memory_updated',
      payload: { source: ' agent ', revision: '3', chapters: 2.9, entities: '7' },
      created_at: '2026-12-24T00:00:00Z',
    }
    expect(describeEvent(trimmedEv, false)).toBe(
      'Book memory updated (agent, v3): 2 chapter(s), 7 entity(ies)'
    )
  })

  it('maps job statuses to distinct badge tones', () => {
    expect(statusBadgeTone('completed')).toContain('emerald')
    expect(statusBadgeTone('running')).toContain('blue')
    expect(statusBadgeTone('paused')).toContain('amber')
    expect(statusBadgeTone('verifying')).toContain('amber')
    expect(statusBadgeTone('failed')).toContain('destructive')
    expect(statusBadgeTone('planned')).toContain('secondary')
  })
})

describe('inlineAnchors', () => {
  it('detects missing rigid anchors (including BabelDOC {vN}) and unbalanced paired tags', () => {
    const src = 'See equation <f1/>, {v0}, and note <n2/> with <b1>bold</b1>.'
    expect(hasInlineAnchors(src)).toBe(true)
    expect(hasInlineAnchors('Formula {v2}')).toBe(true)
    expect(hasInlineAnchors('Plain text')).toBe(false)

    const ok = checkInlineAnchors(src, '见公式 <f1/>、{v0} 和注释 <n2/> 与 <b1>粗体</b1>。')
    expect(ok.missingRigid).toEqual([])
    expect(ok.unpairedTags).toEqual([])

    const broken = checkInlineAnchors(src, '见公式 <f1/> 与 <b1>未闭合')
    expect(broken.missingRigid).toEqual(['<n2/>', '{v0}'])
    expect(broken.unpairedTags).toEqual(['<b1>'])
  })

  it('prepares anchors for markdown and parses badge tokens', () => {
    const md = prepareInlineAnchorsForMarkdown('Formula <f3/>, {v0} and <b1><i2>hi</i2></b1>')
    expect(md).toContain('**')
    expect(md).toContain('⟦UBT_ANCHOR:f3⟧')
    expect(md).toContain('⟦UBT_ANCHOR:v0⟧')
    expect(parseAnchorBadgeToken('⟦UBT_ANCHOR:v0⟧')).toEqual({
      kind: 'v',
      id: 'v0',
      rawTag: '{v0}',
    })
    expect(parseAnchorBadgeToken('⟦UBT_ANCHOR:f3⟧')).toEqual({
      kind: 'f',
      id: 'f3',
      rawTag: '<f3/>',
    })
    expect(parseAnchorBadgeToken('not-a-token')).toBeNull()
  })
})

describe('artifact, wizard, doctor, and API URL helpers', () => {
  const sampleArt: ArtifactRecord = {
    artifact_id: 'art_1',
    job_id: 'job_0123456789ab',
    format: 'pdf',
    layout_variant: 'bilingual',
    path: '/data/jobs/job_0123456789ab/artifacts/paper_zh_bilingual.pdf',
    sha256: 'a'.repeat(64),
    size_bytes: 2 * 1024 * 1024,
    created_at: '2026-12-21T00:00:00Z',
  }

  it('handles artifact helpers accurately', () => {
    expect(isPreviewableArtifact(sampleArt)).toBe(true)
    expect(isPreviewableArtifact({ ...sampleArt, format: 'epub' })).toBe(false)
    expect(formatArtifactSize(512)).toBe('512 B')
    expect(formatArtifactSize(2048)).toBe('2.0 KB')
    expect(formatArtifactSize(sampleArt.size_bytes)).toBe('2.00 MB')
    expect(artifactFilename(sampleArt)).toBe('paper_zh_bilingual.pdf')
  })

  it('validates wizard helpers, doctor tones, and API URLs', () => {
    expect(formatFileSize(900)).toBe('900 B')
    expect(formatFileSize(1536)).toBe('2 KB')
    expect(formatFileSize(3 * 1024 * 1024)).toBe('3.0 MB')
    expect(isPdfSourceName('paper.PDF')).toBe(true)
    expect(isPdfSourceName('book.epub')).toBe(false)
    expect(describePdfModeReason('academic_multi_column', true)).toContain('原版保真')
    expect(describePdfModeReason('scanned_pdf', false)).toContain('Typst')
    expect(isFacsimileLayout('facsimile')).toBe(true)
    expect(isFacsimileLayout('facsimile-bilingual')).toBe(true)
    expect(isFacsimileLayout('single')).toBe(false)
    expect(formatLayoutLabel('facsimile-bilingual', true)).toContain('BabelDOC')
    expect(formatLayoutLabel('single', false)).toContain('Typst')
    expect(formatLayoutLabel('single', true, 'html')).toBe('单栏阅读')
    expect(formatLayoutLabel('single', true, 'html')).not.toContain('Typst')
    expect(formatJobStatusLabel('verifying', true)).toBe('待审校')
    expect(formatBlockStatusLabel('needs_review', true)).toBe('待审校')
    expect(resolveDefaultExportLayout('pdf', { pdf_render_mode: 'facsimile' }, true)).toBe(
      'facsimile'
    )
    expect(resolveDefaultExportLayout('pdf', { pdf_render_mode: 'facsimile' }, false)).toBe(
      'single'
    )
    expect(resolveDefaultExportLayout('epub', { pdf_render_mode: 'facsimile' }, true)).toBe(
      'single'
    )

    expect(toneForStatus('FAIL')).toBe('fail')
    expect(toneForStatus('WARN')).toBe('warn')
    expect(toneForStatus('SKIP')).toBe('skip')
    expect(toneForStatus('PASS')).toBe('ok')

    expect(artifactDownloadUrl('job_1', 'art_1')).toBe('/api/jobs/job_1/artifacts/art_1')
    expect(artifactDownloadUrl('job_1', 'art_1', { inline: true })).toBe(
      '/api/jobs/job_1/artifacts/art_1?inline=1'
    )
    expect(sourcePageImageUrl('job_1', 3, 120)).toBe('/api/jobs/job_1/pages/3/image?dpi=120')
    const err = new ApiError(409, 'Conflict')
    expect(err.status).toBe(409)
    expect(err.message).toBe('Conflict')
  })

  it('handles QE risk helpers, span slicing, and qe_scored SSE descriptions', () => {
    const qeEv: JobEventFrame = {
      seq: 9,
      job_id: 'job_0123456789ab',
      kind: 'qe_scored',
      payload: { backend: 'hybrid', scored_blocks: 20, high_risk_blocks: 3, avg_score: 0.91 },
      created_at: '2026-12-25T00:00:00Z',
    }
    expect(describeEvent(qeEv, true)).toContain('已评 20 块，高风险 3 块，均分 91')
    expect(describeEvent(qeEv, false)).toContain('QE scored 20 block(s) via hybrid')

    expect(qeRiskBadgeTone('critical')).toContain('destructive')
    expect(qeRiskBadgeTone('high')).toContain('amber')
    expect(qeRiskBadgeTone('low')).toContain('emerald')
    expect(qeSpanCategoryLabel('untranslate', true)).toBe('未译残留')
    expect(qeSpanCategoryLabel('terminology', false)).toBe('Terminology')

    const segments = sliceHighlightedSegments('Hello world test', [
      { start: 6, end: 11, text: 'world', category: 'mistranslation', severity: 'major', note: 'bad' },
      { start: 8, end: 12, text: 'overlap', category: 'fluency', severity: 'minor', note: 'ignored' },
    ])
    expect(segments.map((s) => s.text)).toEqual(['Hello ', 'world', ' test'])
    expect(segments[1]?.span?.category).toBe('mistranslation')
  })
})

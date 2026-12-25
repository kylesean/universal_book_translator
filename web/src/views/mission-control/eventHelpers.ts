import type { JobEventFrame, JobStatus } from '@/api/client'

export type LogLevel = 'ALL' | 'INFO' | 'WARN' | 'ERROR'

export function classifyEventLevel(ev: JobEventFrame): Exclude<LogLevel, 'ALL'> {
  const p = ev.payload
  if (ev.kind === 'cascade_escalated') {
    return safeNonNegCount(p.failed) > 0 ? 'WARN' : 'INFO'
  }
  if (ev.kind === 'work_released') {
    const err = typeof p.error === 'string' ? p.error.trim() : ''
    return err || String(p.status ?? '') === 'failed' ? 'ERROR' : 'WARN'
  }
  if (ev.kind === 'job_status') {
    const st = String(p.status ?? '')
    if (st === 'failed') return 'ERROR'
    if (st === 'cancelled' || st === 'paused') return 'WARN'
    return 'INFO'
  }
  if (ev.kind === 'work_completed') {
    const st = String(p.status ?? '')
    if (st === 'failed') return 'ERROR'
    if (st === 'needs_review') return 'WARN'
    return 'INFO'
  }
  if (ev.kind === 'block_updated') {
    return String(p.status ?? '') === 'needs_review' ? 'WARN' : 'INFO'
  }
  if (ev.kind === 'repair_finished') {
    return safeNonNegCount(p.remaining) > 0 ? 'WARN' : 'INFO'
  }
  if (ev.kind === 'qe_scored') {
    return safeNonNegCount(p.high_risk_blocks) > 0 ? 'WARN' : 'INFO'
  }
  const txt = `${ev.kind} ${JSON.stringify(p)}`.toLowerCase()
  if (txt.includes('critical')) return 'ERROR'
  if (txt.includes('needs_review') || txt.includes('warn')) return 'WARN'
  return 'INFO'
}

function safeNonNegCount(value: unknown): number {
  if (typeof value === 'number' && Number.isFinite(value)) return Math.max(0, Math.trunc(value))
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)
    if (Number.isFinite(parsed)) return Math.max(0, Math.trunc(parsed))
  }
  return 0
}

export function describeEvent(ev: JobEventFrame, isZh: boolean): string {
  const p = ev.payload
  if (ev.kind === 'job_created') {
    const title = typeof p.title === 'string' && p.title.trim() ? p.title.trim() : ev.job_id
    const blocks = safeNonNegCount(p.blocks)
    return isZh
      ? `任务已创建「${title}」：解析得到 ${blocks} 个文档块`
      : `Job created "${title}": parsed ${blocks} block(s)`
  }
  if (ev.kind === 'job_status') {
    const st = String(p.status ?? '')
    const detail = p.detail ? ` — ${String(p.detail)}` : ''
    return isZh ? `任务状态变更：${st}${detail}` : `Job status -> ${st}${detail}`
  }
  if (ev.kind === 'tm_prefilled') {
    return isZh
      ? `翻译记忆预填充：直接复用 ${String(p.blocks ?? 0)} 个已验证块`
      : `TM prefill reused ${String(p.blocks ?? 0)} verified block(s)`
  }
  if (ev.kind === 'book_memory_updated') {
    const rawSrc = typeof p.source === 'string' ? p.source.trim() : ''
    const src = rawSrc || 'unknown'
    const rev = safeNonNegCount(p.revision)
    const chapters = safeNonNegCount(p.chapters)
    const entities = safeNonNegCount(p.entities)
    return isZh
      ? `全书记忆已更新（${src} · v${rev}）：${chapters} 个章节，${entities} 个实体`
      : `Book memory updated (${src}, v${rev}): ${chapters} chapter(s), ${entities} entity(ies)`
  }
  if (ev.kind === 'incremental_recompile_planned') {
    const stale = safeNonNegCount(p.stale_blocks)
    const units = safeNonNegCount(p.work_units)
    return isZh
      ? `增量重编已规划：仅失效 ${stale} 个受影响块（${units} 个工作单元）`
      : `Incremental recompile planned: invalidated ${stale} stale block(s) across ${units} work unit(s)`
  }
  if (ev.kind === 'scope_expanded') {
    const added = Array.isArray(p.added_sections) ? p.added_sections.length : 0
    const units = safeNonNegCount(p.work_units)
    return isZh
      ? `翻译范围已展开：新增 ${added} 个章节（${units} 个工作单元）`
      : `Translation scope expanded: added ${added} section(s) (${units} work unit(s))`
  }
  if (ev.kind === 'cascade_escalated') {
    const model = typeof p.strong_model === 'string' && p.strong_model.trim() ? p.strong_model.trim() : 'strong'
    const accepted = safeNonNegCount(p.accepted)
    const candidates = safeNonNegCount(p.candidates)
    const afterNum = typeof p.avg_qe_after === 'number' && Number.isFinite(p.avg_qe_after) ? p.avg_qe_after : 0
    return isZh
      ? `强模型精修完成（${model}）：采纳 ${accepted}/${candidates} 块，QE 均分 ${(afterNum * 100).toFixed(1)}%`
      : `Cascade polish (${model}): accepted ${accepted}/${candidates} block(s), avg QE ${(afterNum * 100).toFixed(1)}%`
  }
  if (ev.kind === 'qe_scored') {
    const rawBackend = typeof p.backend === 'string' ? p.backend.trim() : ''
    const backend = rawBackend || 'heuristic'
    const scored = safeNonNegCount(p.scored_blocks)
    const highRisk = safeNonNegCount(p.high_risk_blocks)
    const avgNum = typeof p.avg_score === 'number' && Number.isFinite(p.avg_score) ? p.avg_score : 0
    const avgPct = Math.round(Math.max(0, Math.min(1, avgNum)) * 100)
    return isZh
      ? `QE 质量评估完成（${backend}）：已评 ${scored} 块，高风险 ${highRisk} 块，均分 ${avgPct}`
      : `QE scored ${scored} block(s) via ${backend}: ${highRisk} high-risk, avg ${avgPct}/100`
  }
  if (ev.kind === 'work_planned') {
    return isZh
      ? `规划完成：共 ${String(p.work_units ?? 0)} 个工作单元`
      : `Planned ${String(p.work_units ?? 0)} work unit(s)`
  }
  if (ev.kind === 'work_claimed') {
    const rawIds = Array.isArray(p.work_unit_ids)
      ? p.work_unit_ids.map((id) => String(id)).filter(Boolean)
      : []
    const unitLabel = rawIds.length > 0 ? rawIds.join(', ') : String(p.work_unit_id ?? '')
    return isZh
      ? `Worker「${String(p.worker_id ?? '')}」领取单元 ${unitLabel}`
      : `Worker ${String(p.worker_id ?? '')} claimed ${unitLabel}`
  }
  if (ev.kind === 'work_completed') {
    return isZh
      ? `完成单元 ${String(p.work_unit_id ?? '')}（${String(p.status ?? '')}）`
      : `Completed ${String(p.work_unit_id ?? '')} (${String(p.status ?? '')})`
  }
  if (ev.kind === 'work_released') {
    const err = p.error ? ` — ${String(p.error)}` : ''
    return isZh
      ? `释放异常单元 ${String(p.work_unit_id ?? '')}（${String(p.status ?? 'pending')}）${err}`
      : `Released ${String(p.work_unit_id ?? '')} (${String(p.status ?? 'pending')})${err}`
  }
  if (ev.kind === 'block_updated') {
    return isZh
      ? `块 ${String(p.block_id ?? '')} 已更新（${String(p.status ?? '')}）`
      : `Block ${String(p.block_id ?? '')} updated (${String(p.status ?? '')})`
  }
  if (ev.kind === 'repair_progress') {
    return isZh
      ? `单块修复进度 ${String(p.current ?? 0)}/${String(p.total ?? 0)} · ${String(p.block_id ?? '')}（${p.passed ? '已通过' : '仍需审校'}）`
      : `Repair ${String(p.current ?? 0)}/${String(p.total ?? 0)} · ${String(p.block_id ?? '')} (${p.passed ? 'passed' : 'needs review'})`
  }
  if (ev.kind === 'repair_finished') {
    return isZh
      ? `单块重译完成：共尝试 ${String(p.attempted ?? 0)} 块，已修复 ${String(p.fixed ?? 0)} 块，剩余 ${String(p.remaining ?? 0)} 块`
      : `Auto-repair finished: fixed ${String(p.fixed ?? 0)}/${String(p.attempted ?? 0)}, remaining ${String(p.remaining ?? 0)}`
  }
  if (ev.kind === 'artifact_exported') {
    return isZh
      ? `已编译成品：${String(p.format ?? '').toUpperCase()} (${String(p.layout ?? '')})`
      : `Exported ${String(p.format ?? '').toUpperCase()} (${String(p.layout ?? '')})`
  }
  return JSON.stringify(p)
}

export function formatJobStatusLabel(status: JobStatus, isZh: boolean): string {
  if (!isZh) return status
  switch (status) {
    case 'created':
      return '已创建'
    case 'planned':
      return '待运行'
    case 'running':
      return '运行中'
    case 'paused':
      return '已暂停'
    case 'verifying':
      return '待审校'
    case 'completed':
      return '已完成'
    case 'failed':
      return '失败'
    case 'cancelled':
      return '已取消'
    default:
      return status
  }
}

export function formatBlockStatusLabel(status: string, isZh: boolean): string {
  if (!isZh) return status.replace('_', ' ')
  switch (status) {
    case 'pending':
      return '待译'
    case 'translated':
      return '已译'
    case 'needs_review':
      return '待审校'
    case 'verified':
      return '已通过'
    case 'skipped':
      return '已跳过'
    default:
      return status
  }
}

export function statusBadgeTone(status: JobStatus): string {
  switch (status) {
    case 'completed':
      return 'border-emerald-600/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
    case 'running':
      return 'border-blue-600/25 bg-blue-500/10 text-blue-700 dark:text-blue-400'
    case 'paused':
      return 'border-amber-600/30 bg-amber-500/10 text-amber-800 dark:text-amber-300'
    case 'verifying':
      return 'border-amber-600/25 bg-amber-500/10 text-amber-700 dark:text-amber-400'
    case 'failed':
    case 'cancelled':
      return 'border-destructive/25 bg-destructive/10 text-destructive'
    default:
      return 'border-border bg-secondary text-foreground'
  }
}

export function formatCompactCount(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(Math.round(n))
}

export function formatEtaSeconds(seconds: number, isZh: boolean): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return isZh ? '<1秒' : '<1s'
  const rounded = Math.ceil(seconds)
  if (rounded < 60) return isZh ? `约 ${rounded} 秒` : `~${rounded}s`
  const mins = Math.floor(rounded / 60)
  const secs = rounded % 60
  if (mins < 60) return isZh ? `约 ${mins} 分 ${secs} 秒` : `~${mins}m ${secs}s`
  const hrs = Math.floor(mins / 60)
  const remMins = mins % 60
  return isZh ? `约 ${hrs} 小时 ${remMins} 分` : `~${hrs}h ${remMins}m`
}

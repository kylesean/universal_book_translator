import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowUpRight, ChevronDown, ChevronUp, Loader2, RefreshCw } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useToast } from '@/components/ui/useToast'
import type { IncrementalRecompilePlan } from '@/api/client'
import { useRecompileJob } from '@/queries/useUbtQueries'

interface StaleRecompileBannerProps {
  jobId: string
  stalePlan: IncrementalRecompilePlan | undefined
  isRunning: boolean
  isZh: boolean
  className?: string
}

export function StaleRecompileBanner({
  jobId,
  stalePlan,
  isRunning,
  isZh,
  className = '',
}: StaleRecompileBannerProps) {
  const toast = useToast()
  const recompileMutation = useRecompileJob(jobId)
  const [expanded, setExpanded] = useState(false)

  if (!stalePlan || stalePlan.stale_blocks <= 0) return null

  const reasons = Object.entries(stalePlan.reasons ?? {})
  const samples = stalePlan.samples ?? []

  return (
    <div
      className={`rounded-lg border border-indigo-500/35 bg-indigo-500/10 px-3.5 py-2.5 text-xs ${className}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 text-indigo-950 dark:text-indigo-200">
          <span className="font-semibold">
            {isZh
              ? `内容寻址增量检测：${stalePlan.stale_blocks} 个块已过期`
              : `Incremental diff: ${stalePlan.stale_blocks} stale block(s)`}
          </span>
          <span className="ml-1.5 text-muted-foreground">
            {isZh
              ? `（将直接复用 ${stalePlan.unchanged_blocks}/${stalePlan.total_translatable} 个未受影响块，零浪费）`
              : `(reuses ${stalePlan.unchanged_blocks}/${stalePlan.total_translatable} unchanged blocks)`}
          </span>
          {reasons.length > 0 ? (
            <span className="ml-2 inline-flex flex-wrap gap-1">
              {reasons.map(([k, count]) => (
                <Badge key={k} variant="outline" className="h-4 px-1.5 font-mono text-[10px]">
                  {k}: {count}
                </Badge>
              ))}
            </span>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {samples.length > 0 ? (
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className="h-7 px-2 text-xs text-indigo-900 dark:text-indigo-200"
              onClick={() => setExpanded((v) => !v)}
            >
              {expanded ? (
                <ChevronUp className="size-3.5" />
              ) : (
                <ChevronDown className="size-3.5" />
              )}
              {isZh ? '受影响块' : 'Preview'} ({samples.length})
            </Button>
          ) : null}
          <Button
            size="sm"
            className="h-7 text-xs"
            disabled={recompileMutation.isPending || isRunning}
            onClick={() =>
              recompileMutation.mutate(
                { execute: true },
                {
                  onSuccess: (plan) =>
                    toast.push(
                      isZh
                        ? `已启动增量重编译：仅重译 ${plan.stale_blocks} 块（${plan.scheduled_work_units ?? 0} 个工作单元）`
                        : `Incremental recompile started: ${plan.stale_blocks} block(s) in ${plan.scheduled_work_units ?? 0} work unit(s)`,
                      'success'
                    ),
                  onError: (err) => toast.push(err.message, 'error'),
                }
              )
            }
          >
            {recompileMutation.isPending ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <RefreshCw className="size-3.5" />
            )}
            {isZh
              ? `一键增量重译 (${stalePlan.stale_blocks})`
              : `Incremental Recompile (${stalePlan.stale_blocks})`}
          </Button>
        </div>
      </div>

      {expanded && samples.length > 0 ? (
        <div className="mt-2.5 max-h-48 space-y-1.5 overflow-y-auto border-t border-indigo-500/20 pt-2">
          {samples.map((s) => (
            <div
              key={s.block_id}
              className="flex flex-wrap items-center justify-between gap-2 rounded bg-background/70 px-2.5 py-1.5 text-[11px]"
            >
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-mono font-semibold text-foreground">{s.block_id}</span>
                <Badge variant="secondary" className="h-4 px-1.5 font-mono text-[10px]">
                  {s.reason}
                </Badge>
                {(s.matched_terms ?? []).slice(0, 4).map((term) => (
                  <Badge key={term} variant="outline" className="h-4 px-1.5 font-mono text-[10px]">
                    {term}
                  </Badge>
                ))}
              </div>
              <Link
                to={`/jobs/${encodeURIComponent(jobId)}/review`}
                className="inline-flex items-center gap-0.5 text-[11px] text-primary hover:underline"
              >
                {isZh ? '去审校' : 'Review'}
                <ArrowUpRight className="size-3" />
              </Link>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  )
}

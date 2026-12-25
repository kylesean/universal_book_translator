import { useEffect, useState } from 'react'
import { AlertTriangle, LoaderCircle, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

interface PdfBlobFrameProps {
  src: string
  title: string
  className?: string
  loadingLabel?: string
  errorLabel?: string
  retryLabel?: string
}

interface FetchState {
  key: string
  blobUrl: string | null
  errorMsg: string | null
}

/**
 * Fetches a same-origin PDF via `fetch(..., { credentials: 'same-origin' })` and
 * mounts it as a `blob:` URL inside an `<iframe>` so Chrome's built-in PDFium
 * viewer renders reliably with real loading/error states (never a silent white frame).
 */
export function PdfBlobFrame({
  src,
  title,
  className,
  loadingLabel = 'Loading PDF…',
  errorLabel = 'Failed to load PDF preview.',
  retryLabel = 'Retry',
}: PdfBlobFrameProps) {
  const [attempt, setAttempt] = useState(0)
  const requestKey = `${src}::${attempt}`
  const [state, setState] = useState<FetchState>({
    key: '',
    blobUrl: null,
    errorMsg: null,
  })

  useEffect(() => {
    const controller = new AbortController()
    let createdUrl: string | null = null

    fetch(src, { credentials: 'same-origin', signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) {
          let detail = `${res.status} ${res.statusText}`
          try {
            const j = (await res.json()) as { detail?: string }
            if (j.detail) detail = j.detail
          } catch {
            // keep status text
          }
          throw new Error(detail)
        }
        const blob = await res.blob()
        const typedBlob =
          blob.type === 'application/pdf' ? blob : new Blob([blob], { type: 'application/pdf' })
        createdUrl = URL.createObjectURL(typedBlob)
        setState({ key: requestKey, blobUrl: createdUrl, errorMsg: null })
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setState({
          key: requestKey,
          blobUrl: null,
          errorMsg: err instanceof Error ? err.message : errorLabel,
        })
      })

    return () => {
      controller.abort()
      if (createdUrl) URL.revokeObjectURL(createdUrl)
    }
  }, [src, requestKey, errorLabel])

  const isCurrent = state.key === requestKey
  const errorMsg = isCurrent ? state.errorMsg : null
  const blobUrl = isCurrent ? state.blobUrl : null

  if (errorMsg) {
    return (
      <div
        className={cn(
          'flex h-full min-h-[320px] w-full flex-col items-center justify-center gap-3 rounded-lg border border-border bg-card p-6 text-center text-xs text-muted-foreground',
          className
        )}
      >
        <AlertTriangle className="size-5 text-amber-600" />
        <p className="max-w-xs break-words text-foreground">{errorMsg}</p>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="h-7 text-xs"
          onClick={() => setAttempt((a) => a + 1)}
        >
          <RefreshCw className="size-3.5" />
          {retryLabel}
        </Button>
      </div>
    )
  }

  return (
    <div className={cn('relative h-full w-full bg-white', className)}>
      {!blobUrl ? (
        <div className="absolute inset-0 flex items-center justify-center gap-2 text-xs text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin" />
          <span>{loadingLabel}</span>
        </div>
      ) : (
        <iframe src={blobUrl} title={title} className="size-full border-0" />
      )}
    </div>
  )
}

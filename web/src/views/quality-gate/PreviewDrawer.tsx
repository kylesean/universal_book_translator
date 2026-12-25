import { useState } from 'react'
import { AlertTriangle, Download, LoaderCircle, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import {
  artifactDownloadUrl,
  triggerBrowserDownload,
  type ArtifactRecord,
} from '@/api/client'
import { useI18n } from '@/i18n/useI18n'
import { PdfBlobFrame } from '@/components/content/PdfBlobFrame'
import {
  artifactFilename,
  formatArtifactSize,
  formatLayoutLabel,
  isPreviewableArtifact,
} from './artifactHelpers'

export function PreviewDrawer({
  jobId,
  item,
  onClose,
}: {
  jobId: string
  item: ArtifactRecord
  onClose: () => void
}) {
  const { t, language } = useI18n()
  const isZh = language.startsWith('zh')
  const [loaded, setLoaded] = useState(false)
  const [failed, setFailed] = useState(false)
  const filename = artifactFilename(item)
  const title = `${item.format.toUpperCase()} · ${formatLayoutLabel(item.layout_variant, isZh, item.format)}`

  const download = () =>
    triggerBrowserDownload(artifactDownloadUrl(jobId, item.artifact_id), filename)

  if (!isPreviewableArtifact(item)) return null

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        showCloseButton={false}
        className="flex h-[min(90vh,960px)] max-w-6xl flex-col gap-0 overflow-hidden p-0"
      >
        <DialogHeader className="flex-row items-center justify-between gap-4 space-y-0 border-b border-border/70 px-4 py-3 sm:px-5">
          <div className="min-w-0">
            <DialogTitle className="truncate text-sm">{title}</DialogTitle>
            <DialogDescription className="truncate font-mono text-xs">
              {filename} · {formatArtifactSize(item.size_bytes)}
            </DialogDescription>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <Button variant="ghost" size="sm" onClick={download}>
              <Download />
              {t.quality.downloadAction}
            </Button>
            <DialogClose asChild>
              <Button
                variant="ghost"
                size="icon"
                className="size-8"
                aria-label={t.quality.previewClose}
              >
                <X />
              </Button>
            </DialogClose>
          </div>
        </DialogHeader>

        <div className="relative min-h-0 flex-1 bg-white">
          {item.format.toLowerCase() === 'pdf' ? (
            <PdfBlobFrame
              src={artifactDownloadUrl(jobId, item.artifact_id, { inline: true })}
              title={title}
              loadingLabel={t.quality.previewLoading}
              errorLabel={t.quality.previewDownloadInstead}
              className="size-full"
            />
          ) : failed ? (
            <div className="flex h-full flex-col items-center justify-center gap-3 p-8 text-center">
              <AlertTriangle className="size-6 text-amber-600" />
              <p className="max-w-sm text-sm text-muted-foreground">
                {t.quality.previewDownloadInstead}
              </p>
              <Button variant="secondary" size="sm" onClick={download}>
                <Download />
                {t.quality.downloadAction}
              </Button>
            </div>
          ) : (
            <>
              {!loaded ? (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center gap-2 text-sm text-muted-foreground">
                  <LoaderCircle className="size-4 animate-spin" />
                  {t.quality.previewLoading}
                </div>
              ) : null}
              <iframe
                src={artifactDownloadUrl(jobId, item.artifact_id, { inline: true })}
                title={title}
                sandbox={item.format.toLowerCase() === 'html' ? '' : undefined}
                className="relative z-10 size-full border-0"
                onLoad={() => setLoaded(true)}
                onError={() => {
                  setLoaded(true)
                  setFailed(true)
                }}
              />
            </>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}

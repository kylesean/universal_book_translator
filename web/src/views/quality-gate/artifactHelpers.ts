import type { ArtifactRecord, LayoutVariant } from '@/api/client'

export function isPreviewableArtifact(art: ArtifactRecord): boolean {
  const fmt = art.format.toLowerCase()
  return fmt === 'pdf' || fmt === 'html'
}

export function formatArtifactSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function artifactFilename(art: ArtifactRecord): string {
  const parts = art.path.split(/[\\/]/)
  return parts[parts.length - 1] || `${art.artifact_id}.${art.format}`
}

export function isFacsimileLayout(layout: string): boolean {
  return layout === 'facsimile' || layout === 'facsimile-bilingual'
}

export function formatLayoutLabel(layout: string, isZh: boolean, format = 'pdf'): string {
  const isPdf = format.toLowerCase() === 'pdf'
  switch (layout) {
    case 'facsimile':
      return isZh ? '原版保真 (BabelDOC)' : 'Facsimile Overlay (BabelDOC)'
    case 'facsimile-bilingual':
      return isZh ? '原版双语对照 (BabelDOC)' : 'Facsimile Bilingual (BabelDOC)'
    case 'two-col':
      return isPdf
        ? isZh
          ? '学术双栏 (Typst)'
          : 'Two-Column (Typst)'
        : isZh
          ? '双栏布局'
          : 'Two-Column'
    case 'bilingual':
      return isPdf
        ? isZh
          ? '双语对照 (Typst)'
          : 'Bilingual (Typst)'
        : isZh
          ? '双语对照'
          : 'Bilingual'
    case 'single':
      return isPdf
        ? isZh
          ? '单栏出版 (Typst)'
          : 'Single Column (Typst)'
        : isZh
          ? '单栏阅读'
          : 'Single Column'
    default:
      return layout
  }
}

export function resolveDefaultExportLayout(
  sourceFormat: string,
  jobConfig: Record<string, unknown> | undefined,
  facsimileAvailable: boolean
): LayoutVariant {
  const preferred = jobConfig?.pdf_render_mode
  if (sourceFormat.toLowerCase() === 'pdf' && preferred === 'facsimile' && facsimileAvailable) {
    return 'facsimile'
  }
  return 'single'
}

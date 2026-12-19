import type { ArtifactRecord } from '@/api/client'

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

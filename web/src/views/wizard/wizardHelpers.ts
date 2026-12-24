export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function isPdfSourceName(name: string): boolean {
  return name.trim().toLowerCase().endsWith('.pdf')
}

export function describePdfModeReason(reason: string | undefined, isZh: boolean): string {
  switch (reason) {
    case 'academic_multi_column':
      return isZh
        ? '检测到多栏数字排版（如学术论文），推荐原版保真覆写'
        : 'Multi-column digital PDF detected — original layout preservation recommended'
    case 'visual_rich_pdf':
      return isZh
        ? '检测到丰富图表/插图数字 PDF，推荐原版保真覆写'
        : 'Visual/chart-rich digital PDF detected — original layout preservation recommended'
    case 'scanned_pdf':
      return isZh
        ? '检测到扫描件（低文本层），推荐 Vision OCR + Typst 出版重排'
        : 'Scanned PDF detected — Vision OCR + Typst publication reflow recommended'
    case 'non_pdf_source':
      return isZh
        ? '非 PDF 源格式，使用 Typst 出版重排'
        : 'Non-PDF source format — Typst publication reflow applies'
    case 'encrypted_pdf':
      return isZh
        ? '加密 PDF，请输入密码后重新预检'
        : 'Encrypted PDF — enter password to re-assess'
    default:
      return isZh
        ? '纯文本长书结构，推荐 Typst 出版级流式重排'
        : 'Long-form prose structure — Typst publication reflow recommended'
  }
}

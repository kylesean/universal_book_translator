import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, type Page } from '@playwright/test'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
export const REPO_ROOT = path.resolve(__dirname, '..', '..')

export interface StrictErrorGuard {
  pageErrors: string[]
  consoleErrors: string[]
  httpErrors: string[]
  assertClean: () => void
}

/**
 * Attach strict runtime JS, console.error, and unexpected HTTP >=400 guards to a Playwright page.
 */
export function attachStrictErrorGuards(
  page: Page,
  options?: { allowHttpError?: (url: string, status: number) => boolean }
): StrictErrorGuard {
  const pageErrors: string[] = []
  const consoleErrors: string[] = []
  const httpErrors: string[] = []

  page.on('pageerror', (err) => {
    pageErrors.push(`${err.name}: ${err.message}`)
  })
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      const text = msg.text()
      if (options?.allowHttpError && text.includes('status of 404')) return
      consoleErrors.push(text)
    }
  })
  page.on('response', (resp) => {
    const status = resp.status()
    const url = resp.url()
    if (status >= 400) {
      if (options?.allowHttpError?.(url, status)) return
      httpErrors.push(`${status} ${resp.request().method()} ${url}`)
    }
  })

  return {
    pageErrors,
    consoleErrors,
    httpErrors,
    assertClean: () => {
      expect(pageErrors, `Uncaught page errors:\n${pageErrors.join('\n')}`).toEqual([])
      expect(consoleErrors, `Console errors:\n${consoleErrors.join('\n')}`).toEqual([])
      expect(httpErrors, `Unexpected HTTP >=400 errors:\n${httpErrors.join('\n')}`).toEqual([])
    },
  }
}

export function createTempFixtureDir(prefix = 'ubt-e2e-fixtures-'): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

export function writeFourChapterMarkdown(dir: string): string {
  const filePath = path.join(dir, 'four_chapters.md')
  fs.writeFileSync(
    filePath,
    [
      '# Chapter One: Compilers',
      '',
      'Switch Transformer routes every token dynamically through sparse experts.',
      '',
      'Deterministic gates verify structural fidelity on every block.',
      '',
      '# Chapter Two: Memory',
      '',
      'Book Memory preserves terminology consistency across long chapters.',
      '',
      'Switch Transformer reduces training latency while preserving quality.',
      '',
      '# Chapter Three: Review',
      '',
      'Editors inspect high-risk segments with side-by-side page evidence.',
      '',
      '# Chapter Four: Delivery',
      '',
      'Typst compiles publication-grade single, two-column, and bilingual books.',
      '',
    ].join('\n'),
    'utf-8'
  )
  return filePath
}

export function writeTwoPagePdf(dir: string): string {
  const pdfPath = path.join(dir, 'two_page_paper.pdf')
  const pyCode = `
import pymupdf, sys
doc = pymupdf.open()
p1 = doc.new_page()
p1.insert_text((72, 90), "1. Introduction", fontsize=16)
p1.insert_text((72, 130), "Alpha compilers translate structured books with formula $E = mc^2$ cleanly.", fontsize=11)
p1.insert_text((72, 170), "Second paragraph on page one verifying anchor integrity.", fontsize=11)
p2 = doc.new_page()
p2.insert_text((72, 90), "2. Architecture", fontsize=16)
p2.insert_text((72, 130), "Beta typography aligns paragraphs with anchor {v0} cleanly on page two.", fontsize=11)
doc.save(sys.argv[1])
doc.close()
`
  execFileSync('uv', ['run', 'python', '-c', pyCode, pdfPath], {
    cwd: REPO_ROOT,
    stdio: 'pipe',
  })
  return pdfPath
}

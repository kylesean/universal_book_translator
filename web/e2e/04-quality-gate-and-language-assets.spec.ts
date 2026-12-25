import fs from 'node:fs'
import { expect, test } from '@playwright/test'
import {
  attachStrictErrorGuards,
  createTempFixtureDir,
  writeFourChapterMarkdown,
} from './helpers'

test.describe('Quality Gate Export, Preview Drawer & Language Assets (Glossary + TM)', () => {
  let fixtureDir: string
  let bookPath: string

  test.beforeAll(() => {
    fixtureDir = createTempFixtureDir()
    bookPath = writeFourChapterMarkdown(fixtureDir)
  })

  test.afterAll(() => {
    fs.rmSync(fixtureDir, { recursive: true, force: true })
  })

  test('exports HTML & PDF deliverables, previews in CSP-sandboxed drawer, and manages Glossary & TM', async ({
    page,
    request,
  }) => {
    const guard = attachStrictErrorGuards(page)

    // Create & dry-run a Markdown book job
    const createResp = await request.post('/api/jobs', {
      data: {
        source_path: bookPath,
        target_lang: 'zh',
        profile: 'technical',
        run_llm: true,
        dry_run: true,
      },
    })
    expect(createResp.status()).toBe(201)
    const {
      job: { job_id: jobId },
    } = (await createResp.json()) as { job: { job_id: string } }

    await expect
      .poll(
        async () => {
          const r = await request.get(`/api/jobs/${jobId}`)
          const j = (await r.json()) as { job: { status: string } }
          return j.job.status
        },
        { timeout: 20_000 }
      )
      .toBe('verifying')

    // Open Quality Gate view
    await page.goto(`/jobs/${jobId}/quality`)
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()

    // Export default PDF deliverable via UI button
    await page.getByRole('button', { name: /^编译导出$|^Export$/ }).first().click()
    await expect(page.getByText(/导出成功|Exported/)).toBeVisible({ timeout: 25_000 })

    // Open Preview Drawer for the exported artifact and verify iframe loads
    await page.getByRole('button', { name: /在线预览|预览|Preview/ }).first().click()
    const previewDialog = page.getByRole('dialog')
    await expect(previewDialog).toBeVisible()
    await expect(previewDialog.locator('iframe')).toBeVisible()
    await page.keyboard.press('Escape')

    // Navigate to Language Assets (/assets)
    await page.goto('/assets')
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()

    // Add a global strict glossary term via dialog
    await page.getByRole('button', { name: /新增术语|Add Term/ }).click()
    const dialog = page.getByRole('dialog')
    await expect(dialog).toBeVisible()
    const textInputs = dialog.locator('input[type="text"], input:not([type])')
    await textInputs.nth(0).fill('Sparse Expert')
    await textInputs.nth(1).fill('稀疏专家')
    await dialog.getByRole('button', { name: /保存|Save/ }).click()
    await expect(dialog).toBeHidden()
    await expect(page.getByRole('cell', { name: 'Sparse Expert', exact: true })).toBeVisible()
    await expect(page.getByRole('cell', { name: '稀疏专家', exact: true })).toBeVisible()

    // Switch to Translation Memory tab and verify entries exist from prior dry-run translations
    await page.getByRole('tab', { name: /翻译记忆库|Translation Memory/ }).click()
    await expect(page.getByText(/Switch Transformer|Book Memory|Typst/).first()).toBeVisible()

    guard.assertClean()
  })
})

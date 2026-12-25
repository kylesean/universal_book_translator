import fs from 'node:fs'
import { expect, test } from '@playwright/test'
import { attachStrictErrorGuards, createTempFixtureDir, writeTwoPagePdf } from './helpers'

test.describe('PDF Review Workbench: Page Sync, Live Single-Page PDF Preview, Anchor Assist & QE', () => {
  let fixtureDir: string
  let pdfPath: string

  test.beforeAll(() => {
    fixtureDir = createTempFixtureDir()
    pdfPath = writeTwoPagePdf(fixtureDir)
  })

  test.afterAll(() => {
    fs.rmSync(fixtureDir, { recursive: true, force: true })
  })

  test('syncs source PDF PNG, compiles live single-page translated PDF, edits & saves block, and runs QE sort', async ({
    page,
    request,
  }) => {
    const guard = attachStrictErrorGuards(page)

    // Create & dry-run a real 2-page PDF job via API (exercises fast parser + real PDF pages)
    const createResp = await request.post('/api/jobs', {
      data: {
        source_path: pdfPath,
        target_lang: 'zh',
        profile: 'academic',
        pdf_parser: 'fast',
        pdf_render_mode: 'reflow',
        run_llm: true,
        dry_run: true,
      },
    })
    expect(createResp.status()).toBe(201)
    const created = (await createResp.json()) as { job: { job_id: string } }
    const jobId = created.job.job_id

    // Wait for dry-run worker to finish translating all blocks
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

    // Open Review Workbench directly
    await page.goto(`/jobs/${jobId}/review`)
    await expect(page.getByText(/译文审校|Review Workbench/).first()).toBeVisible()

    // Vision OCR providers must NEVER leak into the text refine model dropdown
    const refineSelect = page.getByLabel(/选择精修模型|Refine provider/)
    if ((await refineSelect.count()) > 0) {
      await refineSelect.click()
      await expect(page.getByRole('option', { name: /xiaomi-ocr-0/ })).toHaveCount(0)
      await page.keyboard.press('Escape')
    }

    // Right PDF pane must display p.1 source PNG with valid loaded image dimensions
    const sourceImg = page.locator('img[alt*="Source PDF page"]')
    await expect(sourceImg).toBeVisible()
    await expect
      .poll(async () => sourceImg.evaluate((el: HTMLImageElement) => el.naturalWidth))
      .toBeGreaterThan(100)

    // Click a block from page 2 -> right pane auto-flips to p.2
    await page.getByRole('button', { name: /p\.2/ }).first().click()
    await expect(page.locator('img[alt="Source PDF page 2"]')).toBeVisible()

    // Toggle to Live Single-Page Translated PDF -> verifies real /pages/2/preview-pdf 200 application/pdf!
    const pdfResponsePromise = page.waitForResponse(
      (resp) => resp.url().includes(`/api/jobs/${jobId}/pages/2/preview-pdf`) && resp.status() === 200
    )
    await page.getByRole('button', { name: /本页译文 PDF|Live PDF/ }).click()
    const pdfResp = await pdfResponsePromise
    expect(pdfResp.headers()['content-type']).toContain('application/pdf')
    await expect(page.locator('iframe[title*="Live translated PDF preview page 2"]')).toBeVisible()

    // Select the page-2 paragraph containing `{v0}` to verify AnchorIntegrityNotice + 1-click `+ {v0}` re-insertion
    await page.getByRole('button', { name: /\{v0\}/ }).first().click()
    const editor = page.locator('textarea').first()
    await expect(editor).toBeVisible()
    const originalDraft = await editor.inputValue()
    // Strip `{v0}` -> notice appears with 1-click `{v0}` re-insertion button
    await editor.fill(originalDraft.replace('{v0}', '').trim())
    const insertTagBtn = page.getByRole('button', { name: '{v0}', exact: true })
    await expect(insertTagBtn).toBeVisible()
    await insertTagBtn.click()
    await expect(insertTagBtn).toBeHidden()

    // Append manual edit and save with Ctrl+S
    const restoredDraft = await editor.inputValue()
    await editor.fill(`${restoredDraft}（人工审校已确认）`)
    await page.keyboard.press('Control+s')
    await expect(page.getByText(/已保存并重验|Saved & re-verified/)).toBeVisible()

    // Switch back to Source PNG and test QE risk sort + Reading Flow toggle
    await page.getByRole('button', { name: /原页 PNG|Source/ }).click()
    await expect(page.locator('img[alt="Source PDF page 2"]')).toBeVisible()

    await page.getByRole('button', { name: /风险排序|Sort by risk|风险/ }).first().click()
    await page.getByRole('button', { name: /阅读流|Reading Flow/ }).click()
    await expect(page.getByText('人工审校已确认')).toBeVisible()

    guard.assertClean()
  })
})

import fs from 'node:fs'
import { expect, test } from '@playwright/test'
import {
  attachStrictErrorGuards,
  createTempFixtureDir,
  writeFourChapterMarkdown,
} from './helpers'

test.describe('Chapter-Scoped Trial, Mission Control, Book Memory, Stale Recompile & Pause/Resume', () => {
  let fixtureDir: string
  let bookPath: string

  test.beforeAll(() => {
    fixtureDir = createTempFixtureDir()
    bookPath = writeFourChapterMarkdown(fixtureDir)
  })

  test.afterAll(() => {
    fs.rmSync(fixtureDir, { recursive: true, force: true })
  })

  test('uploads 4-chapter Markdown, runs 2-chapter trial, edits Book Memory -> triggers Stale Banner, pauses/resumes, and expands remaining chapters', async ({
    page,
    request,
  }) => {
    const guard = attachStrictErrorGuards(page)

    await page.goto('/wizard')
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()

    // Upload 4-chapter Markdown file and wait for real /api/jobs/assess preflight
    await page.locator('input[type="file"]').first().setInputFiles(bookPath)
    await expect(page.getByText(/章节试译范围|Chapter Scope/)).toBeVisible()

    // Select Trial First 2 Chapters
    await page.getByRole('button', { name: /仅试译前 2 章|Trial First 2/ }).click()

    // Enable Dry-run rehearsal toggle (2nd switch in Execution Mode)
    const switches = page.getByRole('switch')
    await switches.nth(1).click()

    // Submit and wait for redirect to Mission Control (/jobs/job_...)
    await page.getByRole('button', { name: /开始|创建|Create|Start|Submit/ }).last().click()
    await expect(page).toHaveURL(/\/jobs\/job_[0-9a-f]{12}$/)

    const jobId = page.url().split('/jobs/')[1]
    expect(jobId).toMatch(/^job_[0-9a-f]{12}$/)

    // Wait for trial chapters (1 & 2) to finish translating via real SSE -> verifying
    await expect(page.getByText(/章节试译模式|Chapter Trial Scope/)).toBeVisible()
    await expect(page.getByText(/verifying|待审校/).first()).toBeVisible({ timeout: 20_000 })
    // Trial scope must NOT falsely label unscheduled chapters as "一键重译告警块"
    await expect(page.getByRole('button', { name: /一键重译告警块|Auto-repair/ })).toBeHidden()

    // Open Book Memory tab, add a locked entity -> verify StaleRecompileBanner appears!
    await page.getByRole('tab', { name: /全书记忆|Book Memory/ }).click()
    await expect(page.getByText(/全书实体账本|Entity Ledger/)).toBeVisible()

    await page.getByPlaceholder(/原文实体|Source entity/).fill('Switch Transformer')
    await page.getByPlaceholder(/锁定译名|Locked target/).fill('开关变换器')
    await page.getByRole('button', { name: /添加锁定实体|Add Locked Entity/ }).click()
    await expect(page.getByRole('button', { name: /Switch Transformer.*开关变换器/ })).toBeVisible()

    // StaleRecompileBanner must surface automatically for blocks mentioning Switch Transformer
    await expect(page.getByText(/内容寻址增量检测|stale block/i)).toBeVisible({ timeout: 15_000 })
    await expect(page.getByRole('button', { name: /一键增量重译|Recompile Stale/ })).toBeVisible()

    // Test Pause & Resume UI checkpoint banner via real /pause endpoint + Resume button
    const pauseResp = await request.post(`/api/jobs/${jobId}/pause`)
    expect(pauseResp.status()).toBe(200)
    await page.reload()
    await expect(page.getByText(/任务已暂停|Job paused/)).toBeVisible()
    await expect(page.getByRole('button', { name: /从断点继续|Resume/ }).first()).toBeVisible()

    // Expand remaining 2 chapters via real API dry_run (zero rework on chapters 1-2) and verify UI updates
    const expResp = await request.post(`/api/jobs/${jobId}/expand-scope`, {
      data: { execute: true, dry_run: true },
    })
    expect(expResp.status()).toBe(200)
    const expJson = (await expResp.json()) as {
      added_sections: string[]
      remaining_section_count: number
    }
    expect(expJson.added_sections.length).toBe(2)
    expect(expJson.remaining_section_count).toBe(0)

    await page.reload()
    await expect(page.getByText(/章节试译模式|Chapter Trial Scope/)).toBeHidden({ timeout: 20_000 })
    await expect(page.getByText(/verifying|待审校/).first()).toBeVisible({ timeout: 20_000 })

    guard.assertClean()
  })
})

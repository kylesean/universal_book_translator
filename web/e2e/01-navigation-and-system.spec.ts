import { expect, test } from '@playwright/test'
import { attachStrictErrorGuards } from './helpers'

test.describe('Navigation, SPA Serving & 3-Role System Settings', () => {
  test('serves compiled console at /, rejects unknown traversal paths with 404, and toggles UI controls', async ({
    page,
    request,
  }) => {
    const guard = attachStrictErrorGuards(page)

    // Unknown / traversal paths must return 404 (never silently serve index.html)
    const traversalResp = await request.get('/etc/passwd')
    expect(traversalResp.status()).toBe(404)

    await page.goto('/')
    await expect(page).toHaveURL(/\/wizard$/)
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()

    // Open Command Palette via Ctrl+K and close with Escape
    await page.keyboard.press('Control+k')
    await expect(page.getByRole('dialog')).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('dialog')).toBeHidden()

    guard.assertClean()
  })

  test('renders System Doctor diagnostics and manages 3-role Fast/Strong/Vision providers', async ({
    page,
  }) => {
    const guard = attachStrictErrorGuards(page)

    await page.goto('/system')
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()

    // Diagnostics tab lists all core runtime checks
    for (const checkName of [
      'python',
      'pymupdf',
      'typst',
      'mitex',
      'babeldoc_facsimile',
      'qe_engine',
      'vision_vlm_parser',
      'strong_model_cascade',
    ]) {
      await expect(page.getByText(checkName, { exact: true })).toBeVisible()
    }

    // Switch to Models & Providers tab
    await page.getByRole('tab', { name: /模型与供应商|Models & Providers/ }).click()

    const createProvider = async (opts: {
      name: string
      role: 'fast' | 'strong' | 'vision'
      vlmPreset?: string
      apiBase: string
      model: string
    }) => {
      await page.getByRole('button', { name: /添加模型供应商|Add Provider/ }).click()
      const dialog = page.getByRole('dialog')
      await expect(dialog).toBeVisible()
      await dialog.locator('#prov-name').fill(opts.name)
      await dialog.locator('#prov-role').selectOption(opts.role)
      if (opts.role === 'vision' && opts.vlmPreset) {
        await dialog.locator('#prov-vlm-preset').selectOption(opts.vlmPreset)
      }
      await dialog.locator('#prov-base').fill(opts.apiBase)
      await dialog.locator('#prov-model').fill(opts.model)
      await dialog.getByRole('button', { name: /保存配置|Save Provider/ }).click()
      await expect(dialog).toBeHidden()
      await expect(page.getByText(opts.name, { exact: true })).toBeVisible()
    }

    await createProvider({
      name: 'e2e-fast-gemma',
      role: 'fast',
      apiBase: 'http://127.0.0.1:9090/v1',
      model: 'gemma4-e4b',
    })
    await createProvider({
      name: 'e2e-strong-bonsai',
      role: 'strong',
      apiBase: 'http://127.0.0.1:9090/v1',
      model: 'bonsai25-27b',
    })
    await createProvider({
      name: 'e2e-vision-ocr',
      role: 'vision',
      vlmPreset: 'deepseek-ocr',
      apiBase: 'http://127.0.0.1:9090/v1',
      model: 'xiaomi-ocr-0',
    })

    // All three role defaults must be independently resolved in Effective Runtime Defaults
    await expect(page.getByText(/gemma4-e4b/).first()).toBeVisible()
    await expect(page.getByText(/bonsai25-27b/).first()).toBeVisible()
    await expect(page.getByText(/xiaomi-ocr-0/).first()).toBeVisible()
    await expect(page.getByText('preset: deepseek-ocr')).toBeVisible()

    // Delete the vision provider via accessible row delete button and confirmation dialog
    await page.getByRole('button', { name: /删除 e2e-vision-ocr|Delete e2e-vision-ocr/ }).click()
    const confirmDialog = page.getByRole('alertdialog').or(page.getByRole('dialog'))
    await confirmDialog.getByRole('button', { name: /^删除$|^Delete$/ }).click()
    await expect(page.getByText('e2e-vision-ocr', { exact: true })).toBeHidden()

    guard.assertClean()
  })
})

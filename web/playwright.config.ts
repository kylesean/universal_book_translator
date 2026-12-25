import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from '@playwright/test'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(__dirname, '..')
const port = Number(process.env.UBT_E2E_PORT || 18765)
const baseURL = `http://127.0.0.1:${port}`
const e2eDataDir = process.env.UBT_E2E_DATA_DIR || path.join(os.tmpdir(), `ubt-e2e-${process.pid}`)

function resolveChromeExecutable(): string | undefined {
  if (process.env.PLAYWRIGHT_CHROME_PATH) return process.env.PLAYWRIGHT_CHROME_PATH
  if (process.env.CI) return undefined
  const candidates = [
    '/usr/bin/google-chrome-stable',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ]
  return candidates.find((p) => fs.existsSync(p))
}

const chromeExecutable = resolveChromeExecutable()

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  timeout: 60_000,
  expect: {
    timeout: 15_000,
  },
  reporter: process.env.CI ? [['github'], ['list']] : [['list']],
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    locale: 'zh-CN',
    launchOptions: chromeExecutable ? { executablePath: chromeExecutable } : undefined,
  },
  webServer: {
    command: `env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy UBT_DATA_DIR="${e2eDataDir}" UBT_ALLOWED_DIRS="${os.tmpdir()}" UBT_ENABLE_BOOK_MEMORY_PRESCAN=false UBT_CASCADE_ENABLED=false uv run ubt serve --host 127.0.0.1 --port ${port}`,
    cwd: repoRoot,
    url: `${baseURL}/api/system/health`,
    reuseExistingServer: false,
    timeout: 60_000,
    stdout: 'pipe',
    stderr: 'pipe',
  },
})

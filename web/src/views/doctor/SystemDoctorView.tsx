import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { KeyRound, RefreshCw, ShieldCheck, Stethoscope } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { useToast } from '@/components/ui/useToast'
import { signIn, signOut } from '@/api/client'
import { useDoctor, useSystemInfo } from '@/queries/useUbtQueries'
import { useUiStore } from '@/store/uiStore'
import { useI18n } from '@/i18n/useI18n'
import {
  DoctorMetric,
  DoctorPanel,
  DoctorStatusBadge,
  DoctorStatusIcon,
} from './components'

type DoctorTab = 'diagnostics' | 'models' | 'security'

function parseTab(raw: string | null): DoctorTab {
  if (raw === 'models' || raw === 'security') return raw
  return 'diagnostics'
}

export function SystemDoctorView() {
  const { t, language } = useI18n()
  const isZh = language === 'zh'
  const toast = useToast()
  const [searchParams, setSearchParams] = useSearchParams()
  const activeTab = parseTab(searchParams.get('tab'))

  const { data: doctor, isLoading, refetch, isFetching } = useDoctor()
  const { data: info, refetch: refetchInfo } = useSystemInfo()
  const storedToken = useUiStore((s) => s.apiToken)
  const [tokenInput, setTokenInput] = useState(storedToken)
  const [savingToken, setSavingToken] = useState(false)

  const handleTabChange = (next: string) => {
    const tab = parseTab(next)
    setSearchParams(
      (prev) => {
        const updated = new URLSearchParams(prev)
        if (tab === 'diagnostics') updated.delete('tab')
        else updated.set('tab', tab)
        return updated
      },
      { replace: true }
    )
  }

  const handleApplyToken = async () => {
    setSavingToken(true)
    try {
      if (!tokenInput.trim()) {
        await signOut()
        toast.push(isZh ? '已清除当前会话 Token' : 'Cleared session token', 'info')
      } else {
        const ok = await signIn(tokenInput.trim())
        if (ok) {
          toast.push(isZh ? 'API Token 验证成功' : 'API token verified', 'success')
          void refetch()
          void refetchInfo()
        } else {
          toast.push(isZh ? 'Token 校验失败（401）' : 'Token rejected (401)', 'error')
        }
      }
    } finally {
      setSavingToken(false)
    }
  }

  return (
    <div className="mx-auto w-full max-w-5xl space-y-5 p-4 sm:p-6">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-semibold tracking-[-0.02em]">
            <Stethoscope className="size-5 text-primary" />
            {t.nav.systemDoctor}
          </h1>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {isZh
              ? '检查 Typst 排版引擎、PyMuPDF 解析器、LLM 配置与 API 安全边界状态'
              : 'Inspect Typst compiler, PyMuPDF parser, LLM configuration, and API security defaults'}
          </p>
        </div>
        <Button
          variant="outline"
          size="sm"
          disabled={isFetching}
          onClick={() => {
            void refetch()
            void refetchInfo()
          }}
        >
          <RefreshCw className={isFetching ? 'animate-spin' : ''} />
          {isZh ? '刷新' : 'Refresh'}
        </Button>
      </header>

      {/* Top Metrics Strip */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <DoctorMetric
          label={isZh ? '编译器版本' : 'Version'}
          value={info ? `v${info.version}` : doctor ? `v${doctor.version}` : '—'}
          mono
        />
        <DoctorMetric
          label={isZh ? '整体健康状态' : 'Runtime Health'}
          value={doctor ? (doctor.ok ? (isZh ? '健康' : 'Healthy') : (isZh ? '存在告警' : 'Attention')) : '—'}
          tone={doctor ? (doctor.ok ? 'ok' : 'warn') : undefined}
        />
        <DoctorMetric
          label={isZh ? '默认模型' : 'Active Model'}
          value={info?.model ?? '—'}
          mono
        />
        <DoctorMetric
          label={isZh ? 'API 访问保护' : 'API Auth'}
          value={
            info
              ? info.auth_enabled
                ? isZh
                  ? '已启用 Token 认证'
                  : 'Token Required'
                : isZh
                  ? '仅本机回环访问'
                  : 'Loopback Local'
              : '—'
          }
          tone={info?.auth_enabled ? 'ok' : 'skip'}
        />
      </div>

      <Tabs value={activeTab} onValueChange={handleTabChange}>
        <TabsList>
          <TabsTrigger value="diagnostics">{isZh ? '环境诊断' : 'Diagnostics'}</TabsTrigger>
          <TabsTrigger value="models">{isZh ? '模型与解析配置' : 'Model & Parser'}</TabsTrigger>
          <TabsTrigger value="security">{isZh ? '安全与访问令牌' : 'Security & Token'}</TabsTrigger>
        </TabsList>

        <TabsContent value="diagnostics" className="pt-2">
          <DoctorPanel
            title={isZh ? '核心运行时依赖检查' : 'Runtime Prerequisite Checks'}
            description={
              isZh
                ? 'UBT 依赖 PyMuPDF 解析文档、Typst 编译出版级 PDF，可选安装 [scan] 扩展支持离线 Docling OCR。'
                : 'UBT relies on PyMuPDF for semantic parsing, Typst for PDF publication typesetting, and optional [scan] extra for offline Docling OCR.'
            }
          >
            {isLoading ? (
              <p className="p-4 text-sm text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</p>
            ) : (
              <div className="divide-y divide-border/70">
                {(doctor?.checks ?? []).map((chk) => {
                  const status = chk.ok ? 'ok' : 'warn'
                  return (
                    <div
                      key={chk.name}
                      className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-sm"
                    >
                      <div className="flex min-w-0 items-center gap-2.5">
                        <DoctorStatusIcon status={status} />
                        <span className="font-mono text-xs font-medium">{chk.name}</span>
                      </div>
                      <div className="flex items-center gap-3">
                        <span className="text-xs text-muted-foreground">{chk.detail}</span>
                        <DoctorStatusBadge
                          status={status}
                          label={chk.ok ? (isZh ? '正常' : 'OK') : isZh ? '未配置' : 'Notice'}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </DoctorPanel>
        </TabsContent>

        <TabsContent value="models" className="pt-2">
          <DoctorPanel
            title={isZh ? '当前生效的 LLM 与存储配置' : 'Active LLM & Storage Settings'}
            description={
              isZh
                ? '通过环境变量（UBT_API_BASE / UBT_API_KEY / UBT_MODEL / UBT_PDF_PARSER）或项目 .env 配置。'
                : 'Configured via environment variables (UBT_API_BASE, UBT_API_KEY, UBT_MODEL, UBT_PDF_PARSER) or .env.'
            }
          >
            <div className="grid gap-3 p-4 sm:grid-cols-2">
              <DoctorMetric label="UBT_MODEL" value={info?.model ?? '—'} mono />
              <DoctorMetric label="UBT_API_BASE" value={info?.api_base ?? '—'} mono />
              <DoctorMetric
                label="UBT_API_KEY"
                value={
                  info?.api_key_configured
                    ? isZh
                      ? '已配置（密钥已隐藏）'
                      : 'Configured (masked)'
                    : isZh
                      ? '未配置（可用 Dry-run 或 MCP Agent）'
                      : 'Unset (use Dry-run or MCP Agent)'
                }
                tone={info?.api_key_configured ? 'ok' : 'warn'}
              />
              <DoctorMetric label="UBT_PDF_PARSER" value={info?.pdf_parser_default ?? 'auto'} mono />
              <DoctorMetric
                label="UBT_DATA_DIR"
                value={info?.data_dir ?? '—'}
                mono
                className="sm:col-span-2"
              />
            </div>
          </DoctorPanel>
        </TabsContent>

        <TabsContent value="security" className="pt-2">
          <DoctorPanel
            title={isZh ? 'Security-by-Default 访问控制' : 'Security-by-Default Access Control'}
            description={
              isZh
                ? '当服务端以 UBT_API_TOKEN 或非本地网卡启动时，所有 /api 请求、SSE 流与在线预览均需通过认证。'
                : 'Non-loopback binds refuse to start without UBT_API_TOKEN. Token is exchanged for an HttpOnly session cookie for SSE and inline previews.'
            }
          >
            <div className="space-y-4 p-4">
              <div className="flex items-start gap-2.5 rounded-lg border border-border/70 bg-muted/25 p-3 text-xs text-muted-foreground">
                <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" />
                <span>
                  {info?.auth_enabled
                    ? isZh
                      ? '当前服务器已启用 Token 保护。'
                      : 'This server currently enforces API token authentication.'
                    : isZh
                      ? '当前服务器绑定在本地回环地址且未强制 Token。'
                      : 'Server is bound to loopback without mandatory token.'}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative flex-1 min-w-[220px]">
                  <KeyRound className="pointer-events-none absolute left-2.5 top-2.5 size-4 text-muted-foreground" />
                  <Input
                    type="password"
                    value={tokenInput}
                    onChange={(e) => setTokenInput(e.target.value)}
                    placeholder="Bearer token"
                    className="pl-9 font-mono text-xs"
                  />
                </div>
                <Button size="sm" disabled={savingToken} onClick={() => void handleApplyToken()}>
                  {isZh ? '验证并保存会话' : 'Verify & Save Session'}
                </Button>
              </div>
            </div>
          </DoctorPanel>
        </TabsContent>
      </Tabs>
    </div>
  )
}

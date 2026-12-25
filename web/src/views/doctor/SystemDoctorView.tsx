import React, { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  CheckCircle2,
  KeyRound,
  Loader2,
  Pencil,
  PlugZap,
  Plus,
  RefreshCw,
  ShieldCheck,
  Star,
  Stethoscope,
  Trash2,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from '@/components/ui/empty'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { useToast } from '@/components/ui/useToast'
import {
  signIn,
  signOut,
  type ProviderProbeResult,
  type ProviderRecord,
  type ProviderRole,
} from '@/api/client'
import {
  useDeleteProvider,
  useDoctor,
  useProviders,
  useSetDefaultProvider,
  useSystemInfo,
  useTestProvider,
  useUpsertProvider,
} from '@/queries/useUbtQueries'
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
  const { data: providers = [], isLoading: providersLoading } = useProviders()

  const upsertProviderMutation = useUpsertProvider()
  const setDefaultMutation = useSetDefaultProvider()
  const testProviderMutation = useTestProvider()
  const deleteProviderMutation = useDeleteProvider()

  const [tokenInput, setTokenInput] = useState('')
  const [savingToken, setSavingToken] = useState(false)
  const [testingProviderName, setTestingProviderName] = useState<string | null>(null)

  // Provider editor dialog state
  const [editorOpen, setEditorOpen] = useState(false)
  const [editingExisting, setEditingExisting] = useState<ProviderRecord | null>(null)
  const [provName, setProvName] = useState('')
  const [provRole, setProvRole] = useState<ProviderRole>('fast')
  const [provVlmPreset, setProvVlmPreset] = useState('auto')
  const [provBase, setProvBase] = useState('https://api.openai.com/v1')
  const [provModel, setProvModel] = useState('gpt-4o-mini')
  const [provKey, setProvKey] = useState('')
  const [provTimeout, setProvTimeout] = useState('120')
  const [provConcurrency, setProvConcurrency] = useState('4')
  const [provDefault, setProvDefault] = useState(false)
  const [confirmDeleteProv, setConfirmDeleteProv] = useState<string | null>(null)
  const [probeResults, setProbeResults] = useState<Record<string, ProviderProbeResult>>({})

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

  const openNewProvider = () => {
    setEditingExisting(null)
    setProvName('')
    setProvRole('fast')
    setProvVlmPreset('auto')
    setProvBase('https://api.openai.com/v1')
    setProvModel('gpt-4o-mini')
    setProvKey('')
    setProvTimeout('120')
    setProvConcurrency('4')
    setProvDefault(providers.filter((p) => (p.role ?? 'fast') === 'fast').length === 0)
    setEditorOpen(true)
  }

  const openEditProvider = (prov: ProviderRecord) => {
    setEditingExisting(prov)
    setProvName(prov.name)
    setProvRole((prov.role ?? 'fast') as ProviderRole)
    setProvVlmPreset(prov.vlm_preset ?? 'auto')
    setProvBase(prov.api_base)
    setProvModel(prov.model)
    setProvKey('')
    setProvTimeout(String(prov.timeout_s))
    setProvConcurrency(String(prov.max_concurrency))
    setProvDefault(Boolean(prov.is_default))
    setEditorOpen(true)
  }

  const handleSaveProvider = (e: React.FormEvent) => {
    e.preventDefault()
    if (!provName.trim() || !provBase.trim() || !provModel.trim()) return
    upsertProviderMutation.mutate(
      {
        name: provName.trim(),
        payload: {
          api_base: provBase.trim(),
          model: provModel.trim(),
          role: provRole,
          vlm_preset: provRole === 'vision' ? provVlmPreset : 'auto',
          api_key: provKey.trim() || null,
          timeout_s: Math.max(5, Math.min(600, Number(provTimeout) || 120)),
          max_concurrency: Math.max(1, Math.min(32, Number(provConcurrency) || 4)),
          is_default: provDefault,
        },
      },
      {
        onSuccess: (saved) => {
          toast.push(
            isZh ? `已保存模型配置：${saved.name}` : `Saved provider: ${saved.name}`,
            'success'
          )
          setEditorOpen(false)
        },
        onError: (err) => toast.push(err.message, 'error'),
      }
    )
  }

  const handleTestProvider = (name: string) => {
    setTestingProviderName(name)
    testProviderMutation.mutate(name, {
      onSuccess: (res) => {
        setProbeResults((prev) => ({ ...prev, [name]: res }))
        toast.push(
          res.ok
            ? `${name}: ${res.detail}`
            : `${name}: ${res.detail}`,
          res.ok ? 'success' : 'error'
        )
      },
      onError: (err) => toast.push(err.message, 'error'),
      onSettled: () => setTestingProviderName((cur) => (cur === name ? null : cur)),
    })
  }

  const handleApplyToken = async () => {
    setSavingToken(true)
    try {
      if (!tokenInput.trim()) {
        await signOut()
        setTokenInput('')
        toast.push(isZh ? '已清除当前会话 Token' : 'Cleared session token', 'info')
      } else {
        const ok = await signIn(tokenInput.trim())
        if (ok) {
          setTokenInput('')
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
              ? '运行环境诊断、三角色模型中心与 API 访问控制'
              : 'Runtime diagnostics, 3-role model hub, and API security'}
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
          value={
            doctor
              ? doctor.ok
                ? isZh
                  ? '健康'
                  : 'Healthy'
                : isZh
                  ? '存在告警'
                  : 'Attention'
              : '—'
          }
          tone={doctor ? (doctor.ok ? 'ok' : 'warn') : undefined}
        />
        <DoctorMetric
          label={isZh ? '当前默认模型' : 'Active Model'}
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
          <TabsTrigger value="models">
            {isZh ? '模型与供应商' : 'Models & Providers'} ({providers.length})
          </TabsTrigger>
          <TabsTrigger value="security">{isZh ? '安全与访问令牌' : 'Security & Token'}</TabsTrigger>
        </TabsList>

        <TabsContent value="diagnostics" className="pt-2">
          <DoctorPanel
            title={isZh ? '核心运行时依赖检查' : 'Runtime Prerequisite Checks'}
            description={
              isZh
                ? 'PyMuPDF 解析、Typst + 内置 MiTeX 排版，以及可选 BabelDOC / 神经网络 QE 扩展状态。'
                : 'PyMuPDF parser, Typst + bundled MiTeX typesetting, and optional BabelDOC / neural QE status.'
            }
          >
            {isLoading ? (
              <p className="p-4 text-sm text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</p>
            ) : (
              <div className="divide-y divide-border/70">
                {(doctor?.checks ?? []).map((chk) => {
                  const status = chk.ok ? 'OK' : 'WARN'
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

        <TabsContent value="models" className="space-y-4 pt-2">
          <DoctorPanel
            title={isZh ? '模型供应商管理（持久化配置）' : 'LLM Providers (Persistent Config)'}
            description={
              isZh
                ? '按快译 / 强模型 / 视觉 OCR 三角色管理任意 OpenAI 兼容端点，优先级高于环境变量。'
                : 'Manage OpenAI-compatible endpoints across Fast, Strong, and Vision roles (overrides env defaults).'
            }
            action={
              <Button size="sm" onClick={openNewProvider}>
                <Plus />
                {isZh ? '添加模型供应商' : 'Add Provider'}
              </Button>
            }
          >
            {providersLoading ? (
              <p className="p-4 text-sm text-muted-foreground">{isZh ? '加载中…' : 'Loading…'}</p>
            ) : providers.length === 0 ? (
              <Empty className="py-10">
                <EmptyHeader>
                  <EmptyTitle>{isZh ? '尚未在 UI 中配置模型供应商' : 'No saved providers yet'}</EmptyTitle>
                  <EmptyDescription>
                    {isZh
                      ? '点击右上角「添加模型供应商」即可免改配置文件直接接入模型；未添加时自动回退到环境变量 UBT_API_BASE / UBT_API_KEY。'
                      : 'Click "Add Provider" to configure an LLM endpoint in the UI, or rely on UBT_API_BASE / UBT_API_KEY env vars.'}
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            ) : (
              <div className="divide-y divide-border/70">
                {providers.map((prov) => {
                  const probe = probeResults[prov.name]
                  return (
                    <div
                      key={prov.name}
                      className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5"
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold">{prov.name}</span>
                          <Badge
                            variant="outline"
                            className={
                              prov.role === 'strong'
                                ? 'border-indigo-500/35 bg-indigo-500/10 text-[10px] text-indigo-700 dark:text-indigo-300'
                                : prov.role === 'vision'
                                  ? 'border-cyan-500/35 bg-cyan-500/10 text-[10px] text-cyan-700 dark:text-cyan-300'
                                  : 'border-emerald-600/30 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-400'
                            }
                          >
                            {prov.role === 'strong'
                              ? isZh
                                ? '强模型 Strong'
                                : 'Strong'
                              : prov.role === 'vision'
                                ? isZh
                                  ? '视觉 OCR Vision'
                                  : 'Vision OCR'
                                : isZh
                                  ? '快译 Fast'
                                  : 'Fast'}
                          </Badge>
                          {prov.is_default ? (
                            <Badge variant="default" className="gap-1 text-[10px]">
                              <Star className="size-2.5" />
                              {isZh ? '该角色默认' : 'Role Default'}
                            </Badge>
                          ) : null}
                          <Badge variant="outline" className="font-mono text-[11px]">
                            {prov.model}
                          </Badge>
                          {prov.role === 'vision' && prov.vlm_preset && prov.vlm_preset !== 'auto' ? (
                            <Badge variant="secondary" className="font-mono text-[10px]">
                              preset: {prov.vlm_preset}
                            </Badge>
                          ) : null}
                          <Badge
                            variant="outline"
                            className={
                              prov.api_key_set
                                ? 'border-emerald-600/25 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-400'
                                : 'border-amber-600/25 bg-amber-500/10 text-[10px] text-amber-700 dark:text-amber-400'
                            }
                          >
                            {prov.api_key_set
                              ? `Key: ${prov.api_key_hint}`
                              : isZh
                                ? '无密钥（本地服务）'
                                : 'No key (local)'}
                          </Badge>
                        </div>
                        <div className="font-mono text-xs text-muted-foreground">
                          {prov.api_base} · {isZh ? '并发' : 'concurrency'} {prov.max_concurrency} ·{' '}
                          {prov.timeout_s}s
                        </div>
                        {probe ? (
                          <div
                            className={
                              probe.ok
                                ? 'text-xs text-emerald-700 dark:text-emerald-400'
                                : 'text-xs text-destructive'
                            }
                          >
                            {probe.detail}
                          </div>
                        ) : null}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <Button
                          variant="outline"
                          size="sm"
                          className="h-7 text-xs"
                          disabled={testingProviderName === prov.name}
                          onClick={() => handleTestProvider(prov.name)}
                        >
                          {testingProviderName === prov.name ? (
                            <Loader2 className="animate-spin" />
                          ) : (
                            <PlugZap />
                          )}
                          {isZh ? '测试连接' : 'Test'}
                        </Button>
                        {!prov.is_default ? (
                          <Button
                            variant="outline"
                            size="sm"
                            className="h-7 text-xs"
                            disabled={setDefaultMutation.isPending}
                            onClick={() =>
                              setDefaultMutation.mutate(prov.name, {
                                onSuccess: () =>
                                  toast.push(
                                    isZh ? `已将 ${prov.name} 设为默认模型` : `Default set to ${prov.name}`,
                                    'success'
                                  ),
                              })
                            }
                          >
                            <CheckCircle2 />
                            {isZh ? '设为默认' : 'Set Default'}
                          </Button>
                        ) : null}
                        <Button
                          variant="ghost"
                          size="icon"
                          className="size-7"
                          onClick={() => openEditProvider(prov)}
                          title={isZh ? '编辑' : 'Edit'}
                          aria-label={isZh ? `编辑 ${prov.name}` : `Edit ${prov.name}`}
                        >
                          <Pencil className="size-3.5" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="icon"
                          className="size-7 text-muted-foreground hover:text-destructive"
                          onClick={() => setConfirmDeleteProv(prov.name)}
                          title={isZh ? '删除' : 'Delete'}
                          aria-label={isZh ? `删除 ${prov.name}` : `Delete ${prov.name}`}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </DoctorPanel>

          <DoctorPanel
            title={isZh ? '当前生效运行时参数' : 'Effective Runtime Defaults'}
            description={
              isZh
                ? '展示当前默认生效的模型网关与数据目录。'
                : 'Resolved active model endpoint and workspace data directory.'
            }
          >
            <div className="grid gap-3 p-4 sm:grid-cols-2">
              <DoctorMetric
                label={isZh ? '当前快译模型' : 'Active Model'}
                value={info?.model ?? '—'}
                mono
              />
              <DoctorMetric
                label={isZh ? '当前接口地址 (API Base)' : 'Active API Base'}
                value={info?.api_base ?? '—'}
                mono
              />
              <DoctorMetric
                label={isZh ? 'API 密钥状态' : 'API Key Status'}
                value={
                  info?.api_key_configured
                    ? isZh
                      ? '已配置（密钥已脱敏）'
                      : 'Configured (masked)'
                    : isZh
                      ? '未配置（可用 Dry-run 或 MCP Agent）'
                      : 'Unset (use Dry-run or MCP Agent)'
                }
                tone={info?.api_key_configured ? 'ok' : 'warn'}
              />
              <DoctorMetric
                label={isZh ? '默认 PDF 解析器' : 'UBT_PDF_PARSER'}
                value={info?.pdf_parser_default ?? 'auto'}
                mono
              />
              <DoctorMetric
                label={isZh ? 'Stage-B 强模型' : 'Stage-B Strong Model'}
                value={
                  info?.strong_model
                    ? info.cascade_enabled
                      ? `${info.strong_model}${info.strong_provider ? ` [${info.strong_provider}]` : ''} (QE < ${(info.cascade_qe_threshold ?? 0.88).toFixed(2)}, max ${Math.round((info.cascade_max_fraction ?? 0.15) * 100)}%)`
                      : `${info.strong_model}${info.strong_provider ? ` [${info.strong_provider}]` : ''} (${isZh ? '自动级联关闭，可手动触发精修' : 'auto-cascade off, manual polish ready'})`
                    : info?.cascade_enabled
                      ? isZh
                        ? '已开启（添加 Strong 角色供应商即可自动激活）'
                        : 'Enabled (add a Strong-role provider or set UBT_STRONG_MODEL)'
                      : isZh
                        ? '已关闭'
                        : 'Disabled'
                }
                tone={info?.strong_model ? 'ok' : 'skip'}
                mono={Boolean(info?.strong_model)}
              />
              <DoctorMetric
                label={isZh ? '视觉 VLM OCR' : 'Vision VLM OCR'}
                value={
                  info?.vision_model
                    ? `${info.vision_model}${info.vision_provider ? ` [${info.vision_provider}]` : ''}${info.vision_api_base ? ` @ ${info.vision_api_base}` : ''}`
                    : isZh
                      ? '未配置（添加 Vision 角色供应商启用扫描件 OCR）'
                      : 'Unset (add a Vision-role provider for scanned PDFs)'
                }
                tone={info?.vision_model ? 'ok' : 'skip'}
                mono={Boolean(info?.vision_model)}
              />
              <DoctorMetric
                label={isZh ? '数据目录 (UBT_DATA_DIR)' : 'UBT_DATA_DIR'}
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
                : 'Non-loopback binds refuse to start without UBT_API_TOKEN. Token is exchanged for an HttpOnly revocable session cookie.'
            }
          >
            <div className="space-y-4 p-4">
              <div className="flex items-start gap-2.5 rounded-lg border border-border/70 bg-muted/25 p-3 text-xs text-muted-foreground">
                <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" />
                <span>
                  {info?.auth_enabled
                    ? isZh
                      ? '当前服务器已启用服务访问令牌（UBT_API_TOKEN）保护。'
                      : 'This server currently enforces UBT_API_TOKEN authentication.'
                    : isZh
                      ? '当前服务器绑定在本地回环地址且未强制服务访问令牌。'
                      : 'Server is bound to loopback without mandatory UBT_API_TOKEN.'}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative min-w-[220px] flex-1">
                  <KeyRound className="pointer-events-none absolute left-2.5 top-2.5 size-4 text-muted-foreground" />
                  <Input
                    type="password"
                    value={tokenInput}
                    onChange={(e) => setTokenInput(e.target.value)}
                    placeholder={isZh ? '输入 UBT_API_TOKEN 服务访问令牌…' : 'UBT_API_TOKEN value…'}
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

      {/* Add / Edit Provider Dialog */}
      <Dialog open={editorOpen} onOpenChange={setEditorOpen}>
        <DialogContent className="sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>
              {editingExisting
                ? isZh
                  ? `编辑模型供应商：${editingExisting.name}`
                  : `Edit Provider: ${editingExisting.name}`
                : isZh
                  ? '添加模型供应商'
                  : 'Add LLM Provider'}
            </DialogTitle>
            <DialogDescription>
              {isZh
                ? '支持任意 OpenAI Chat Completions 兼容网关（OpenAI、DeepSeek、OpenRouter、Ollama、vLLM 等）。'
                : 'Supports any OpenAI Chat Completions compatible endpoint (OpenAI, DeepSeek, OpenRouter, Ollama, vLLM).'}
            </DialogDescription>
          </DialogHeader>
          <form onSubmit={handleSaveProvider} className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-12">
              <div className="space-y-1.5 sm:col-span-5">
                <Label htmlFor="prov-name">{isZh ? '配置名称' : 'Provider Name'}</Label>
                <Input
                  id="prov-name"
                  value={provName}
                  onChange={(e) => setProvName(e.target.value)}
                  disabled={Boolean(editingExisting)}
                  placeholder="gemma4-fast"
                  required
                />
              </div>
              <div className="space-y-1.5 sm:col-span-7">
                <Label htmlFor="prov-role">{isZh ? '模型角色（Role）' : 'Model Role'}</Label>
                <select
                  id="prov-role"
                  value={provRole}
                  onChange={(e) => setProvRole(e.target.value as ProviderRole)}
                  className="flex h-9 w-full rounded-md border border-input bg-background px-3 pr-7 text-xs text-foreground shadow-xs"
                >
                  <option value="fast">
                    {isZh ? '快译 Fast · 批量翻译' : 'Fast · Bulk translation'}
                  </option>
                  <option value="strong">
                    {isZh ? '强模型 Strong · 级联精修' : 'Strong · Cascade polish'}
                  </option>
                  <option value="vision">
                    {isZh ? '视觉 Vision · 扫描件 OCR' : 'Vision · Scanned PDF OCR'}
                  </option>
                </select>
              </div>
            </div>
            {provRole === 'vision' ? (
              <div className="space-y-1.5">
                <Label htmlFor="prov-vlm-preset">
                  {isZh ? 'VLM Prompt 预设（VLM Preset）' : 'VLM OCR Preset'}
                </Label>
                <select
                  id="prov-vlm-preset"
                  value={provVlmPreset}
                  onChange={(e) => setProvVlmPreset(e.target.value)}
                  className="flex h-9 w-full rounded-md border border-input bg-background px-3 font-mono text-xs text-foreground shadow-xs"
                >
                  <option value="auto">auto ({isZh ? '按模型名自动匹配' : 'auto-detect from model'})</option>
                  <option value="mineru2.5">mineru2.5</option>
                  <option value="paddleocr-vl">paddleocr-vl</option>
                  <option value="glm-ocr">glm-ocr</option>
                  <option value="deepseek-ocr">deepseek-ocr</option>
                  <option value="generic">generic</option>
                </select>
              </div>
            ) : null}
            <div className="space-y-1.5">
              <Label htmlFor="prov-base">{isZh ? 'API Base URL' : 'API Base URL'}</Label>
              <Input
                id="prov-base"
                value={provBase}
                onChange={(e) => setProvBase(e.target.value)}
                placeholder="https://api.openai.com/v1"
                className="font-mono text-xs"
                required
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="prov-model">{isZh ? '模型名称（Model ID）' : 'Model ID'}</Label>
              <Input
                id="prov-model"
                value={provModel}
                onChange={(e) => setProvModel(e.target.value)}
                placeholder="gpt-4o-mini / deepseek-chat / gemini-2.5-pro"
                className="font-mono text-xs"
                required
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="prov-key">
                {isZh ? 'API Key' : 'API Key'}
                {editingExisting?.api_key_set ? (
                  <span className="ml-2 font-mono text-[11px] font-normal text-muted-foreground">
                    ({isZh ? '留空保持原密钥' : 'leave blank to keep existing'}:{' '}
                    {editingExisting.api_key_hint})
                  </span>
                ) : null}
              </Label>
              <Input
                id="prov-key"
                type="password"
                value={provKey}
                onChange={(e) => setProvKey(e.target.value)}
                placeholder="sk-..."
                className="font-mono text-xs"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <Label htmlFor="prov-conc">{isZh ? '最大并发 Worker' : 'Max Concurrency'}</Label>
                <Input
                  id="prov-conc"
                  type="number"
                  min={1}
                  max={32}
                  value={provConcurrency}
                  onChange={(e) => setProvConcurrency(e.target.value)}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="prov-timeout">{isZh ? '单次超时（秒）' : 'Timeout (sec)'}</Label>
                <Input
                  id="prov-timeout"
                  type="number"
                  min={5}
                  max={600}
                  value={provTimeout}
                  onChange={(e) => setProvTimeout(e.target.value)}
                />
              </div>
            </div>
            <label className="flex items-center gap-2 text-xs">
              <Checkbox
                checked={provDefault}
                onCheckedChange={(checked) => setProvDefault(Boolean(checked))}
              />
              {isZh
                ? `设为 ${provRole === 'strong' ? '强模型 Strong' : provRole === 'vision' ? '视觉 Vision' : '快译 Fast'} 角色默认模型`
                : `Set as default ${provRole} provider`}
            </label>
            <DialogFooter>
              <Button type="button" variant="ghost" onClick={() => setEditorOpen(false)}>
                {t.common.cancel}
              </Button>
              <Button type="submit" disabled={upsertProviderMutation.isPending}>
                {isZh ? '保存配置' : 'Save Provider'}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <ConfirmDialog
        open={Boolean(confirmDeleteProv)}
        title={isZh ? `确认删除模型配置「${confirmDeleteProv}」？` : `Delete provider "${confirmDeleteProv}"?`}
        body={
          isZh
            ? '删除后不会影响已有任务，但新建任务将无法再选择该供应商。'
            : 'Existing jobs are unaffected, but new jobs will no longer be able to use this provider.'
        }
        confirmLabel={isZh ? '删除' : 'Delete'}
        cancelLabel={t.common.cancel}
        danger
        onConfirm={() => {
          if (confirmDeleteProv) {
            deleteProviderMutation.mutate(confirmDeleteProv, {
              onSuccess: () => toast.push(isZh ? '已删除模型供应商' : 'Provider deleted', 'success'),
            })
            setConfirmDeleteProv(null)
          }
        }}
        onCancel={() => setConfirmDeleteProv(null)}
      />
    </div>
  )
}

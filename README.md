# Universal Book Translator (UBT)

[![CI](https://github.com/kylesean/universal_book_translator/actions/workflows/ci.yml/badge.svg)](https://github.com/kylesean/universal_book_translator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Typst: 0.15.1](https://img.shields.io/badge/typst-0.15.1-239dad.svg)](https://typst.app/)
[![sqlite-vec](https://img.shields.io/badge/TM-sqlite--vec%20Hybrid-0f766e.svg)](https://github.com/asg017/sqlite-vec)

> **自托管、编译器架构的工业级图书与学术文档翻译重排引擎（v2 架构）**
>
> 融合 **统一 Document AST**、**三引擎 PDF 解析（Native 原位 / Docling / 端到端紧凑 VLM）**、**一等公民决策控制平面（Decision Model Plane）**、**`sqlite-vec` 混合翻译记忆**、**HarfBuzz 实测排版前馈** 与 **Typst 0.15 出版级重排**，面向长篇专著、学术论文、技术手册与扫描教材提供可审计、可断点续跑、可人工协同审校的端到端交付方案。

---

## 目录

- [核心架构](#核心架构)
- [核心特性](#核心特性)
- [PDF 三引擎矩阵与交付契约](#pdf-三引擎矩阵与交付契约)
- [一等公民决策控制平面（Decision Plane）](#一等公民决策控制平面decision-plane)
- [安装指南](#安装指南)
- [部署姿势与安全模型](#部署姿势与安全模型)
- [快速上手](#快速上手)
  - [1. 配置模型凭证](#1-配置模型凭证)
  - [2. CLI 命令行](#2-cli-命令行)
  - [3. Web 控制台与审校工作台](#3-web-控制台与审校工作台)
  - [4. MCP Server（AI Agent 协同）](#4-mcp-serverai-agent-协同)
- [已知边界与诚实声明](#已知边界与诚实声明)
- [开发验证与参与贡献](#开发验证与参与贡献)

---

## 核心架构

不同于“调 LLM API + 正则拼接”的脚本工具，UBT 以**多阶段文档编译器**设计，严格隔离解析、决策、翻译、质检与渲染层（由 CI 架构依赖图门禁 `scripts/dump_compiler_edges.py` 强制守护）：

```mermaid
flowchart LR
    In["PDF / EPUB / DOCX / HTML / MD / TXT"] --> Ingest["统一解析层 (PyMuPDF + Pikepdf + Tagged PDF / Docling / VLM)"]
    Ingest --> AST["Document AST & IRBlock"]
    AST --> Ledger["SQLite WAL 账本 (Schema v2000)"]
    Ledger --> Decision["决策控制平面 (Gemini Decision 2 / SystemOne / OpenDecider / Brier Logprob)"]
    Ledger --> Memory["混合记忆层 (sqlite-vec Hybrid TM + Lemma 术语库 + L1/L2/L3 记忆)"]
    Decision --> Draft["多模型动态路由翻译 & 占位符保护"]
    Memory --> Draft
    Draft --> QE["FastPass + MQM 校准质检 + 靶向修复"]
    QE --> Render["排版交付层 (Native HarfBuzz 原位引擎 / Typst 0.15 重排)"]
    Render --> VQA["确定性产物门禁 + 多模态视觉质检自愈闭环"]
    VQA --> Out["可检索 PDF + HTML / EPUB 伴生 + 质量报告"]
```

---

## 核心特性

- **统一 PyMuPDF + Pikepdf 底层与 PDF/UA 结构增强**：
  - 全面采用 **PyMuPDF** 负责高速栅格化与文本几何提取，**Pikepdf** 负责无损 PDF 内容流操作与对象级压缩；
  - 自动探测并读取原生 **PDF/UA Tagged PDF (`/StructTreeRoot`)**，在 `native`、`docling` 与 `vlm` 三条 PDF 通道中直接恢复出版商声明的精确标题层级（`H1..H6`）与结构置信度（`Confidence.VERIFIED`）。
- **端到端紧凑 VLM PDF 引擎（`--pdf-engine vlm`）**：
  - 面向扫描件、复杂双栏论文与公式密集型文档，跳过传统级联 OCR，直接通过本地 vLLM / llama.cpp / Ollama 驱动 2026 紧凑文档解析 VLM（内置 `ovisocr2`、`paddleocr-vl-1.6`、`glm-ocr`、`lightonocr-3`、`hunyuanocr-1.5`、`granite-docling` 六大配置），保留 BBox 坐标与结构化 Markdown/LaTeX/表格，并交由 Typst 0.15 出版级重排。
- **一等公民决策控制平面（Decision Model Plane）**：
  - 将原本昂贵且易飘移的生成式 JSON 判定重构为**零输出 Token 的校准离散概率决策**，贯穿 5 大关键链路：跨页段合并消歧、多义术语批量消歧、多模型动态帕累托路由、校准 QE 置信度评分、渲染后多模态视觉质检自愈。
- **`sqlite-vec` 词法 + 向量混合翻译记忆（Hybrid TM）与词形还原术语库**：
  - 本地零外置服务依赖，直接在 SQLite 内通过 `sqlite-vec`（`vec0` 余弦 KNN）与 Rapidfuzz / FTS5 进行 **RRF 混合检索**，优先召回人工审校（`human_pe`）范例，保持全书文风一致；
  - 术语匹配内置英文不规则词形还原（Lemma-aware Aho-Corasick），解决复数/时态变化导致的术语漏匹配。
- **HarfBuzz 实测排版前馈与溢出压缩闭环**：
  - 原位 PDF 排版器通过 `uharfbuzz` 实测目标字形的精确行宽与盒高（`measured_advance_pt` / `measured_height_pt`），将真实物理溢出预算前馈给溢出压缩器，结合视觉宽度（`em`）校验避免盲目缩字号或裁切半句。
- **ACID 级 SQLite WAL 账本（Schema v2000）与零损耗断点续跑**：
  - 逐块状态机持久化译文、质量标记、`qe_confidence` 与 `route_tier`；任务中断后凭 `--job-id` 秒级恢复，已通过块绝不重复计费。
- **开箱即用 Web 控制台 + 审校工作台（内置随包分发）**：
  - React 19 + TypeScript + Radix UI 前端已预编译内嵌于 `ubt/api/static`，无需 Node.js 即可通过 `ubt console` 启动；
  - 审校工作台支持**不确定度优先排序（Uncertainty-First）**、校准置信度与路由分级检视、KaTeX 公式实时渲染、行内锚点防丢失校验、全书术语一键传播与**零 Token 无损重排导出**。
- **原生 MCP Server（`ubt-mcp`）**：
  - 支持自主流水线托管与 **Agent-Hosted** 协同模式（外部 Agent 充当翻译大脑，UBT 负责 AST 解析、占位符保护、分包认领与 Typst 编译）。

---

## PDF 三引擎矩阵与交付契约

UBT 将“解析引擎”与“交付契约（Delivery Contract）”显式解耦：

| PDF 引擎 | 对应契约 | 核心技术栈 | 适用场景 |
|----------|----------|------------|----------|
| **`native`** | `faithful`（原位 1:1） | PyMuPDF + Pikepdf 内容流擦写 + HarfBuzz (`uharfbuzz`) + OS/2 度量 + Form XObject 公式锚点 | 文本层完好的原生 PDF（论文、教材、报告、专著）：页数、分页、矢量图/公式/表格位置保持原样，输出可检索文字层 |
| **`docling`** | `readable`（流式重排） | Docling + PP-DocLayoutV2 ONNX + Tagged PDF 增强 + Typst 0.15 | 扫描件、字体编码损坏 PDF、以及显式要求统一字号/双语对照/流式阅读体验的文档 |
| **`vlm`** | `readable`（流式重排） | PyMuPDF 栅格化 + 2026 紧凑 VLM（`StructuredVlmOcrDriver`）+ Tagged PDF 增强 + Typst 0.15 | 配备本地 GPU / vLLM / llama.cpp 的主机，端到端解析复杂排版、密集公式、多栏扫描书 |

- **`--delivery-mode auto` 裁决规则**：文本层可信的原生 PDF 默认走 `native`（`faithful`），扫描件或字体损伤自动切换至 `docling`（`readable`）；显式指定 `--pdf-engine vlm` 时直走端到端 VLM 重排通道。
- **诚实的保真承诺**：`faithful` 承诺页数、分页与图表/公式位置不变；当译文物理尺寸超出源框时，系统通过 HarfBuzz 实测度量触发有界压缩与复核（记录 `page_overflow`），而不会悄无声息地截断文本。
- **双语输出模式（`--dual-mode`）**：支持 `mono`（默认，纯目标语言）、`dual`（中英逐段对照）、`auto`（由版面顾问按文档结构自动选择）。

---

## 一等公民决策控制平面（Decision Plane）

针对“是否合并跨页断段”、“该术语在此处取哪个义项”、“该段落应路由到轻量还是旗舰模型”、“渲染页是否存在排版重叠/空白”等离散判断，UBT 提供统一协议 `DecisionProvider`，支持 4 种后端：

| 后端标识 (`--decision-backend`) | 原理与特点 | 典型部署 |
|---------------------------------|------------|----------|
| **`gemini_decision`** | Google Gemini Decision 2 `/v1beta/decisions` 原生多模态决策接口，单次共享上下文并发裁决 | 云端 API |
| **`systemone`** | 兼容 `/v1/systemone` 的专用决策模型协议（含本地 **OpenDecider**，零输出 Token 隐层分类，RTX 4070 Ti 实测 ~45ms） | 本地 / 自托管 |
| **`brier_logprob`** | 基于 `max_tokens=1` + `logprobs=True` + **循环选项轮换消偏（Cyclic Option Rotation）**，将任意本地 vLLM / llama.cpp / Ollama 开源模型转为校准概率决策器 | 本地任意开源 LLM |
| **`auto`** | 按凭证与端点自动选择可用后端，不可用时安全降级为确定性启发式规则 | 默认 |

**已接入的 5 大热路径**：
1. **Ingest 跨页边界消歧**：判断跨页断行是同一段落的自然续接还是新段落开始；
2. **Draft 批量多义术语消歧**：针对含多候选译法的术语，按当前批次语境一次锁定唯一译法；
3. **Draft 批量帕累托动态路由（`--decision-routing`）**：按语义复杂度将段落精准分配至 `trivial` / `standard` / `complex` / `extreme` 对应模型档位，兼顾质量与费用；
4. **QE 校准置信度持久化**：将 `qe_confidence` 写入账本，驱动审校工作台按“最不确定优先”排程人工复核；
5. **Export 多模态视觉质检自愈闭环（`--decision-visual-qa`）**：渲染完成后对页面栅格进行视觉审计 → 对异常页自动触发紧凑重排自愈 → 复审异常页并将 `before_rejected_pages` / `healed_pages` / `rejected_pages` 写入元数据。

---

## 安装指南

### 1. 源码安装（推荐 `uv`，要求 Python >= 3.12）

```bash
git clone https://github.com/kylesean/universal_book_translator.git
cd universal_book_translator

# 安装开发与核心运行依赖（已内置 pymupdf、pikepdf、uharfbuzz、sqlite-vec、fastapi 等）
uv sync --extra dev

# 或安装全量扩展（包含 docling / ocr / mcp / academic 等）
uv sync --all-extras
```

> **外部排版引擎 Typst 与 CJK 字体**：
> - `readable` 流式重排需要系统 `PATH` 中具备 `typst`（推荐 **v0.15.1**）；
> - Linux：`sudo apt-get install fonts-noto-cjk`（仓库亦支持 `scripts/fetch_fonts.py` 拉取固定校验字体）；
> - macOS：`brew install typst`；
> - 执行 `uv run ubt doctor` 一键检查 PyMuPDF、Typst、CJK 字体与本地环境就绪状态。

### 2. Docker 容器部署（开箱即用，内置 Typst 0.15.1 + Noto CJK）

```bash
# 非本机/容器模式默认 fail-closed，须先生成控制台访问令牌
echo "UBT_API_KEY=$(openssl rand -hex 24)" > .env

docker compose up -d
```

服务就绪后访问 `http://127.0.0.1:8000`（详见 [`deploy/docker/README.md`](deploy/docker/README.md)）。

---

## 部署姿势与安全模型

安全策略由代码强制执行，按部署场景分为三种姿势：

| 姿势 | 进入方式 | 网页填写 LLM Key | 网页编辑 Provider | 访问门槛 |
|------|----------|------------------|-------------------|----------|
| **本机默认** | `ubt console`（绑定 `127.0.0.1`） | 允许 | 完全可编辑 | 自动携带 `UBT_ALLOW_NO_AUTH=1`，免令牌 |
| **局域网 / 暴露** | 绑定 `0.0.0.0` 或 Docker 端口映射 | 拒绝（须写 `ubt.toml` 或环境变量） | 仅可编辑无密钥的 provider 块 | 必须设置 `UBT_API_KEY` + `UBT_ALLOWED_DIRS` + `UBT_TRUSTED_HOSTS` |
| **严格生产** | `UBT_STRICT_AUTH=1` 或 `UBT_ENV=production` | 拒绝（本机亦拒绝） | 同暴露模式 | 覆盖 `UBT_ALLOW_NO_AUTH`，强制鉴权并关闭 `/docs` 与 `/openapi.json` |

> 经由反向代理暴露时须设置 `UBT_TRUST_PROXY=1` 以正确识别客户端来源。

---

## 快速上手

### 1. 配置模型凭证

UBT 采用**单键规范（Single-Key Design）**，仅读取 `UBT_*` 环境变量或 [`ubt.toml.example`](ubt.toml.example)（不隐式窃取第三方环境变量）：

```bash
export UBT_LLM_API_KEY="sk-..."                 # 大模型 API Key
export UBT_BASE_URL="https://api.openai.com/v1" # 兼容 OpenAI / 中转网关 / vLLM / Ollama
export UBT_DRAFT_MODEL="gpt-4o-mini"            # 初翻模型
export UBT_REPAIR_MODEL="gpt-4o"                # 审校修复模型（可选）
```

底层支持 4 种原生协议：`openai-chat`、`openai-responses`、`anthropic-messages`、`gemini-native`。多提供商路由可在项目根目录 `ubt.toml` 或 `~/.config/ubt/config.toml` 中声明 `[providers.<name>]`。

---

### 2. CLI 命令行

```bash
# 1) 标准翻译（自动识别交付模式，原生 PDF 默认 1:1 原位）
uv run ubt translate book.pdf -l zh

# 2) 零成本全真演练（不消耗任何 Token，快速验证完整解析+排版链路）
uv run ubt translate book.pdf -l zh --dry-run --pages 1-3

# 3) 启用 2026 紧凑 VLM 端到端解析扫描件 / 复杂双栏 PDF（对接本地 vLLM / llama.cpp）
uv run ubt translate scan.pdf -l zh \
  --pdf-engine vlm \
  --ocr-vlm-profile ovisocr2 \
  --ocr-endpoint http://127.0.0.1:8001/v1

# 4) 开启一等公民决策控制平面（批量动态路由 + 多义词消歧 + 导出视觉质检自愈闭环）
uv run ubt translate paper.pdf -l zh \
  --decision \
  --decision-backend brier_logprob \
  --decision-base-url http://127.0.0.1:11434/v1 \
  --decision-model qwen3:8b \
  --decision-routing \
  --decision-visual-qa

# 5) 断点续跑（已通过分块绝不重复计费）
uv run ubt translate book.pdf -l zh --job-id job_<id>

# 6) 实用诊断与预检命令
uv run ubt assess book.pdf                       # 零 Token 全书预检与预算估算
uv run ubt status job_<id>                       # 查看账本进度与质量统计
uv run ubt doctor                                # 环境、PyMuPDF、Typst、字体体检
uv run python scripts/verify_sample_book.py      # 离线样书端到端编译自检
```

---

### 3. Web 控制台与审校工作台

```bash
# 生产内嵌 SPA 模式（单进程，无需 Node.js，默认 http://127.0.0.1:8000/）
uv run ubt console

# 开发热更新模式（同时启动 FastAPI :8000 与 Vite HMR :3000）
uv run ubt console --dev
```

核心页面一览：
- **新建任务向导 (`/wizard`)**：拖拽上传文档，实时预检版面风险与预算，按文档特征自适应展示交付选项；
- **任务管控台 (`/jobs/{id}`)**：实时 SSE 阶梯进度（Extract → Segment → TM → Draft → QE → Repair → Render → Visual QA），区分展示启发式通过率、LLM 语义评分与视觉自愈记录；
- **L3 人工审校工作台 (`/jobs/{id}/review`)**：
  - 支持按 **不确定度优先（Uncertainty-First）** 排序，优先审校低置信度段落；
  - 右侧 Inspector 实时展示校准置信度（`qe_confidence`）与模型路由档位（`route_tier`）；
  - 集成 KaTeX 公式渲染与行内锚点（`<fN/>`、`<bN>`）完整性检查；
  - 支持修改译文后**全书术语一键传播（Propagate）**与**零 Token 无损重排导出（Re-export）**；
- **系统与模型配置 (`/system`)**：可视化管理 Provider、路由策略、TM 资产与环境诊断。

---

### 4. MCP Server（AI Agent 协同）

```bash
uv sync --extra mcp
uv run ubt-mcp
```

在 Claude Desktop / Cursor / Antigravity 等 MCP 客户端配置 `ubt-mcp` 后，即可调用：
- 托管模式：`ubt_translate_book`、`ubt_job_status`、`ubt_cancel_job`、`ubt_assess_book`、`ubt_inspect_book`；
- Agent-Hosted 模式：`ubt_agent_prepare`、`ubt_agent_claim`、`ubt_agent_submit`、`ubt_agent_finish`。

---

## 已知边界与诚实声明

1. **特殊版式边界**：暂不支持传统中文/日文竖排排版；暂不支持擦除并翻译栅格位图插图内部嵌字；未知密码的强加密 PDF 会直接拒绝（已知密码可通过 `--pdf-password` / `UBT_PDF_PASSWORD` 提供）。
2. **默认确定性门禁 vs 显式视觉门禁**：默认导出执行确定性产物门禁（文件可读、页数一致、`/ToUnicode` 可检索、无空白页、无 U+FFFD 或锚点泄露）；像素级多模态视觉质检与自动重排自愈需显式启用 `--decision-visual-qa`（默认不上传任何页面图像至外部服务，受 `allow_page_upload` 策略约束）。
3. **语义翻译记忆嵌入模型**：`sqlite-vec` 混合 TM 默认启用零外部依赖的本地特征向量化以保证离线开箱即用；如需更高语义召回精度，可配置外部 Dense Embedding Provider。
4. **字体与外部二进制**：原生原位引擎需宿主机存在目标语言字体（建议 Noto CJK）；`readable` 流式重排依赖 `PATH` 中的 `typst` 可执行文件。

---

## 开发验证与参与贡献

详细领域术语与贡献规范请查阅 [`GLOSSARY.md`](GLOSSARY.md) 与 [`CONTRIBUTING.md`](CONTRIBUTING.md)。提交 PR 前请确认全部本地门禁通过：

```bash
uv run ruff format --check ubt tests
uv run ruff check ubt tests
uv run mypy --strict ubt tests
uv run python scripts/dump_compiler_edges.py
uv run python scripts/check_console_bundle.py
uv run python scripts/verify_sample_book.py
uv run pytest -m fast -q -n auto --dist=loadscope --cov=ubt --cov-fail-under=70
```

---

## 开源许可证

本项目基于 [MIT License](LICENSE) 开源发布。

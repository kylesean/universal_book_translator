# Third-Party Notices & License Attribution

**Universal Book Translator (UBT)** is licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [`LICENSE`](LICENSE) for the complete license text.

This document summarizes the licenses of the core runtime, vendored, build-time, and optional third-party open-source components used by UBT.

---

## Core & Optional Copyleft Dependencies

| Component | Usage in UBT | License | Source / Upstream |
| :--- | :--- | :--- | :--- |
| **PyMuPDF (MuPDF)** | Core PDF text, geometry, figure cropping, and page PNG rasterization (`pymupdf`) | `AGPL-3.0-or-later` | https://github.com/pymupdf/PyMuPDF |
| **BabelDOC** | Optional `[facsimile]` extra for 1:1 original-layout PDF overlay in an isolated subprocess sandbox | `AGPL-3.0` | https://github.com/funstory-ai/BabelDOC |

Because UBT links directly with PyMuPDF (`AGPL-3.0-or-later`) and optionally integrates with BabelDOC (`AGPL-3.0`), UBT as a whole is distributed under **`AGPL-3.0-or-later`**, including the network interaction obligations of AGPL Section 13 when operating UBT as a modified network service.

---

## Vendored & Build-Time Bundled Assets

| Component | Location | License | Source / Upstream |
| :--- | :--- | :--- | :--- |
| **MiTeX (`@local/mitex:0.2.8`)** | Vendored offline Rust/WASM LaTeX-to-Typst math package (`ubt/render/typst/packages/local/mitex/0.2.8`) | `Apache-2.0` | https://github.com/mitex-rs/mitex |
| **Google Noto Fonts** (Noto Serif/Sans CJK, Noto Serif/Sans, Noto Sans Math, JetBrains Mono / Liberation) | Digest-pinned build-time fonts fetched by `scripts/fetch_fonts.py` into `ubt/fonts/` during wheel/Docker builds | `OFL-1.1` (SIL Open Font License) | https://github.com/notofonts |

Upstream license texts for vendored MiTeX are preserved verbatim alongside the vendored files (`ubt/render/typst/packages/local/mitex/0.2.8/LICENSE`).

---

## Runtime Tools & Permissive Dependencies

| Component | Usage in UBT | License | Source / Upstream |
| :--- | :--- | :--- | :--- |
| **Typst** | External CLI binary for publication reflow PDF typesetting | `Apache-2.0` | https://github.com/typst/typst |
| **MetricX-24-Hybrid** | Optional `[qe]` extra local neural Quality Estimation model | `Apache-2.0` | https://huggingface.co/google/metricx-24-hybrid-large-v2p6 |
| **sqlite-vec** | Embedded vector similarity search for Translation Memory | `MIT` / `Apache-2.0` | https://github.com/asg017/sqlite-vec |
| **FastAPI / Pydantic / Uvicorn / HTTPX / Typer / Rich** | Core Python REST/SSE server, typed models, HTTP client, CLI | `MIT` / `BSD-3-Clause` | PyPI |
| **Model Context Protocol Python SDK (`mcp`)** | Optional `[mcp]` stdio server for external AI Agents | `MIT` | https://github.com/modelcontextprotocol/python-sdk |
| **React / Vite / Radix UI / TanStack / Zustand / KaTeX / Lucide** | Web Operator Console (`web/`) | `MIT` / `ISC` | npm |

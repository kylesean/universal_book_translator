"""Optional BabelDOC (AGPL-3.0) facsimile PDF layout-preserving engine adapter.

BabelDOC is an optional extra (``uv sync --extra facsimile``) so core UBT stays
lightweight and installs in seconds.  When installed, this module provides both:

1. **Single-source canonical IL extraction** (``extract_babeldoc_paragraphs``):
   extracts BabelDOC's exact canonical paragraph stream at ingest time so UBT
   translates the exact same segments BabelDOC will render — eliminating
   split-brain alignment drift (100% O(1) exact-key hit rate).
2. **Isolated-subprocess facsimile export** (``compile_facsimile_pdf``):
   overlays UBT's verified translations onto the original PDF layout inside an
   isolated child process (preventing native crashes/OOM from affecting API/MCP
   servers and returning 100% of ONNX/Rust heap memory on exit).
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ubt.core.exceptions import DocumentParseError
from ubt.ir import Document
from ubt.render.facsimile.matcher import MatchStats, UbtTranslationIndex
from ubt.render.facsimile.sandbox import FacsimileSandboxError, run_sandbox_command

logger = logging.getLogger(__name__)

FACSIMILE_INSTALL_HINT = (
    "BabelDOC facsimile engine is not installed. "
    "Install the optional extra with: uv sync --extra facsimile "
    "(or pip install 'universal-book-translator[facsimile]')"
)

_BABELDOC_LANG_MAP: dict[str, str] = {
    "zh": "zh",
    "zh-cn": "zh-CN",
    "zh-hans": "zh-CN",
    "zh-tw": "zh-TW",
    "zh-hant": "zh-TW",
    "zh-hk": "zh-TW",
    "en": "en",
    "ja": "ja",
    "ko": "ko",
    "de": "de",
    "fr": "fr",
    "es": "es",
    "ru": "ru",
    "pt": "pt",
    "it": "it",
    "ar": "ar",
}


class FacsimileNotInstalledError(DocumentParseError):
    """Raised when ``facsimile`` layout is requested without the optional BabelDOC extra."""


def babeldoc_available() -> bool:
    """Return True when the optional ``babeldoc`` Python package is importable."""
    return importlib.util.find_spec("babeldoc") is not None


def babeldoc_version() -> str | None:
    """Return installed BabelDOC package version, or ``None`` if unavailable."""
    if not babeldoc_available():
        return None
    for dist_name in ("BabelDOC", "babeldoc"):
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "installed"


def normalize_babeldoc_lang(lang: str | None, *, default: str = "en") -> str:
    """Normalize a BCP-47/UBT language code to BabelDOC's expected tag."""
    if not lang or not lang.strip() or lang.strip().lower() == "auto":
        return default
    key = lang.strip().lower().replace("_", "-")
    if key in _BABELDOC_LANG_MAP:
        return _BABELDOC_LANG_MAP[key]
    base = key.split("-")[0]
    return _BABELDOC_LANG_MAP.get(base, key)


def _validate_pdf_source(source_pdf: Path) -> Path:
    src = Path(source_pdf).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Original source PDF not found for facsimile export: {src}")
    is_pdf = src.suffix.lower() == ".pdf"
    if not is_pdf:
        with src.open("rb") as fh:
            is_pdf = fh.read(5) == b"%PDF-"
    if not is_pdf:
        raise ValueError(
            f"Facsimile PDF export requires a PDF source document (got {src.suffix!r})"
        )
    return src


def _ensure_pdf_extension(source_pdf: Path, work_dir: Path) -> Path:
    """Ensure BabelDOC receives a ``.pdf`` filename even for extensionless arXiv PDFs."""
    if source_pdf.suffix.lower() == ".pdf":
        return source_pdf
    link_path = work_dir / f"{source_pdf.name}.pdf"
    if not link_path.exists():
        try:
            link_path.symlink_to(source_pdf)
        except OSError:
            shutil.copyfile(source_pdf, link_path)
    return link_path


def _estimate_sandbox_timeout(source_pdf: Path, pages: str | None) -> float:
    """Compute a generous per-job timeout based on PDF page count."""
    page_count = 20
    try:
        import pymupdf

        with pymupdf.open(str(source_pdf)) as doc:
            page_count = max(1, int(len(doc)))
    except Exception:  # noqa: BLE001
        pass
    if pages:
        # Rough upper bound when explicit page subset is requested
        page_count = min(page_count, max(5, pages.count(",") + 10))
    return float(min(3600.0, max(240.0, page_count * 18.0)))


def _select_babeldoc_artifact(result: Any, *, bilingual: bool) -> Path | None:
    """Pick the best produced PDF path from a BabelDOC ``TranslateResult``."""
    attrs = (
        ("no_watermark_dual_pdf_path", "dual_pdf_path")
        if bilingual
        else ("no_watermark_mono_pdf_path", "mono_pdf_path")
    )
    for attr in attrs:
        val = getattr(result, attr, None)
        if val is not None:
            candidate = Path(val)
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
    return None


def _is_parser_resource_limit_error(exc: BaseException) -> bool:
    return type(exc).__name__ == "ParserResourceLimitError" or (
        "max_reference_expansion_amplification" in str(exc)
    )


def _extract_babeldoc_native(
    *,
    source_pdf: Path,
    lang_in: str,
    lang_out: str,
    pages: str | None,
    work_dir: Path,
    out_dir: Path,
) -> tuple[list[str], bool]:
    """Extract BabelDOC's canonical ordered paragraph stream without writing a PDF."""
    from babeldoc.docvision.base_doclayout import DocLayoutModel
    from babeldoc.format.pdf import high_level
    from babeldoc.format.pdf.translation_config import (
        TranslationConfig,
        WatermarkOutputMode,
    )
    from babeldoc.translator.translator import BaseTranslator

    effective_pdf = _ensure_pdf_extension(source_pdf, work_dir)
    collected: list[str] = []

    class _UbtParagraphCollector(BaseTranslator):  # type: ignore[misc]
        name = "ubt_collect"

        def __init__(self, src_lang: str, trg_lang: str) -> None:
            super().__init__(src_lang, trg_lang, ignore_cache=True)
            self.model = "ubt-ast"

        def do_llm_translate(
            self, text: Any, rate_limit_params: dict[str, Any] | None = None
        ) -> str:
            del text, rate_limit_params
            raise NotImplementedError

        def do_translate(self, text: str, rate_limit_params: dict[str, Any] | None = None) -> str:
            del rate_limit_params
            collected.append(text)
            return text

    high_level.init()
    doc_layout_model = DocLayoutModel.load_available()
    translator = _UbtParagraphCollector(lang_in, lang_out)

    config_kwargs: dict[str, Any] = {
        "translator": translator,
        "input_file": effective_pdf,
        "lang_in": lang_in,
        "lang_out": lang_out,
        "doc_layout_model": doc_layout_model,
        "output_dir": out_dir,
        "working_dir": work_dir,
        "pages": pages,
        "no_dual": True,
        "no_mono": True,
        "qps": 100,
        "use_rich_pbar": False,
        "disable_rich_text_translate": True,
        "watermark_output_mode": WatermarkOutputMode.NoWatermark,
        "auto_extract_glossary": False,
        "save_auto_extracted_glossary": False,
        "only_include_translated_page": bool(pages),
        "deterministic_output": True,
    }

    used_relaxed = False
    try:
        high_level.translate(TranslationConfig(**config_kwargs))
    except RuntimeError as exc:
        if _is_parser_resource_limit_error(exc):
            logger.warning(
                "BabelDOC IL extraction hit parser resource limit on %s (%s); retrying with relaxed limits",
                source_pdf.name,
                exc,
            )
            collected.clear()
            used_relaxed = True
            config_kwargs["disable_parser_resource_limits"] = True
            high_level.translate(TranslationConfig(**config_kwargs))
        else:
            raise
    return collected, used_relaxed


def extract_babeldoc_paragraphs(
    source_pdf: Path,
    *,
    lang_in: str = "en",
    lang_out: str = "zh",
    pages: str | None = None,
    use_sandbox: bool = True,
    timeout_s: float | None = None,
    _runner: Callable[..., list[str]] | None = None,
) -> list[str]:
    """Extract BabelDOC's canonical ordered paragraphs for single-source facsimile ingest."""
    src = _validate_pdf_source(source_pdf)
    norm_in = normalize_babeldoc_lang(lang_in, default="en")
    norm_out = normalize_babeldoc_lang(lang_out, default="zh")

    if _runner is not None:
        return list(_runner(source_pdf=src, lang_in=norm_in, lang_out=norm_out, pages=pages))

    if not babeldoc_available():
        raise FacsimileNotInstalledError(FACSIMILE_INSTALL_HINT)

    if use_sandbox:
        eff_timeout = timeout_s or _estimate_sandbox_timeout(src, pages)
        resp = run_sandbox_command(
            "extract",
            {
                "source_pdf": str(src),
                "lang_in": norm_in,
                "lang_out": norm_out,
                "pages": pages,
            },
            timeout_s=eff_timeout,
        )
        raw_paras = resp.get("paragraphs")
        if not isinstance(raw_paras, list):
            raise FacsimileSandboxError("BabelDOC sandbox extract returned invalid paragraph list")
        return [str(p) for p in raw_paras]

    with tempfile.TemporaryDirectory(prefix="ubt_babeldoc_extract_") as tmp_dir:
        work_dir = Path(tmp_dir) / "work"
        out_dir = Path(tmp_dir) / "out"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        paragraphs, _relaxed = _extract_babeldoc_native(
            source_pdf=src,
            lang_in=norm_in,
            lang_out=norm_out,
            pages=pages,
            work_dir=work_dir,
            out_dir=out_dir,
        )
        return paragraphs


def _run_babeldoc_native(
    *,
    source_pdf: Path,
    lang_in: str,
    lang_out: str,
    index: UbtTranslationIndex,
    bilingual: bool,
    pages: str | None,
    font_family: str | None,
    work_dir: Path,
    out_dir: Path,
) -> Path:
    """Invoke BabelDOC 0.8+ high_level.translate using UBT's in-memory translator."""
    from babeldoc.docvision.base_doclayout import DocLayoutModel
    from babeldoc.format.pdf import high_level
    from babeldoc.format.pdf.translation_config import (
        TranslationConfig,
        WatermarkOutputMode,
    )
    from babeldoc.translator.translator import BaseTranslator

    effective_pdf = _ensure_pdf_extension(source_pdf, work_dir)

    class _UbtMemoryTranslator(BaseTranslator):  # type: ignore[misc]
        # BabelDOC TranslationCache schema enforces max_length=20 on name.
        name = "ubt_memory"

        def __init__(self, src_lang: str, trg_lang: str) -> None:
            super().__init__(src_lang, trg_lang, ignore_cache=True)
            self.model = "ubt-ast"

        def do_llm_translate(
            self, text: Any, rate_limit_params: dict[str, Any] | None = None
        ) -> str:
            # Raising NotImplementedError signals BabelDOC's RustTranslatorService
            # to dispatch clean paragraph text directly to do_translate().
            del text, rate_limit_params
            raise NotImplementedError

        def do_translate(self, text: str, rate_limit_params: dict[str, Any] | None = None) -> str:
            del rate_limit_params
            return index.lookup(text)

    high_level.init()
    doc_layout_model = DocLayoutModel.load_available()
    translator = _UbtMemoryTranslator(lang_in, lang_out)

    config_kwargs: dict[str, Any] = {
        "translator": translator,
        "input_file": effective_pdf,
        "lang_in": lang_in,
        "lang_out": lang_out,
        "doc_layout_model": doc_layout_model,
        "output_dir": out_dir,
        "working_dir": work_dir,
        "pages": pages,
        "no_dual": not bilingual,
        "no_mono": bilingual,
        "qps": 100,
        "use_rich_pbar": False,
        "disable_rich_text_translate": True,
        "watermark_output_mode": WatermarkOutputMode.NoWatermark,
        "auto_extract_glossary": False,
        "save_auto_extracted_glossary": False,
        "only_include_translated_page": bool(pages),
        "deterministic_output": True,
    }
    if font_family and font_family.strip():
        config_kwargs["primary_font_family"] = font_family.strip()

    config = TranslationConfig(**config_kwargs)
    try:
        result = high_level.translate(config)
    except RuntimeError as exc:
        # BabelDOC 0.7+/0.8+ Rust parser guards against high-amplification Form XObject graphs
        # (e.g. scientific matplotlib/TikZ plots repeating hundreds of marker XObjects).
        # Retry once with parser resource limits relaxed for legitimate local academic PDFs.
        if _is_parser_resource_limit_error(exc):
            logger.warning(
                "BabelDOC hit parser resource limit on %s (%s); retrying with relaxed parser limits",
                source_pdf.name,
                exc,
            )
            config_kwargs["disable_parser_resource_limits"] = True
            result = high_level.translate(TranslationConfig(**config_kwargs))
        else:
            raise
    produced = _select_babeldoc_artifact(result, bilingual=bilingual)
    if produced is None:
        kind = "bilingual" if bilingual else "mono"
        raise DocumentParseError(
            f"BabelDOC finished without producing a {kind} PDF for {source_pdf.name}"
        )
    return produced


def compile_facsimile_pdf(
    source_pdf: Path,
    document: Document,
    translations: dict[str, str],
    output_path: Path,
    *,
    target_lang: str,
    bilingual: bool = False,
    pages: str | None = None,
    font_family: str | None = None,
    fallback_translator: Callable[[str], str] | None = None,
    use_sandbox: bool = True,
    timeout_s: float | None = None,
    _runner: Callable[..., Path] | None = None,
) -> tuple[Path, MatchStats]:
    """Export a layout-preserving facsimile PDF via BabelDOC using UBT's translations.

    By default executes inside an isolated child subprocess (``use_sandbox=True``)
    unless a custom ``_runner`` or Python ``fallback_translator`` callback is provided.
    Returns ``(written_output_path, match_stats)``.
    """
    src = _validate_pdf_source(source_pdf)

    if _runner is None and not babeldoc_available():
        raise FacsimileNotInstalledError(FACSIMILE_INSTALL_HINT)

    lang_in = normalize_babeldoc_lang(document.source_lang, default="en")
    lang_out = normalize_babeldoc_lang(target_lang, default="zh")

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Run inside isolated subprocess when no in-process callback/mock is injected
    if use_sandbox and _runner is None and fallback_translator is None:
        eff_timeout = timeout_s or _estimate_sandbox_timeout(src, pages)
        resp = run_sandbox_command(
            "compile",
            {
                "source_pdf": str(src),
                "document_json": document.model_dump_json(),
                "translations": dict(translations),
                "output_path": str(out),
                "lang_in": lang_in,
                "lang_out": lang_out,
                "bilingual": bilingual,
                "pages": pages,
                "font_family": font_family,
            },
            timeout_s=eff_timeout,
        )
        stats = MatchStats.from_dict(resp.get("stats") or {})
        if not out.is_file() or out.stat().st_size == 0:
            raise FacsimileSandboxError(f"Sandbox facsimile compile produced missing output: {out}")
        logger.info(
            "BabelDOC sandbox facsimile (%s) matched %d/%d (%.1f%%: canonical=%d exact=%d alnum=%d composite=%d fuzzy=%d miss=%d) in %.1fs",
            "bilingual" if bilingual else "mono",
            stats.matched_queries,
            stats.total_queries,
            stats.hit_rate * 100.0,
            stats.canonical_exact_hits,
            stats.exact_hits,
            stats.alnum_hits,
            stats.composite_hits,
            stats.fuzzy_hits,
            stats.misses,
            float(resp.get("elapsed_s", 0.0)),
        )
        return out, stats

    index = UbtTranslationIndex(
        document,
        translations,
        fallback_fn=fallback_translator,
    )
    runner = _runner or _run_babeldoc_native
    with tempfile.TemporaryDirectory(prefix="ubt_babeldoc_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        work_dir = tmp_root / "work"
        out_dir = tmp_root / "out"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        produced = runner(
            source_pdf=src,
            lang_in=lang_in,
            lang_out=lang_out,
            index=index,
            bilingual=bilingual,
            pages=pages,
            font_family=font_family,
            work_dir=work_dir,
            out_dir=out_dir,
        )
        produced_path = Path(produced).resolve()
        if not produced_path.is_file() or produced_path.stat().st_size == 0:
            raise DocumentParseError(
                f"Facsimile PDF engine produced empty or missing output: {produced_path}"
            )
        shutil.copyfile(produced_path, out)

    logger.info(
        "BabelDOC facsimile export (%s) matched %d/%d paragraphs (%.1f%%: canonical=%d exact=%d alnum=%d composite=%d fuzzy=%d miss=%d)",
        "bilingual" if bilingual else "mono",
        index.stats.matched_queries,
        index.stats.total_queries,
        index.stats.hit_rate * 100.0,
        index.stats.canonical_exact_hits,
        index.stats.exact_hits,
        index.stats.alnum_hits,
        index.stats.composite_hits,
        index.stats.fuzzy_hits,
        index.stats.misses,
    )
    return out, index.stats


__all__ = [
    "FACSIMILE_INSTALL_HINT",
    "FacsimileNotInstalledError",
    "FacsimileSandboxError",
    "babeldoc_available",
    "babeldoc_version",
    "compile_facsimile_pdf",
    "extract_babeldoc_paragraphs",
    "normalize_babeldoc_lang",
]

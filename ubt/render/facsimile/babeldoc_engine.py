"""Optional BabelDOC (AGPL-3.0) facsimile PDF layout-preserving engine adapter.

BabelDOC is an optional extra (``uv sync --extra facsimile``) so core UBT stays
lightweight and installs in seconds.  When installed, this module overlays UBT's
verified translations directly onto the original PDF layout — producing either:

- ``facsimile``: single-language translated PDF preserving 1:1 original layout,
  vector charts, tables, and formulas.
- ``facsimile-bilingual``: side-by-side bilingual PDF pairing original and
  translated pages.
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
        "input_file": source_pdf,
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
        if type(exc).__name__ == "ParserResourceLimitError" or (
            "max_reference_expansion_amplification" in str(exc)
        ):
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
    _runner: Callable[..., Path] | None = None,
) -> tuple[Path, MatchStats]:
    """Export a layout-preserving facsimile PDF via BabelDOC using UBT's translations.

    Returns ``(written_output_path, match_stats)``.
    """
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

    if _runner is None and not babeldoc_available():
        raise DocumentParseError(FACSIMILE_INSTALL_HINT)

    index = UbtTranslationIndex(
        document,
        translations,
        fallback_fn=fallback_translator,
    )
    lang_in = normalize_babeldoc_lang(document.source_lang, default="en")
    lang_out = normalize_babeldoc_lang(target_lang, default="zh")

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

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
        "BabelDOC facsimile export (%s) matched %d/%d paragraphs (%.1f%%: exact=%d alnum=%d composite=%d fuzzy=%d miss=%d)",
        "bilingual" if bilingual else "mono",
        index.stats.matched_queries,
        index.stats.total_queries,
        index.stats.hit_rate * 100.0,
        index.stats.exact_hits,
        index.stats.alnum_hits,
        index.stats.composite_hits,
        index.stats.fuzzy_hits,
        index.stats.misses,
    )
    return out, index.stats


__all__ = [
    "FACSIMILE_INSTALL_HINT",
    "babeldoc_available",
    "babeldoc_version",
    "compile_facsimile_pdf",
    "normalize_babeldoc_lang",
]

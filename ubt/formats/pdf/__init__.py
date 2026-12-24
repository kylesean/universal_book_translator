"""UBT v2 PDF FormatCodec package."""

from ubt.formats.pdf.codec import PdfCodec
from ubt.formats.pdf.stitcher import stitch_cross_page_blocks
from ubt.formats.pdf.vlm_driver import (
    StructuredVlmDriver,
    VlmPreset,
    html_table_to_gfm,
    resolve_vlm_preset,
)

__all__ = [
    "PdfCodec",
    "StructuredVlmDriver",
    "VlmPreset",
    "html_table_to_gfm",
    "resolve_vlm_preset",
    "stitch_cross_page_blocks",
]

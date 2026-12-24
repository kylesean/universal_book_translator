"""Content-addressed binary asset store for UBT v2.

Every external binary asset (PDF figure crops, EPUB/DOCX/HTML images, SVGs) is
ingested once into ``<root>/<sha256[:2]>/<sha256>.<ext>`` and referenced in the
immutable Document AST strictly via :class:`AssetRef`.

Renderers never accept arbitrary filesystem paths or ``assets_root=None``
fallbacks: every asset lookup resolves exclusively inside ``BlobStore.root``
by validated SHA-256 digest and allowlisted extension.
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path

from defusedxml import ElementTree as SafeET
from pydantic import BaseModel, ConfigDict, Field

from ubt.core.text_decode import decode_markup

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UNSAFE_SVG_TAGS: frozenset[str] = frozenset(
    {"script", "foreignobject", "iframe", "object", "embed", "applet", "handler"}
)
_UNSAFE_SVG_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b|<\?\s*xml-stylesheet\b", re.IGNORECASE)
_UNSAFE_URI_RE = re.compile(
    r"^\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*(?:text/html|image/svg))",
    re.IGNORECASE,
)


def _local_xml_name(name: str) -> str:
    if "}" in name:
        name = name.rsplit("}", 1)[-1]
    if ":" in name:
        name = name.rsplit(":", 1)[-1]
    return name.strip().lower()


def _assert_safe_svg(data: bytes) -> None:
    """Parse SVG with defusedxml and reject scripts, handlers, DTDs, and unsafe URIs."""
    decoded = decode_markup(data)
    if _UNSAFE_SVG_DECL_RE.search(decoded):
        raise ValueError("Unsafe SVG asset rejected (contains DTD, entity, or xml-stylesheet PI)")
    try:
        root = SafeET.fromstring(decoded.encode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Unsafe or malformed SVG asset rejected: {exc}") from exc
    for elem in root.iter():
        if _local_xml_name(str(elem.tag)) in _UNSAFE_SVG_TAGS:
            raise ValueError(
                "Unsafe SVG asset rejected (contains script, foreignObject, or active tag)"
            )
        for attr_name, attr_val in elem.attrib.items():
            local_attr = _local_xml_name(str(attr_name))
            if local_attr.startswith("on") and len(local_attr) > 2:
                raise ValueError(
                    f"Unsafe SVG asset rejected (contains event handler {local_attr!r})"
                )
            compact_val = re.sub(r"[\x00-\x20]+", "", str(attr_val))
            if _UNSAFE_URI_RE.match(compact_val):
                raise ValueError("Unsafe SVG asset rejected (contains executable URI)")
            if local_attr == "href" and compact_val.lower().startswith(("http://", "https://")):
                raise ValueError("Unsafe SVG asset rejected (contains external href)")


#: Allowlisted media types and canonical file extensions for book assets.
MEDIA_TYPE_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/svg+xml": "svg",
}

EXT_TO_MEDIA_TYPE: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "svg": "image/svg+xml",
}

#: Hard per-asset cap (50 MiB) to prevent memory/disk exhaustion from malformed inputs.
MAX_BLOB_BYTES: int = 50 * 1024 * 1024


class AssetRef(BaseModel):
    """Immutable reference to a content-addressed asset inside a :class:`BlobStore`."""

    model_config = ConfigDict(frozen=True)

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str
    ext: str
    width_px: int | None = None
    height_px: int | None = None
    alt: str = ""


class BlobStore:
    """Job-scoped content-addressed store under ``<job_dir>/blobs/``."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def put_bytes(
        self,
        data: bytes,
        *,
        media_type: str | None = None,
        ext: str | None = None,
        width_px: int | None = None,
        height_px: int | None = None,
        alt: str = "",
    ) -> AssetRef:
        """Validate, hash, and atomically persist ``data`` into the store."""
        if not data:
            raise ValueError("Cannot store empty asset payload")
        if len(data) > MAX_BLOB_BYTES:
            raise ValueError(f"Asset payload ({len(data)} bytes) exceeds {MAX_BLOB_BYTES} byte cap")

        resolved_ext, resolved_media = self._resolve_type(media_type=media_type, ext=ext)
        if resolved_ext == "svg":
            _assert_safe_svg(data)
        digest = hashlib.sha256(data).hexdigest()
        target = self._path_for(digest, resolved_ext)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(f".{resolved_ext}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            try:
                tmp.write_bytes(data)
                tmp.replace(target)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise

        return AssetRef(
            sha256=digest,
            media_type=resolved_media,
            ext=resolved_ext,
            width_px=width_px,
            height_px=height_px,
            alt=alt,
        )

    def resolve(self, ref: AssetRef) -> Path:
        """Return the validated absolute path for ``ref`` inside this store."""
        if not _SHA256_RE.fullmatch(ref.sha256):
            raise ValueError(f"Invalid asset sha256: {ref.sha256!r}")
        clean_ext = ref.ext.lstrip(".").lower()
        if clean_ext not in EXT_TO_MEDIA_TYPE:
            raise ValueError(f"Unsupported asset extension: {ref.ext!r}")
        if ref.media_type.lower() not in MEDIA_TYPE_TO_EXT:
            raise ValueError(f"Unsupported asset media_type: {ref.media_type!r}")
        candidate = self._path_for(ref.sha256, clean_ext).resolve()
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            raise ValueError(f"Asset path escapes blob store root: {candidate}") from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Asset missing from blob store: {ref.sha256}.{clean_ext}")
        return candidate

    def read_bytes(self, ref: AssetRef) -> bytes:
        """Read the raw bytes of ``ref`` from the store."""
        return self.resolve(ref).read_bytes()

    def exists(self, ref: AssetRef) -> bool:
        """True when ``ref`` is present and valid in the store."""
        try:
            self.resolve(ref)
        except (ValueError, FileNotFoundError):
            return False
        return True

    def _path_for(self, digest: str, ext: str) -> Path:
        return self._root / digest[:2] / f"{digest}.{ext}"

    @staticmethod
    def _resolve_type(
        *,
        media_type: str | None,
        ext: str | None,
    ) -> tuple[str, str]:
        if media_type is not None:
            norm_media = media_type.split(";", 1)[0].strip().lower()
            mapped_ext = MEDIA_TYPE_TO_EXT.get(norm_media)
            if mapped_ext is None:
                raise ValueError(f"Unsupported asset media type: {media_type!r}")
            return mapped_ext, norm_media
        if ext is not None:
            clean_ext = ext.lstrip(".").lower()
            mapped_media = EXT_TO_MEDIA_TYPE.get(clean_ext)
            if mapped_media is None:
                raise ValueError(f"Unsupported asset extension: {ext!r}")
            canonical_ext = MEDIA_TYPE_TO_EXT[mapped_media]
            return canonical_ext, mapped_media
        raise ValueError("Either media_type or ext must be provided")


__all__ = [
    "AssetRef",
    "BlobStore",
    "EXT_TO_MEDIA_TYPE",
    "MAX_BLOB_BYTES",
    "MEDIA_TYPE_TO_EXT",
]

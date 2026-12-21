"""Deterministic zero-model local text vectorization for sqlite-vec Fuzzy TM.

Projects normalized word unigrams, word bigrams, and character trigrams into an
L2-normalized 256-dimensional float32 vector via signed feature hashing
(``blake2b``). Works identically for Latin, CJK, and mixed academic prose with
zero external ML dependencies or network calls.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct

TM_VEC_DIM: int = 256
_PACK_FMT = f"<{TM_VEC_DIM}f"
_WORD_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _add_feature(vec: list[float], feature: str, weight: float) -> None:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest()
    raw = int.from_bytes(digest, "little")
    bucket = raw & (TM_VEC_DIM - 1)
    sign = 1.0 if ((raw >> 8) & 1) == 0 else -1.0
    vec[bucket] += sign * weight


def embed_text_vector(text: str) -> list[float]:
    """Compute an L2-normalized ``TM_VEC_DIM``-d float vector for ``text``."""
    norm = _WS_RE.sub(" ", text.strip().lower())
    vec = [0.0] * TM_VEC_DIM
    if not norm:
        return vec

    words = _WORD_RE.findall(norm)
    for w in words:
        _add_feature(vec, f"w:{w}", 2.0)
    for i in range(len(words) - 1):
        _add_feature(vec, f"b:{words[i]}_{words[i + 1]}", 1.5)

    # Character trigrams capture morphology, CJK phrases, and punctuation-adjacent terms
    padded = f" {norm} "
    for i in range(max(0, len(padded) - 2)):
        gram = padded[i : i + 3]
        if gram.strip():
            _add_feature(vec, f"c:{gram}", 1.0)

    mag = math.sqrt(sum(v * v for v in vec))
    if mag > 0.0:
        inv = 1.0 / mag
        vec = [v * inv for v in vec]
    return vec


def embed_text_bytes(text: str) -> bytes:
    """Serialize :func:`embed_text_vector` to little-endian float32 bytes for sqlite-vec."""
    return struct.pack(_PACK_FMT, *embed_text_vector(text))


__all__ = ["TM_VEC_DIM", "embed_text_bytes", "embed_text_vector"]

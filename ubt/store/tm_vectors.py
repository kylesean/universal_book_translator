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
from collections import Counter
from functools import lru_cache

TM_VEC_DIM: int = 256
_PACK_FMT = f"<{TM_VEC_DIM}f"
_PACKER = struct.Struct(_PACK_FMT)
_MASK = TM_VEC_DIM - 1
_WORD_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


@lru_cache(maxsize=16384)
def _hash_feature(feature: str) -> tuple[int, float]:
    """Return ``(bucket, sign)`` for a feature string (cached across documents)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest()
    raw = int.from_bytes(digest, "little")
    return raw & _MASK, (1.0 if ((raw >> 8) & 1) == 0 else -1.0)


@lru_cache(maxsize=2048)
def _embed_text_tuple(text: str) -> tuple[float, ...]:
    norm = _WS_RE.sub(" ", text.strip().lower())
    if not norm:
        return (0.0,) * TM_VEC_DIM

    vec = [0.0] * TM_VEC_DIM
    hash_feat = _hash_feature

    words = _WORD_RE.findall(norm)
    if words:
        for w, cnt in Counter(words).items():
            bucket, sign = hash_feat(f"w:{w}")
            vec[bucket] += sign * (2.0 * cnt)
        if len(words) > 1:
            bigrams = Counter(f"b:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
            for bg, cnt in bigrams.items():
                bucket, sign = hash_feat(bg)
                vec[bucket] += sign * (1.5 * cnt)

    # Character trigrams capture morphology, CJK phrases, and punctuation-adjacent terms
    padded = f" {norm} "
    n_grams = len(padded) - 2
    if n_grams > 0:
        trigrams = Counter(padded[i : i + 3] for i in range(n_grams))
        for gram, cnt in trigrams.items():
            if gram.strip():
                bucket, sign = hash_feat(f"c:{gram}")
                vec[bucket] += sign * float(cnt)

    mag = math.sqrt(sum(v * v for v in vec))
    if mag > 0.0:
        inv = 1.0 / mag
        return tuple(v * inv for v in vec)
    return tuple(vec)


def embed_text_vector(text: str) -> list[float]:
    """Compute an L2-normalized ``TM_VEC_DIM``-d float vector for ``text``."""
    return list(_embed_text_tuple(text))


@lru_cache(maxsize=2048)
def embed_text_bytes(text: str) -> bytes:
    """Serialize :func:`embed_text_vector` to little-endian float32 bytes for sqlite-vec."""
    return _PACKER.pack(*_embed_text_tuple(text))


__all__ = ["TM_VEC_DIM", "embed_text_bytes", "embed_text_vector"]

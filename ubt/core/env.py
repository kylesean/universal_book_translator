"""Subprocess environment sanitizer for UBT external binary invocations.

Lives in ``core`` (leaf layer, stdlib-only) so any renderer or tool runner can
strip parent credentials before spawning third-party binaries such as ``typst``.
"""

from __future__ import annotations

import os

#: Substrings that mark an environment variable as a credential.
_SECRET_ENV_MARKERS = (
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
    "SIGNING_KEY",
    "ENCRYPTION_KEY",
    "SECRET",
)

#: Exact names or suffixes that mark an environment variable as a credential.
_SECRET_ENV_EXACT = frozenset({"PGPASSWORD", "DATABASE_URL", "REDIS_URL"})
_SECRET_ENV_SUFFIXES = ("_SECRET", "_PASSWORD", "_PASSWD", "_CREDENTIALS", "_TOKEN")

#: Credentials a *child* legitimately needs only when explicitly opted in.
_HF_TOKEN_NAMES = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})


def _is_secret_env_name(name: str, *, allow_hf_token: bool = False) -> bool:
    """Whether ``name`` looks like a credential this process should not leak."""
    upper = name.upper()
    if allow_hf_token and upper in _HF_TOKEN_NAMES:
        return False
    if upper in _SECRET_ENV_EXACT:
        return True
    return any(marker in upper for marker in _SECRET_ENV_MARKERS) or upper.endswith(
        _SECRET_ENV_SUFFIXES
    )


def subprocess_env(*, allow_hf_token: bool = False) -> dict[str, str]:
    """``os.environ`` minus credential-shaped variables.

    External binaries (such as ``typst``) receive PATH/HOME/XDG_*/fontconfig
    without parent API keys, passwords, database URLs, or tokens. Pass
    ``allow_hf_token=True`` only for tools that genuinely need HuggingFace
    download credentials.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not _is_secret_env_name(name, allow_hf_token=allow_hf_token)
    }

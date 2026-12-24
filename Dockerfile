# syntax=docker/dockerfile:1
# Universal Book Translator (UBT) — Multi-Stage Production Container
# Stage 1: Build React Console (web/dist)
# Stage 2: Build Python wheel + pinned Typst binary
# Stage 3: Minimal non-root runtime with Noto CJK fonts

# ==============================================================================
# Stage 1: Frontend Console Builder
# ==============================================================================
FROM oven/bun:1-slim AS web-builder

WORKDIR /web
COPY web/package.json web/bun.lock /web/
RUN bun install --frozen-lockfile
COPY web /web
RUN bun run build

# ==============================================================================
# Stage 2: Python & Typst Builder
# ==============================================================================
FROM python:3.12-slim-bookworm AS builder

ARG TARGETARCH
ARG TYPST_VERSION="0.15.1"
ARG TYPST_AMD64_SHA256="a6d077d0a95eed5a2eba715b2dae06be954f624ccbf85758a03f389ded33118c"
ARG TYPST_ARM64_SHA256="5aa8d74a3d906e60ea12a66ac2f37f8eef1b14cbad7182a745e393a10c23dcee"

ENV DEBIAN_FRONTEND=noninteractive \
    UV_INSTALL_DIR="/usr/local/bin" \
    UV_LINK_MODE=copy

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    xz-utils \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.1 /uv /usr/local/bin/uv

RUN set -eux; \
    if [ "${TARGETARCH}" = "arm64" ]; then \
        TYPST_ARCH="aarch64"; \
        TYPST_SHA256="${TYPST_ARM64_SHA256}"; \
    else \
        TYPST_ARCH="x86_64"; \
        TYPST_SHA256="${TYPST_AMD64_SHA256}"; \
    fi; \
    ARCHIVE="typst-${TYPST_ARCH}-unknown-linux-musl.tar.xz"; \
    curl --proto '=https' --tlsv1.2 -fsSL \
        "https://github.com/typst/typst/releases/download/v${TYPST_VERSION}/${ARCHIVE}" \
        -o "/tmp/${ARCHIVE}"; \
    echo "${TYPST_SHA256}  /tmp/${ARCHIVE}" | sha256sum -c -; \
    tar -xJf "/tmp/${ARCHIVE}" -C /tmp; \
    install -m 755 "/tmp/typst-${TYPST_ARCH}-unknown-linux-musl/typst" /usr/local/bin/typst; \
    /usr/local/bin/typst --version; \
    rm -rf "/tmp/${ARCHIVE}" "/tmp/typst-${TYPST_ARCH}-unknown-linux-musl"

ENV VIRTUAL_ENV=/opt/venv
RUN uv venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY pyproject.toml uv.lock README.md hatch_build.py /build/
COPY ubt /build/ubt
COPY --from=web-builder /web/dist /build/web/dist

RUN cd /build && uv export --frozen --no-dev --extra mcp --no-emit-project -o /tmp/requirements.txt \
    && uv pip install --no-cache-dir -r /tmp/requirements.txt \
    && uv pip install --no-cache-dir --no-deps /build \
    && rm -f /tmp/requirements.txt

# ==============================================================================
# Stage 3: Runtime
# ==============================================================================
FROM python:3.12-slim-bookworm AS runtime

LABEL org.opencontainers.image.title="Universal Book Translator" \
      org.opencontainers.image.description="Book & long-form document translation compiler with Typst typesetting and MCP Agent protocol" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    UBT_DATA_DIR="/data" \
    UBT_ALLOWED_DIRS="/data" \
    UBT_API_HOST="0.0.0.0" \
    UBT_API_PORT="8000"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-cjk \
    fonts-noto-core \
    fontconfig \
    curl \
    ca-certificates \
    && fc-cache -f -v \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/typst /usr/local/bin/typst
COPY --from=builder /opt/venv /opt/venv

RUN useradd --create-home --uid 10001 --shell /bin/bash ubt \
    && mkdir -p /data \
    && chown -R ubt:ubt /data /app /home/ubt

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/system/health || exit 1

USER ubt

# Note: non-loopback binding enforces Security-by-Default; pass -e UBT_API_TOKEN=... at runtime.
# Uses UBT_API_HOST / UBT_API_PORT from ENV (overridable via `docker run -e`).
CMD ["ubt", "serve"]

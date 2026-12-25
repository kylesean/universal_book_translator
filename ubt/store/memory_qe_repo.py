"""Providers, Book Memory, QE Scores, Events, and Artifacts repository mixin."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from ubt.store.models import (
    ArtifactRecord,
    BookMemoryRecord,
    BookMemorySource,
    EntityEntry,
    EventRecord,
    JobSummary,
    ProviderRecord,
    ProviderRole,
    ProviderSecretRecord,
    QeScoreRecord,
    QeSummary,
)
from ubt.store.schema import (
    _row_to_artifact,
    _row_to_book_memory,
    _row_to_event,
    _row_to_job,
    _row_to_job_usage,
    _row_to_provider,
    _row_to_provider_secret,
    _row_to_qe_score,
    _utc_now,
)


class MemoryQeRepositoryMixin:
    """Bounded-context repository for Providers, Book Memory, QE, Events, and Artifacts."""

    _conn: sqlite3.Connection
    _lock: threading.RLock
    _notify_event_listeners: Callable[[str], None]

    def _tx(self, *, immediate: bool = True) -> AbstractContextManager[None]:
        raise NotImplementedError

    # --- Model Providers ---------------------------------------------------

    def list_providers(self, *, role: ProviderRole | None = None) -> list[ProviderRecord]:
        with self._lock:
            if role is not None:
                rows = self._conn.execute(
                    "SELECT * FROM providers WHERE role = ? ORDER BY is_default DESC, name ASC",
                    (role,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM providers ORDER BY role ASC, is_default DESC, name ASC"
                ).fetchall()
        return [_row_to_provider(r) for r in rows]

    def get_provider(self, name: str) -> ProviderSecretRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (name.strip(),)
            ).fetchone()
        return _row_to_provider_secret(row) if row is not None else None

    def get_default_provider(self, *, role: ProviderRole = "fast") -> ProviderSecretRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE role = ? AND is_default = 1 LIMIT 1",
                (role,),
            ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT * FROM providers WHERE role = ? ORDER BY updated_at DESC LIMIT 1",
                    (role,),
                ).fetchone()
        return _row_to_provider_secret(row) if row is not None else None

    def upsert_provider(
        self,
        *,
        name: str,
        api_base: str,
        model: str,
        role: ProviderRole = "fast",
        vlm_preset: str = "auto",
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_concurrency: int = 4,
        is_default: bool = False,
    ) -> ProviderRecord:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Provider name cannot be empty")
        clean_base = api_base.strip().rstrip("/")
        clean_role: ProviderRole = role if role in {"fast", "strong", "vision"} else "fast"
        clean_preset = (vlm_preset or "auto").strip() or "auto"
        now = _utc_now()
        with self._lock, self._tx():
            existing = self._conn.execute(
                "SELECT api_base, api_key, role, is_default FROM providers WHERE name = ?",
                (clean_name,),
            ).fetchone()
            # Never carry a stored API key over to a different api_base URL: doing so
            # would allow redirecting a saved provider to an attacker host to capture its key.
            base_changed = existing is not None and str(existing["api_base"]) != clean_base
            if api_key is not None and api_key.strip() != "":
                final_key = api_key.strip()
            elif existing is not None and not base_changed:
                final_key = str(existing["api_key"])
            else:
                final_key = ""
            has_any_in_role = self._conn.execute(
                "SELECT COUNT(*) FROM providers WHERE role = ? AND name != ?",
                (clean_role, clean_name),
            ).fetchone()[0]
            make_default = is_default or has_any_in_role == 0
            if make_default:
                self._conn.execute(
                    "UPDATE providers SET is_default = 0 WHERE role = ?", (clean_role,)
                )
            same_role_default = (
                existing is not None
                and str(existing["role"]) == clean_role
                and bool(existing["is_default"])
            )
            final_default = 1 if (make_default or same_role_default) else 0
            self._conn.execute(
                """
                INSERT INTO providers(
                    name, api_base, model, role, vlm_preset, api_key, timeout_s,
                    max_concurrency, is_default, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    api_base = excluded.api_base,
                    model = excluded.model,
                    role = excluded.role,
                    vlm_preset = excluded.vlm_preset,
                    api_key = excluded.api_key,
                    timeout_s = excluded.timeout_s,
                    max_concurrency = excluded.max_concurrency,
                    is_default = excluded.is_default,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_name,
                    clean_base,
                    model.strip(),
                    clean_role,
                    clean_preset,
                    final_key,
                    float(timeout_s),
                    int(max_concurrency),
                    final_default,
                    now,
                ),
            )
            if existing is not None and str(existing["role"]) != clean_role:
                old_role = str(existing["role"])
                has_old_def = self._conn.execute(
                    "SELECT 1 FROM providers WHERE role = ? AND is_default = 1 LIMIT 1",
                    (old_role,),
                ).fetchone()
                if has_old_def is None:
                    nxt = self._conn.execute(
                        "SELECT name FROM providers WHERE role = ? ORDER BY updated_at DESC LIMIT 1",
                        (old_role,),
                    ).fetchone()
                    if nxt is not None:
                        self._conn.execute(
                            "UPDATE providers SET is_default = 1 WHERE name = ?",
                            (str(nxt["name"]),),
                        )
            row = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            assert row is not None
            return _row_to_provider(row)

    def set_default_provider(self, name: str) -> ProviderRecord | None:
        clean_name = name.strip()
        with self._lock, self._tx():
            row = self._conn.execute(
                "SELECT role FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            if row is None:
                return None
            role = str(row["role"] or "fast")
            self._conn.execute("UPDATE providers SET is_default = 0 WHERE role = ?", (role,))
            self._conn.execute(
                "UPDATE providers SET is_default = 1, updated_at = ? WHERE name = ?",
                (_utc_now(), clean_name),
            )
            updated = self._conn.execute(
                "SELECT * FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            assert updated is not None
            return _row_to_provider(updated)

    def delete_provider(self, name: str) -> bool:
        clean_name = name.strip()
        with self._lock, self._tx():
            row = self._conn.execute(
                "SELECT role FROM providers WHERE name = ?", (clean_name,)
            ).fetchone()
            if row is None:
                return False
            role = str(row["role"] or "fast")
            cur = self._conn.execute("DELETE FROM providers WHERE name = ?", (clean_name,))
            if cur.rowcount == 0:
                return False
            has_def = self._conn.execute(
                "SELECT 1 FROM providers WHERE role = ? AND is_default = 1 LIMIT 1",
                (role,),
            ).fetchone()
            if has_def is None:
                first = self._conn.execute(
                    "SELECT name FROM providers WHERE role = ? ORDER BY updated_at DESC LIMIT 1",
                    (role,),
                ).fetchone()
                if first is not None:
                    self._conn.execute(
                        "UPDATE providers SET is_default = 1 WHERE name = ?",
                        (str(first["name"]),),
                    )
            return True

    # --- Book Memory (Whole-Book Brief, Chapter Summaries & Entity Ledger) -

    def get_book_memory(self, job_id: str) -> BookMemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
        return _row_to_book_memory(row) if row is not None else None

    def save_book_memory(self, job_id: str, memory: BookMemoryRecord) -> BookMemoryRecord:
        now = _utc_now()
        chapters_json = json.dumps(
            [c.model_dump(mode="json") for c in memory.chapters], ensure_ascii=False
        )
        entities_json = json.dumps(
            [e.model_dump(mode="json") for e in memory.entities], ensure_ascii=False
        )
        with self._lock, self._tx():
            prev = self._conn.execute(
                "SELECT revision FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
            new_rev = (int(prev["revision"]) + 1) if prev is not None else max(1, memory.revision)
            self._conn.execute(
                """
                INSERT INTO book_memory(
                    job_id, book_summary, style_guide, chapters_json, entities_json,
                    source, revision, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    book_summary = excluded.book_summary,
                    style_guide = excluded.style_guide,
                    chapters_json = excluded.chapters_json,
                    entities_json = excluded.entities_json,
                    source = excluded.source,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    memory.book_summary,
                    memory.style_guide,
                    chapters_json,
                    entities_json,
                    memory.source,
                    new_rev,
                    now,
                ),
            )
            self._append_event_unlocked(
                job_id,
                "book_memory_updated",
                {
                    "source": memory.source,
                    "revision": new_rev,
                    "chapters": len(memory.chapters),
                    "entities": len(memory.entities),
                },
            )
            saved_row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
        self._notify_event_listeners(job_id)
        assert saved_row is not None
        return _row_to_book_memory(saved_row)

    def upsert_book_memory_entities(
        self,
        job_id: str,
        entities: Sequence[EntityEntry],
        *,
        source: BookMemorySource | None = None,
        override_locked: bool = False,
    ) -> BookMemoryRecord:
        """Atomically merge new or updated entity entries into ``job_id``'s shared ledger."""
        now = _utc_now()
        with self._lock, self._tx():
            row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
            existing = (
                _row_to_book_memory(row)
                if row is not None
                else BookMemoryRecord(job_id=job_id, updated_at=now)
            )
            merged: dict[str, EntityEntry] = {
                e.source.strip().lower(): e for e in existing.entities if e.source.strip()
            }
            valid_items = [item for item in entities if item.source.strip()]
            if not valid_items and row is not None:
                return existing
            for item in valid_items:
                src_clean = item.source.strip()
                key = src_clean.lower()
                prev = merged.get(key)
                if prev is None:
                    merged[key] = item.model_copy(
                        update={
                            "source": src_clean,
                            "target": item.target.strip(),
                            "notes": item.notes.strip(),
                            "occurrences": max(1, item.occurrences),
                        }
                    )
                    continue
                if prev.locked and not override_locked:
                    merged[key] = prev.model_copy(
                        update={
                            "occurrences": max(prev.occurrences, item.occurrences),
                            "notes": prev.notes or item.notes.strip(),
                        }
                    )
                    continue
                category_explicit = "category" in item.model_fields_set
                locked_explicit = "locked" in item.model_fields_set
                merged[key] = EntityEntry(
                    source=prev.source,
                    target=item.target.strip() or prev.target,
                    category=item.category
                    if (category_explicit or item.category != "term")
                    else prev.category,
                    notes=item.notes.strip() or prev.notes,
                    locked=item.locked if locked_explicit else prev.locked,
                    occurrences=max(prev.occurrences, item.occurrences),
                )
            ordered = tuple(
                sorted(
                    merged.values(),
                    key=lambda e: (-int(e.locked), -e.occurrences, e.source.lower()),
                )
            )
            next_source: BookMemorySource = source or (
                "hybrid" if existing.source in {"llm", "agent"} else existing.source
            )
            new_rev = existing.revision + 1
            chapters_json = json.dumps(
                [c.model_dump(mode="json") for c in existing.chapters], ensure_ascii=False
            )
            entities_json = json.dumps(
                [e.model_dump(mode="json") for e in ordered], ensure_ascii=False
            )
            self._conn.execute(
                """
                INSERT INTO book_memory(
                    job_id, book_summary, style_guide, chapters_json, entities_json,
                    source, revision, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    book_summary = excluded.book_summary,
                    style_guide = excluded.style_guide,
                    chapters_json = excluded.chapters_json,
                    entities_json = excluded.entities_json,
                    source = excluded.source,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    existing.book_summary,
                    existing.style_guide,
                    chapters_json,
                    entities_json,
                    next_source,
                    new_rev,
                    now,
                ),
            )
            self._append_event_unlocked(
                job_id,
                "book_memory_updated",
                {
                    "source": next_source,
                    "revision": new_rev,
                    "chapters": len(existing.chapters),
                    "entities": len(ordered),
                },
            )
            saved_row = self._conn.execute(
                "SELECT * FROM book_memory WHERE job_id = ?", (job_id,)
            ).fetchone()
        self._notify_event_listeners(job_id)
        assert saved_row is not None
        return _row_to_book_memory(saved_row)

    # --- Semantic Quality Estimation (QE) Scores ---------------------------

    def upsert_qe_scores_batch(
        self,
        job_id: str,
        scores: Sequence[QeScoreRecord],
        *,
        emit_event: bool = True,
    ) -> int:
        """Atomically persist a batch of per-block QE scores and error spans."""
        if not scores:
            return 0
        now = _utc_now()
        rows_to_insert = [
            (
                job_id,
                rec.block_id,
                rec.revision,
                float(rec.score),
                float(rec.risk_score),
                rec.risk_level,
                rec.backend,
                rec.model_name,
                rec.summary,
                json.dumps([s.model_dump(mode="json") for s in rec.error_spans], ensure_ascii=False)
                if rec.error_spans
                else "[]",
                now,
            )
            for rec in scores
        ]
        with self._lock, self._tx():
            self._conn.executemany(
                """
                INSERT INTO qe_scores(
                    job_id, block_id, revision, score, risk_score, risk_level,
                    backend, model_name, summary, error_spans_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, block_id) DO UPDATE SET
                    revision = excluded.revision,
                    score = excluded.score,
                    risk_score = excluded.risk_score,
                    risk_level = excluded.risk_level,
                    backend = excluded.backend,
                    model_name = excluded.model_name,
                    summary = excluded.summary,
                    error_spans_json = excluded.error_spans_json,
                    updated_at = excluded.updated_at
                """,
                rows_to_insert,
            )
            if emit_event:
                high_risk = sum(1 for r in scores if r.risk_level in {"high", "critical"})
                avg_score = round(sum(r.score for r in scores) / len(scores), 4)
                backends = {r.backend for r in scores}
                ev_backend = next(iter(backends)) if len(backends) == 1 else "hybrid"
                self._append_event_unlocked(
                    job_id,
                    "qe_scored",
                    {
                        "scored_blocks": len(scores),
                        "high_risk_blocks": high_risk,
                        "avg_score": avg_score,
                        "backend": ev_backend,
                    },
                )
        if emit_event:
            self._notify_event_listeners(job_id)
        return len(scores)

    def get_qe_score(self, job_id: str, block_id: str) -> QeScoreRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM qe_scores WHERE job_id = ? AND block_id = ?",
                (job_id, block_id),
            ).fetchone()
        return _row_to_qe_score(row) if row is not None else None

    def list_qe_scores(
        self,
        job_id: str,
        *,
        sort_by_risk: bool = True,
        min_risk: float | None = None,
        limit: int | None = None,
    ) -> list[QeScoreRecord]:
        clauses = ["job_id = ?"]
        params: list[Any] = [job_id]
        if min_risk is not None:
            clauses.append("risk_score >= ?")
            params.append(float(min_risk))
        order_sql = "risk_score DESC, block_id ASC" if sort_by_risk else "block_id ASC"
        sql = f"SELECT * FROM qe_scores WHERE {' AND '.join(clauses)} ORDER BY {order_sql}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_qe_score(r) for r in rows]

    def get_qe_summary(self, job_id: str) -> QeSummary:
        with self._lock:
            tot_row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM blocks WHERE job_id = ? AND translatable = 1",
                (job_id,),
            ).fetchone()
            total_translatable = int(tot_row["n"]) if tot_row is not None else 0
            agg = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS scored,
                    AVG(score) AS avg_score,
                    SUM(CASE WHEN risk_level = 'critical' THEN 1 ELSE 0 END) AS crit_n,
                    SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END) AS high_n,
                    SUM(CASE WHEN risk_level = 'medium' THEN 1 ELSE 0 END) AS med_n,
                    SUM(CASE WHEN risk_level = 'low' THEN 1 ELSE 0 END) AS low_n
                FROM qe_scores
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            meta_rows = self._conn.execute(
                "SELECT DISTINCT backend, model_name FROM qe_scores WHERE job_id = ?",
                (job_id,),
            ).fetchall()
        scored = int(agg["scored"] or 0) if agg is not None else 0
        avg_score = round(float(agg["avg_score"]), 4) if (agg is not None and scored > 0) else 1.0
        backends = {str(r["backend"]) for r in meta_rows if r["backend"]}
        models = [str(r["model_name"]) for r in meta_rows if r["model_name"]]
        backend_label = (
            next(iter(backends)) if len(backends) == 1 else ("hybrid" if backends else "heuristic")
        )
        return QeSummary(
            job_id=job_id,
            scored_blocks=scored,
            total_translatable=total_translatable,
            avg_score=avg_score,
            critical_risk_blocks=int(agg["crit_n"] or 0) if agg is not None else 0,
            high_risk_blocks=int(agg["high_n"] or 0) if agg is not None else 0,
            medium_risk_blocks=int(agg["med_n"] or 0) if agg is not None else 0,
            low_risk_blocks=int(agg["low_n"] or 0) if agg is not None else 0,
            backend=backend_label,
            model_name=", ".join(dict.fromkeys(models))[:120],
        )

    # --- Events & Artifacts ------------------------------------------------

    def append_event(self, job_id: str, kind: str, payload: dict[str, Any] | None = None) -> int:
        with self._lock:
            seq = self._append_event_unlocked(job_id, kind, payload or {})
        self._notify_event_listeners(job_id)
        return seq

    def list_events(
        self, job_id: str, *, after_seq: int = 0, limit: int = 200
    ) -> list[EventRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE job_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?",
                (job_id, after_seq, limit),
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def record_artifact(
        self,
        *,
        job_id: str,
        fmt: str,
        layout_variant: str,
        path: Path,
    ) -> ArtifactRecord:
        p = Path(path)
        hasher = hashlib.sha256()
        size_bytes = 0
        with p.open("rb") as fh:
            while chunk := fh.read(65536):
                hasher.update(chunk)
                size_bytes += len(chunk)
        sha = hasher.hexdigest()
        scoped_digest = hashlib.sha256(
            f"{job_id}:{sha}:{fmt}:{layout_variant}".encode()
        ).hexdigest()[:12]
        art_id = f"art_{scoped_digest}_{fmt}_{layout_variant}"
        now = _utc_now()
        with self._lock, self._tx():
            self._conn.execute(
                """
                INSERT OR REPLACE INTO artifacts(
                    artifact_id, job_id, format, layout_variant, path, sha256, size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (art_id, job_id, fmt, layout_variant, str(p), sha, size_bytes, now),
            )
            self._append_event_unlocked(
                job_id,
                "artifact_exported",
                {"artifact_id": art_id, "format": fmt, "layout": layout_variant, "path": str(p)},
            )
        self._notify_event_listeners(job_id)
        return ArtifactRecord(
            artifact_id=art_id,
            job_id=job_id,
            format=fmt,
            layout_variant=layout_variant,
            path=str(p),
            sha256=sha,
            size_bytes=size_bytes,
            created_at=now,
        )

    def list_artifacts(self, job_id: str) -> list[ArtifactRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM artifacts WHERE job_id = ? ORDER BY created_at DESC", (job_id,)
            ).fetchall()
        return [_row_to_artifact(r) for r in rows]

    def add_job_usage(
        self,
        job_id: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        llm_requests: int = 0,
        translated_src_chars: int = 0,
        elapsed_ms: int = 0,
    ) -> None:
        """Atomically accumulate real LLM token, prompt-cache, and throughput counters."""
        p_tok = max(0, int(prompt_tokens))
        c_tok = max(0, int(completion_tokens))
        cache_tok = max(0, int(cached_tokens))
        reqs = max(0, int(llm_requests))
        src_chars = max(0, int(translated_src_chars))
        el_ms = max(0, int(elapsed_ms))
        if not any((p_tok, c_tok, cache_tok, reqs, src_chars, el_ms)):
            return
        now = _utc_now()
        with self._lock, self._tx():
            exists = self._conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if exists is None:
                return
            self._conn.execute(
                """
                INSERT INTO job_usage(
                    job_id, prompt_tokens, completion_tokens, cached_tokens,
                    llm_requests, translated_src_chars, elapsed_ms, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = completion_tokens + excluded.completion_tokens,
                    cached_tokens = cached_tokens + excluded.cached_tokens,
                    llm_requests = llm_requests + excluded.llm_requests,
                    translated_src_chars = translated_src_chars + excluded.translated_src_chars,
                    elapsed_ms = elapsed_ms + excluded.elapsed_ms,
                    updated_at = excluded.updated_at
                """,
                (job_id, p_tok, c_tok, cache_tok, reqs, src_chars, el_ms, now),
            )

    def get_job_summary(self, job_id: str) -> JobSummary | None:
        with self._lock:
            job_row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if job_row is None:
                return None
            job = _row_to_job(job_row)
            b_rows = self._conn.execute(
                """
                SELECT translatable, status, COUNT(*) AS n,
                       COALESCE(SUM(LENGTH(source_text)), 0) AS chars
                FROM blocks WHERE job_id = ? GROUP BY translatable, status
                """,
                (job_id,),
            ).fetchall()
            w_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM work_units WHERE job_id = ? GROUP BY status",
                (job_id,),
            ).fetchall()
            g_rows = self._conn.execute(
                "SELECT severity, COUNT(*) AS n FROM gate_results WHERE job_id = ? AND passed = 0 GROUP BY severity",
                (job_id,),
            ).fetchall()
            a_rows = self._conn.execute(
                "SELECT * FROM artifacts WHERE job_id = ? ORDER BY created_at DESC", (job_id,)
            ).fetchall()
            u_row = self._conn.execute(
                "SELECT * FROM job_usage WHERE job_id = ?", (job_id,)
            ).fetchone()
        total_blocks = sum(int(r["n"]) for r in b_rows)
        translatable_blocks = sum(int(r["n"]) for r in b_rows if int(r["translatable"]) == 1)
        verified_blocks = sum(int(r["n"]) for r in b_rows if str(r["status"]) == "verified")
        needs_review_blocks = sum(int(r["n"]) for r in b_rows if str(r["status"]) == "needs_review")
        pending_blocks = sum(
            int(r["n"])
            for r in b_rows
            if int(r["translatable"]) == 1 and str(r["status"]) in {"pending", "translated"}
        )
        remaining_src_chars = sum(
            int(r["chars"] or 0)
            for r in b_rows
            if int(r["translatable"]) == 1 and str(r["status"]) in {"pending", "translated"}
        )
        total_wus = sum(int(r["n"]) for r in w_rows)
        completed_wus = sum(
            int(r["n"]) for r in w_rows if str(r["status"]) in {"submitted", "verified"}
        )
        crit = sum(int(r["n"]) for r in g_rows if str(r["severity"]) == "critical")
        maj = sum(int(r["n"]) for r in g_rows if str(r["severity"]) == "major")
        return JobSummary(
            job=job,
            total_blocks=total_blocks,
            translatable_blocks=translatable_blocks,
            verified_blocks=verified_blocks,
            needs_review_blocks=needs_review_blocks,
            pending_blocks=pending_blocks,
            total_work_units=total_wus,
            completed_work_units=completed_wus,
            open_critical_issues=crit,
            open_major_issues=maj,
            remaining_src_chars=remaining_src_chars,
            usage=_row_to_job_usage(u_row),
            artifacts=tuple(_row_to_artifact(r) for r in a_rows),
        )

    def _append_event_unlocked(self, job_id: str, kind: str, payload: dict[str, Any]) -> int:
        cur = self._conn.execute(
            "INSERT INTO events(job_id, kind, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (job_id, kind, json.dumps(payload, ensure_ascii=False), _utc_now()),
        )
        return int(cur.lastrowid or 0)

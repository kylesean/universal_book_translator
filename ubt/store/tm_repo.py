"""Glossary, Translation Memory, and sqlite-vec vector search repository mixin."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Any

from ubt.store.models import GlossaryTerm, TmEntry
from ubt.store.schema import (
    _escape_like,
    _row_to_glossary,
    _row_to_tm,
    _text_hash,
    _utc_now,
)
from ubt.store.tm_vectors import TM_VEC_DIM, embed_text_bytes, embed_text_vector

logger = logging.getLogger(__name__)


class TmRepositoryMixin:
    """Bounded-context repository for Glossary Terms, TM Entries, and sqlite-vec."""

    _conn: sqlite3.Connection
    _lock: threading.RLock
    _vec_enabled: bool

    def _tx(self, *, immediate: bool = False) -> AbstractContextManager[None]:
        raise NotImplementedError

    def _init_vec_extension_unlocked(self) -> None:
        try:
            import sqlite_vec

            self._conn.enable_load_extension(True)
            try:
                sqlite_vec.load(self._conn)
            finally:
                self._conn.enable_load_extension(False)
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS tm_vec USING vec0("
                f"tm_id INTEGER PRIMARY KEY, embedding float[{TM_VEC_DIM}] distance_metric=cosine)"
            )
            self._vec_enabled = True
            # Prune orphaned tm_vec rows whose tm_entries rows were deleted while vec was disabled
            orphans = self._conn.execute(
                """
                SELECT v.tm_id FROM tm_vec v
                LEFT JOIN tm_entries e ON e.id = v.tm_id
                WHERE e.id IS NULL
                """
            ).fetchall()
            for r in orphans:
                self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (int(r["tm_id"]),))
            # Backfill any pre-existing TM entries that predate tm_vec creation
            missing = self._conn.execute(
                """
                SELECT e.id, e.source_text FROM tm_entries e
                LEFT JOIN tm_vec v ON v.tm_id = e.id
                WHERE v.tm_id IS NULL
                """
            ).fetchall()
            for r in missing:
                self._upsert_tm_vec_unlocked(int(r["id"]), str(r["source_text"]))
        except Exception as exc:  # noqa: BLE001 - graceful fallback when sqlite-vec is unavailable
            logger.debug("sqlite-vec extension unavailable; using Python TM similarity: %s", exc)
            self._vec_enabled = False

    def _upsert_tm_vec_unlocked(self, tm_id: int, source_text: str) -> None:
        if not self._vec_enabled:
            return
        self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (tm_id,))
        self._conn.execute(
            "INSERT INTO tm_vec(tm_id, embedding) VALUES (?, ?)",
            (tm_id, embed_text_bytes(source_text)),
        )

    # --- Glossary & TM -----------------------------------------------------

    def upsert_glossary_term(
        self,
        *,
        source_term: str,
        target_term: str,
        scope: str = "global",
        strict: bool = True,
        notes: str = "",
    ) -> GlossaryTerm:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO glossary_terms(scope, source_term, target_term, strict, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope, source_term) DO UPDATE SET
                    target_term = excluded.target_term,
                    strict = excluded.strict,
                    notes = excluded.notes
                """,
                (scope, source_term.strip(), target_term.strip(), 1 if strict else 0, notes),
            )
            row = self._conn.execute(
                "SELECT * FROM glossary_terms WHERE scope = ? AND source_term = ?",
                (scope, source_term.strip()),
            ).fetchone()
            assert row is not None
            return _row_to_glossary(row)

    def list_glossary_terms(self, *, scope: str | None = None) -> list[GlossaryTerm]:
        with self._lock:
            if scope is None:
                rows = self._conn.execute(
                    "SELECT * FROM glossary_terms ORDER BY scope, source_term"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM glossary_terms WHERE scope IN ('global', ?) ORDER BY scope, source_term",
                    (scope,),
                ).fetchall()
        return [_row_to_glossary(r) for r in rows]

    def delete_glossary_term(self, term_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
            return cur.rowcount > 0

    def upsert_glossary_terms_batch(
        self,
        scope: str,
        terms: Sequence[tuple[str, str, bool, str]],
    ) -> int:
        """Atomically upsert many ``(source, target, strict, notes)`` glossary terms in one tx."""
        if not terms:
            return 0
        rows = [
            (scope, src.strip(), trg.strip(), 1 if strict else 0, notes.strip())
            for src, trg, strict, notes in terms
            if src.strip() and trg.strip()
        ]
        if not rows:
            return 0
        with self._lock, self._tx():
            self._conn.executemany(
                """
                INSERT INTO glossary_terms(scope, source_term, target_term, strict, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope, source_term) DO UPDATE SET
                    target_term = excluded.target_term,
                    strict = excluded.strict,
                    notes = excluded.notes
                """,
                rows,
            )
        return len(rows)

    def put_tm_entries_batch(
        self,
        entries: Sequence[tuple[str, str, str, str]],
    ) -> int:
        """Atomically upsert many ``(source_lang, target_lang, source_text, target_text)`` TM rows."""
        if not entries:
            return 0
        now = _utc_now()
        prepared: list[tuple[str, str, str, str, str, str]] = []
        for sl, tl, st, tt in entries:
            st_c = st.strip()
            tt_c = tt.strip()
            if st_c and tt_c:
                prepared.append((sl, tl, _text_hash(st_c), st_c, tt_c, now))
        if not prepared:
            return 0
        # Pre-compute embeddings outside the SQLite write lock so vector hashing
        # never stalls concurrent DB readers.
        vec_payloads: list[tuple[str, str, str, bytes]] | None = None
        if self._vec_enabled:
            vec_payloads = [
                (sl, tl, sh, embed_text_bytes(st_c)) for sl, tl, sh, st_c, _tt_c, _now in prepared
            ]
        with self._lock, self._tx():
            self._conn.executemany(
                """
                INSERT INTO tm_entries(source_lang, target_lang, source_hash, source_text, target_text, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_lang, target_lang, source_hash) DO UPDATE SET
                    target_text = excluded.target_text,
                    updated_at = excluded.updated_at
                """,
                prepared,
            )
            if vec_payloads is not None and self._vec_enabled:
                # Batch-fetch tm_ids per (source_lang, target_lang) and executemany vec updates
                emb_by_key: dict[tuple[str, str, str], bytes] = {
                    (sl, tl, sh): emb for sl, tl, sh, emb in vec_payloads
                }
                by_pair: dict[tuple[str, str], list[str]] = {}
                for sl, tl, sh in emb_by_key:
                    by_pair.setdefault((sl, tl), []).append(sh)
                del_ids: list[tuple[int]] = []
                ins_vecs: list[tuple[int, bytes]] = []
                for (sl, tl), hashes in by_pair.items():
                    for i in range(0, len(hashes), 400):
                        chunk = hashes[i : i + 400]
                        ph = ",".join("?" for _ in chunk)
                        rows = self._conn.execute(
                            f"""
                            SELECT id, source_hash FROM tm_entries
                            WHERE source_lang = ? AND target_lang = ? AND source_hash IN ({ph})
                            """,
                            (sl, tl, *chunk),
                        ).fetchall()
                        for r in rows:
                            tm_id = int(r["id"])
                            del_ids.append((tm_id,))
                            ins_vecs.append((tm_id, emb_by_key[(sl, tl, str(r["source_hash"]))]))
                if del_ids:
                    self._conn.executemany("DELETE FROM tm_vec WHERE tm_id = ?", del_ids)
                    self._conn.executemany(
                        "INSERT INTO tm_vec(tm_id, embedding) VALUES (?, ?)", ins_vecs
                    )
        return len(prepared)

    def has_tm_entries(self, target_lang: str) -> bool:
        """Fast O(1) indexed check for whether any TM rows exist for ``target_lang``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM tm_entries WHERE target_lang = ? LIMIT 1",
                (target_lang,),
            ).fetchone()
        return row is not None

    def put_tm_entry(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_text: str,
        target_text: str,
    ) -> TmEntry:
        sh = _text_hash(source_text)
        now = _utc_now()
        with self._lock, self._tx():
            self._conn.execute(
                """
                INSERT INTO tm_entries(source_lang, target_lang, source_hash, source_text, target_text, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_lang, target_lang, source_hash) DO UPDATE SET
                    target_text = excluded.target_text,
                    updated_at = excluded.updated_at
                """,
                (source_lang, target_lang, sh, source_text.strip(), target_text.strip(), now),
            )
            row = self._conn.execute(
                "SELECT * FROM tm_entries WHERE source_lang = ? AND target_lang = ? AND source_hash = ?",
                (source_lang, target_lang, sh),
            ).fetchone()
            assert row is not None
            self._upsert_tm_vec_unlocked(int(row["id"]), source_text)
            return _row_to_tm(row)

    def lookup_tm_exact(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_text: str,
    ) -> TmEntry | None:
        sh = _text_hash(source_text)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tm_entries WHERE source_lang = ? AND target_lang = ? AND source_hash = ?",
                (source_lang, target_lang, sh),
            ).fetchone()
        return _row_to_tm(row) if row is not None else None

    def lookup_tm_exact_many(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_texts: Sequence[str],
    ) -> dict[str, TmEntry]:
        """Batch-lookup exact TM matches, returning ``{source_hash: TmEntry}``."""
        hashes = list(dict.fromkeys(_text_hash(t) for t in source_texts if t.strip()))
        if not hashes:
            return {}
        out: dict[str, TmEntry] = {}
        chunk_size = 400
        with self._lock:
            for i in range(0, len(hashes), chunk_size):
                batch = hashes[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM tm_entries
                    WHERE source_lang = ? AND target_lang = ?
                      AND source_hash IN ({placeholders})
                    """,
                    (source_lang, target_lang, *batch),
                ).fetchall()
                for r in rows:
                    out[str(r["source_hash"])] = _row_to_tm(r)
        return out

    def lookup_tm_fuzzy(
        self,
        *,
        source_lang: str,
        target_lang: str,
        source_text: str,
        limit: int = 3,
        min_similarity: float = 0.72,
    ) -> list[tuple[TmEntry, float]]:
        """Retrieve top similar TM entries using sqlite-vec cosine KNN (with Python fallback)."""
        cleaned = source_text.strip()
        if not cleaned or limit <= 0:
            return []
        query_hash = _text_hash(cleaned)
        if self._vec_enabled:
            q_bytes = embed_text_bytes(cleaned)
            # Iteratively widen k when post-filtering across multiple language pairs
            # under-fills ``limit``, avoiding starvation when identical source strings
            # exist in many target languages.
            matches: list[tuple[TmEntry, float]] = []
            exhausted = False
            for fetch_k in (max(20, limit * 8), max(100, limit * 32), 512):
                with self._lock:
                    rows = self._conn.execute(
                        """
                        SELECT e.*, v.distance
                        FROM tm_vec v
                        JOIN tm_entries e ON e.id = v.tm_id
                        WHERE v.embedding MATCH ? AND k = ?
                        ORDER BY v.distance ASC
                        """,
                        (q_bytes, fetch_k),
                    ).fetchall()
                matches = []
                min_sim_seen = 1.0
                for r in rows:
                    sim = max(0.0, min(1.0, 1.0 - float(r["distance"])))
                    min_sim_seen = min(min_sim_seen, sim)
                    if str(r["target_lang"]) != target_lang:
                        continue
                    if source_lang != "auto" and str(r["source_lang"]) not in {source_lang, "auto"}:
                        continue
                    if str(r["source_hash"]) == query_hash:
                        continue
                    if sim >= min_similarity:
                        matches.append((_row_to_tm(r), round(sim, 4)))
                    if len(matches) >= limit:
                        break
                if len(matches) >= limit or len(rows) < fetch_k or min_sim_seen < min_similarity:
                    exhausted = True
                    break
            if matches or exhausted:
                return matches

        q_vec = embed_text_vector(cleaned)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tm_entries WHERE target_lang = ? ORDER BY updated_at DESC LIMIT 500",
                (target_lang,),
            ).fetchall()
        scored: list[tuple[TmEntry, float]] = []
        for r in rows:
            if source_lang != "auto" and str(r["source_lang"]) not in {source_lang, "auto"}:
                continue
            if str(r["source_hash"]) == query_hash:
                continue
            cand_vec = embed_text_vector(str(r["source_text"]))
            sim = sum(a * b for a, b in zip(q_vec, cand_vec, strict=False))
            if sim >= min_similarity:
                scored.append((_row_to_tm(r), round(sim, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def list_tm_entries(self, *, query: str | None = None, limit: int = 200) -> list[TmEntry]:
        with self._lock:
            if query and query.strip():
                like = f"%{_escape_like(query.strip())}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM tm_entries
                    WHERE source_text LIKE ? ESCAPE '\\' OR target_text LIKE ? ESCAPE '\\'
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tm_entries ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_tm(r) for r in rows]

    def delete_tm_entry(self, tm_id: int) -> bool:
        with self._lock, self._tx():
            if self._vec_enabled:
                self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (tm_id,))
            cur = self._conn.execute("DELETE FROM tm_entries WHERE id = ?", (tm_id,))
            return cur.rowcount > 0

    def bulk_evict_tm(self, *, query: str | None = None, target_lang: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if query and query.strip():
            like = f"%{_escape_like(query.strip())}%"
            clauses.append("(source_text LIKE ? ESCAPE '\\' OR target_text LIKE ? ESCAPE '\\')")
            params.extend([like, like])
        if target_lang and target_lang.strip():
            clauses.append("target_lang = ?")
            params.append(target_lang.strip())
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._tx():
            if self._vec_enabled:
                id_rows = self._conn.execute(
                    f"SELECT id FROM tm_entries{where_sql}", params
                ).fetchall()
                for r in id_rows:
                    self._conn.execute("DELETE FROM tm_vec WHERE tm_id = ?", (int(r["id"]),))
            cur = self._conn.execute(f"DELETE FROM tm_entries{where_sql}", params)
            return int(cur.rowcount)

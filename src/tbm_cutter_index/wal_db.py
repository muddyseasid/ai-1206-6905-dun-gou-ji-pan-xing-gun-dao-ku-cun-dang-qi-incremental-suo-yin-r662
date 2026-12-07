from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class StorageWriteError(RuntimeError):
    """Raised when the WAL database path cannot be initialized or written."""


class StaleGenerationError(RuntimeError):
    """Raised when an epoch mutation loses an optimistic generation check."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_policy_config_hash(policy: dict[str, Any]) -> str:
    canonical = json.dumps(policy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class WalEpochStore:
    """SQLite WAL state store for cutter index epochs, tombstones, cache invalidation, and journals."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        try:
            parent = self.db_path.parent
            if parent.exists() and not parent.is_dir():
                raise StorageWriteError(f"Database parent path is not a directory: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            raise StorageWriteError(f"Failed to open SQLite WAL database at {self.db_path}: {exc}") from exc

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS epoch_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_epoch TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS epoch_snapshots (
                    epoch_id TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    parent_epoch TEXT NOT NULL,
                    state TEXT NOT NULL,
                    segment_digest TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tombstone_records (
                    cutter_id TEXT NOT NULL,
                    epoch_id TEXT NOT NULL,
                    fault_code TEXT NOT NULL,
                    lock_start INTEGER NOT NULL,
                    lock_end INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    safety_pinned INTEGER NOT NULL,
                    active_flag INTEGER NOT NULL,
                    inspector TEXT NOT NULL,
                    note TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY (cutter_id, epoch_id, fault_code)
                );
                CREATE TABLE IF NOT EXISTS module_cache_state (
                    module_name TEXT PRIMARY KEY,
                    epoch_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    upstream_digest TEXT NOT NULL,
                    invalidated INTEGER NOT NULL,
                    invalidated_reason TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS intake_idempotency (
                    idempotency_key TEXT PRIMARY KEY,
                    cutter_id TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS journal_entries (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tx_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    epoch_id TEXT NOT NULL,
                    previous_epoch TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        finally:
            conn.close()

        with self.begin_immediate() as tx_conn:
            row = tx_conn.execute("SELECT id FROM epoch_meta WHERE id = 1").fetchone()
            if row is None:
                now = utc_now_iso()
                tx_conn.execute(
                    """
                    INSERT INTO epoch_meta (id, active_epoch, generation, config_hash, updated_at, last_reason)
                    VALUES (1, ?, ?, ?, ?, ?)
                    """,
                    ("epoch-0000", 0, "bootstrap-00000000", now, "BOOTSTRAP_INIT"),
                )

    def get_epoch_meta(self) -> dict[str, Any]:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT active_epoch, generation, config_hash, updated_at, last_reason FROM epoch_meta WHERE id = 1"
            ).fetchone()
            return dict(row) if row is not None else {}

    def stage_epoch_snapshot(
        self,
        epoch_id: str,
        generation: int,
        config_hash: str,
        parent_epoch: str,
        segment_digest: str,
        manifest: dict[str, Any],
        state: str = "STAGED",
    ) -> None:
        now = utc_now_iso()
        manifest_json = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
        with self.begin_immediate() as conn:
            conn.execute(
                """
                INSERT INTO epoch_snapshots (
                    epoch_id, generation, config_hash, parent_epoch, state, segment_digest, manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(epoch_id) DO UPDATE SET
                    generation=excluded.generation,
                    config_hash=excluded.config_hash,
                    parent_epoch=excluded.parent_epoch,
                    state=excluded.state,
                    segment_digest=excluded.segment_digest,
                    manifest_json=excluded.manifest_json
                """,
                (epoch_id, generation, config_hash, parent_epoch, state, segment_digest, manifest_json, now),
            )

    def get_epoch_snapshot(self, epoch_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM epoch_snapshots WHERE epoch_id = ?",
                (epoch_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["manifest"] = json.loads(data["manifest_json"])
            return data

    def list_epoch_snapshots(self) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT epoch_id, generation, config_hash, parent_epoch, state, segment_digest, created_at "
                "FROM epoch_snapshots ORDER BY generation ASC, epoch_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def switch_epoch_cas(
        self,
        expected_generation: int,
        target_epoch: str,
        config_hash: str,
        reason: str,
        new_state: str = "ACTIVE",
        mark_previous_state: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.begin_immediate() as conn:
            current = conn.execute(
                "SELECT active_epoch, generation, config_hash FROM epoch_meta WHERE id = 1"
            ).fetchone()
            if current is None or int(current["generation"]) != int(expected_generation):
                actual_gen = -1 if current is None else int(current["generation"])
                raise StaleGenerationError(
                    f"Optimistic lock failed: expected_generation={expected_generation}, actual_generation={actual_gen}"
                )
            previous_epoch = str(current["active_epoch"])
            cur = conn.execute(
                """
                UPDATE epoch_meta
                SET active_epoch = ?, generation = generation + 1, config_hash = ?, updated_at = ?, last_reason = ?
                WHERE id = 1 AND generation = ?
                """,
                (target_epoch, config_hash, now, reason, expected_generation),
            )
            if cur.rowcount != 1:
                raise StaleGenerationError(
                    f"Concurrent generation modification detected for expected_generation={expected_generation}"
                )
            if mark_previous_state and previous_epoch != target_epoch:
                conn.execute(
                    "UPDATE epoch_snapshots SET state = ? WHERE epoch_id = ?",
                    (mark_previous_state, previous_epoch),
                )
            conn.execute(
                "UPDATE epoch_snapshots SET state = ? WHERE epoch_id = ?",
                (new_state, target_epoch),
            )
            updated = conn.execute(
                "SELECT active_epoch, generation, config_hash, updated_at, last_reason FROM epoch_meta WHERE id = 1"
            ).fetchone()
            result = dict(updated)
            result["previous_epoch"] = previous_epoch
            return result

    def upsert_cache_state(
        self,
        module_name: str,
        epoch_id: str,
        config_hash: str,
        upstream_digest: str,
        invalidated: bool,
        reason: str,
    ) -> None:
        now = utc_now_iso()
        with self.begin_immediate() as conn:
            conn.execute(
                """
                INSERT INTO module_cache_state (
                    module_name, epoch_id, config_hash, upstream_digest, invalidated, invalidated_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(module_name) DO UPDATE SET
                    epoch_id=excluded.epoch_id,
                    config_hash=excluded.config_hash,
                    upstream_digest=excluded.upstream_digest,
                    invalidated=excluded.invalidated,
                    invalidated_reason=excluded.invalidated_reason,
                    updated_at=excluded.updated_at
                """,
                (module_name, epoch_id, config_hash, upstream_digest, 1 if invalidated else 0, reason, now),
            )

    def get_cache_states(self) -> dict[str, dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute("SELECT * FROM module_cache_state ORDER BY module_name ASC").fetchall()
            return {str(r["module_name"]): dict(r) for r in rows}

    def check_and_record_idempotency(self, key: str, cutter_id: str, payload_digest: str) -> str:
        now = utc_now_iso()
        with self.begin_immediate() as conn:
            existing = conn.execute(
                "SELECT payload_digest FROM intake_idempotency WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO intake_idempotency (idempotency_key, cutter_id, payload_digest, first_seen_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (key, cutter_id, payload_digest, now),
                )
                return "NEW"
            if str(existing["payload_digest"]) == payload_digest:
                return "IDEMPOTENT_DUPLICATE"
            return "CONFLICT"

    def upsert_tombstone(self, record: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self.begin_immediate() as conn:
            conn.execute(
                """
                INSERT INTO tombstone_records (
                    cutter_id, epoch_id, fault_code, lock_start, lock_end, severity,
                    safety_pinned, active_flag, inspector, note, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cutter_id, epoch_id, fault_code) DO UPDATE SET
                    lock_start=excluded.lock_start,
                    lock_end=excluded.lock_end,
                    severity=excluded.severity,
                    safety_pinned=excluded.safety_pinned,
                    active_flag=excluded.active_flag,
                    inspector=excluded.inspector,
                    note=excluded.note,
                    recorded_at=excluded.recorded_at
                """,
                (
                    record["cutter_id"],
                    record["epoch_id"],
                    record["fault_code"],
                    int(record["lock_start"]),
                    int(record["lock_end"]),
                    record["severity"],
                    1 if record.get("safety_pinned") else 0,
                    1 if record.get("active_flag", True) else 0,
                    record.get("inspector", "UNKNOWN"),
                    record.get("note", ""),
                    now,
                ),
            )

    def list_tombstones(self, active_only: bool = True) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            sql = "SELECT * FROM tombstone_records"
            if active_only:
                sql += " WHERE active_flag = 1"
            sql += " ORDER BY cutter_id ASC, lock_start ASC"
            return [dict(r) for r in conn.execute(sql).fetchall()]

    def append_journal_entry(
        self,
        tx_id: str,
        action: str,
        epoch_id: str,
        previous_epoch: str,
        generation: int,
        config_hash: str,
        reason_code: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self.begin_immediate() as conn:
            last = conn.execute(
                "SELECT entry_hash FROM journal_entries ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(last["entry_hash"]) if last is not None else ("0" * 64)
            hash_material = "|".join(
                [tx_id, action, epoch_id, previous_epoch, str(generation), config_hash, reason_code, prev_hash, payload_json]
            )
            entry_hash = hashlib.sha256(hash_material.encode("utf-8")).hexdigest()
            cur = conn.execute(
                """
                INSERT INTO journal_entries (
                    tx_id, action, epoch_id, previous_epoch, generation, config_hash,
                    reason_code, prev_hash, entry_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx_id,
                    action,
                    epoch_id,
                    previous_epoch,
                    generation,
                    config_hash,
                    reason_code,
                    prev_hash,
                    entry_hash,
                    payload_json,
                    now,
                ),
            )
            return {
                "seq_id": cur.lastrowid,
                "tx_id": tx_id,
                "action": action,
                "epoch_id": epoch_id,
                "previous_epoch": previous_epoch,
                "generation": generation,
                "config_hash": config_hash,
                "reason_code": reason_code,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "payload": payload,
                "created_at": now,
            }

    def list_journal_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM journal_entries ORDER BY seq_id ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json"))
                out.append(d)
            return out

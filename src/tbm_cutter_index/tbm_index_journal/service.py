from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tbm_cutter_index.tbm_index_journal.contracts import (
    JournalCacheStatus,
    JournalExportResult,
    JournalReceipt,
)


class JournalExportError(RuntimeError):
    """Raised when atomic JSON export fails due to unwritable destination."""


class TbmIndexJournalService:
    """Maintains a hash-chained audit ledger and exports atomic epoch journal snapshots."""

    def __init__(self, store: Any | None = None) -> None:
        self._store = store
        self._memory_entries: list[JournalReceipt] = []
        self._cache = JournalCacheStatus()

    @property
    def cache_status(self) -> JournalCacheStatus:
        return self._cache

    def invalidate_cache(self, new_config_hash: str, epoch_id: str, reason: str = "CONFIG_HASH_CHANGED") -> None:
        if (
            self._cache.valid
            and self._cache.config_hash == new_config_hash
            and self._cache.epoch_id == epoch_id
        ):
            return
        self._cache.valid = False
        self._cache.invalidation_count += 1
        self._cache.last_invalidation_reason = f"{reason}:{new_config_hash}"
        self._cache.cached_summary = {}

    def record_event(
        self,
        tx_id: str,
        action: str,
        epoch_id: str,
        previous_epoch: str,
        generation: int,
        config_hash: str,
        reason_code: str,
        payload: dict[str, Any] | None = None,
    ) -> JournalReceipt:
        body = dict(payload or {})
        if self._store is not None:
            raw = self._store.append_journal_entry(
                tx_id=tx_id,
                action=action,
                epoch_id=epoch_id,
                previous_epoch=previous_epoch,
                generation=generation,
                config_hash=config_hash,
                reason_code=reason_code,
                payload=body,
            )
            receipt = JournalReceipt(
                seq_id=int(raw["seq_id"]),
                tx_id=str(raw["tx_id"]),
                action=str(raw["action"]),
                epoch_id=str(raw["epoch_id"]),
                previous_epoch=str(raw["previous_epoch"]),
                generation=int(raw["generation"]),
                config_hash=str(raw["config_hash"]),
                reason_code=str(raw["reason_code"]),
                prev_hash=str(raw["prev_hash"]),
                entry_hash=str(raw["entry_hash"]),
                payload=dict(raw["payload"]),
                created_at=str(raw["created_at"]),
            )
        else:
            prev_hash = self._memory_entries[-1].entry_hash if self._memory_entries else ("0" * 64)
            seq_id = len(self._memory_entries) + 1
            payload_json = json.dumps(body, sort_keys=True, ensure_ascii=False)
            material = "|".join(
                [tx_id, action, epoch_id, previous_epoch, str(generation), config_hash, reason_code, prev_hash, payload_json]
            )
            entry_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()
            created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            receipt = JournalReceipt(
                seq_id=seq_id,
                tx_id=tx_id,
                action=action,
                epoch_id=epoch_id,
                previous_epoch=previous_epoch,
                generation=generation,
                config_hash=config_hash,
                reason_code=reason_code,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                payload=body,
                created_at=created_at,
            )
            self._memory_entries.append(receipt)
        self._cache.valid = False
        return receipt

    def list_entries(self, limit: int = 200) -> list[JournalReceipt]:
        if self._store is not None:
            raw_list = self._store.list_journal_entries(limit=limit)
            return [
                JournalReceipt(
                    seq_id=int(r["seq_id"]),
                    tx_id=str(r["tx_id"]),
                    action=str(r["action"]),
                    epoch_id=str(r["epoch_id"]),
                    previous_epoch=str(r["previous_epoch"]),
                    generation=int(r["generation"]),
                    config_hash=str(r["config_hash"]),
                    reason_code=str(r["reason_code"]),
                    prev_hash=str(r["prev_hash"]),
                    entry_hash=str(r["entry_hash"]),
                    payload=dict(r["payload"]),
                    created_at=str(r["created_at"]),
                )
                for r in raw_list
            ]
        return list(self._memory_entries[:limit])

    def verify_hash_chain(self) -> tuple[bool, int]:
        entries = self.list_entries(limit=10000)
        expected_prev = "0" * 64
        for entry in entries:
            if entry.prev_hash != expected_prev:
                return False, entry.seq_id
            payload_json = json.dumps(entry.payload, sort_keys=True, ensure_ascii=False)
            material = "|".join(
                [
                    entry.tx_id,
                    entry.action,
                    entry.epoch_id,
                    entry.previous_epoch,
                    str(entry.generation),
                    entry.config_hash,
                    entry.reason_code,
                    entry.prev_hash,
                    payload_json,
                ]
            )
            digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
            if digest != entry.entry_hash:
                return False, entry.seq_id
            expected_prev = entry.entry_hash
        return True, len(entries)

    def build_epoch_summary(self, epoch_id: str, config_hash: str) -> tuple[dict[str, Any], bool]:
        if (
            self._cache.valid
            and self._cache.epoch_id == epoch_id
            and self._cache.config_hash == config_hash
            and self._cache.cached_summary
        ):
            return dict(self._cache.cached_summary), True

        entries = self.list_entries(limit=10000)
        chain_ok, verified_count = self.verify_hash_chain()
        action_counts: dict[str, int] = {}
        for item in entries:
            action_counts[item.action] = action_counts.get(item.action, 0) + 1
        summary = {
            "epoch_id": epoch_id,
            "config_hash": config_hash,
            "entry_count": len(entries),
            "chain_verified": chain_ok,
            "verified_count": verified_count,
            "action_counts": action_counts,
            "entries": [e.to_dict() for e in entries],
        }
        self._cache.epoch_id = epoch_id
        self._cache.config_hash = config_hash
        self._cache.cached_summary = dict(summary)
        self._cache.valid = True
        return summary, False

    def export_atomic_json(
        self,
        target_path: str | Path,
        epoch_id: str,
        config_hash: str,
    ) -> JournalExportResult:
        summary, from_cache = self.build_epoch_summary(epoch_id=epoch_id, config_hash=config_hash)
        dest = Path(target_path)
        payload_bytes = (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

        tmp_path: Path | None = None
        try:
            parent = dest.parent
            if parent.exists() and not parent.is_dir():
                raise JournalExportError(f"Export parent path is not a directory: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            fd, raw_tmp = tempfile.mkstemp(prefix=".journal_", suffix=".tmp", dir=str(parent))
            tmp_path = Path(raw_tmp)
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest)
        except OSError as exc:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise JournalExportError(f"Atomic JSON export failed for {dest}: {exc}") from exc

        return JournalExportResult(
            target_path=str(dest),
            epoch_id=epoch_id,
            config_hash=config_hash,
            entry_count=int(summary["entry_count"]),
            chain_verified=bool(summary["chain_verified"]),
            bytes_written=len(payload_bytes),
            from_cache=from_cache,
        )

from __future__ import annotations

from typing import Any

from tbm_cutter_index.spall_abort_tombstone.contracts import (
    DEFAULT_SAFETY_PINNED_FAULTS,
    TombstoneConsistencyReport,
    TombstoneEntry,
    WindowFilterResult,
)


def half_open_overlaps(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Strict overlap check on half-open intervals [start_a, end_a) and [start_b, end_b)."""
    if start_a >= end_a or start_b >= end_b:
        return False
    return start_a < end_b and start_b < end_a


def half_open_contains_window(
    avail_start: int,
    avail_end: int,
    req_start: int,
    req_end: int,
) -> bool:
    """Returns True when half-open availability [avail_start, avail_end) covers [req_start, req_end)."""
    if req_start >= req_end or avail_start >= avail_end:
        return False
    return avail_start <= req_start and req_end <= avail_end


class SpallAbortTombstoneService:
    """Manages disc cutter spall/eccentric-wear abort tombstones and half-open maintenance lockouts."""

    def __init__(self, safety_pinned_faults: set[str] | frozenset[str] | None = None) -> None:
        self.safety_pinned_faults = (
            frozenset(safety_pinned_faults)
            if safety_pinned_faults is not None
            else DEFAULT_SAFETY_PINNED_FAULTS
        )
        self._entries: dict[tuple[str, str, str], TombstoneEntry] = {}

    def record_abort(
        self,
        cutter_id: str,
        epoch_id: str,
        generation: int,
        fault_code: str,
        lock_start: int,
        lock_end: int,
        severity: str = "HIGH",
        inspector: str = "SYSTEM",
        note: str = "",
        external_store: Any | None = None,
    ) -> TombstoneEntry:
        if lock_start >= lock_end:
            raise ValueError(f"Invalid half-open maintenance window: [{lock_start}, {lock_end})")
        norm_fault = fault_code.strip().upper()
        pinned = norm_fault in self.safety_pinned_faults or severity.strip().upper() == "CRITICAL"
        entry = TombstoneEntry(
            cutter_id=cutter_id,
            epoch_id=epoch_id,
            generation=generation,
            fault_code=norm_fault,
            lock_start=int(lock_start),
            lock_end=int(lock_end),
            severity=severity.strip().upper(),
            safety_pinned=pinned,
            active=True,
            inspector=inspector,
            note=note,
        )
        self._entries[(cutter_id, epoch_id, norm_fault)] = entry
        if external_store is not None:
            external_store.upsert_tombstone(
                {
                    "cutter_id": entry.cutter_id,
                    "epoch_id": entry.epoch_id,
                    "fault_code": entry.fault_code,
                    "lock_start": entry.lock_start,
                    "lock_end": entry.lock_end,
                    "severity": entry.severity,
                    "safety_pinned": entry.safety_pinned,
                    "active_flag": True,
                    "inspector": entry.inspector,
                    "note": entry.note,
                }
            )
        return entry

    def load_from_store(self, external_store: Any) -> None:
        rows = external_store.list_tombstones(active_only=False)
        for row in rows:
            key = (str(row["cutter_id"]), str(row["epoch_id"]), str(row["fault_code"]))
            self._entries[key] = TombstoneEntry(
                cutter_id=str(row["cutter_id"]),
                epoch_id=str(row["epoch_id"]),
                generation=0,
                fault_code=str(row["fault_code"]),
                lock_start=int(row["lock_start"]),
                lock_end=int(row["lock_end"]),
                severity=str(row["severity"]),
                safety_pinned=bool(row["safety_pinned"]),
                active=bool(row["active_flag"]),
                inspector=str(row["inspector"]),
                note=str(row["note"]),
            )

    def active_entries_for_cutter(self, cutter_id: str) -> list[TombstoneEntry]:
        return [
            e
            for e in self._entries.values()
            if e.active and e.cutter_id == cutter_id
        ]

    def all_active_entries(self) -> list[TombstoneEntry]:
        return sorted(
            (e for e in self._entries.values() if e.active),
            key=lambda e: (e.cutter_id, e.lock_start, e.fault_code),
        )

    def check_cutter_window(
        self,
        cutter_id: str,
        avail_start: int,
        avail_end: int,
        req_start: int,
        req_end: int,
    ) -> WindowFilterResult:
        if req_start >= req_end:
            return WindowFilterResult(
                cutter_id=cutter_id,
                allowed=False,
                reason_code="INVALID_REQUEST_WINDOW",
            )
        if not half_open_contains_window(avail_start, avail_end, req_start, req_end):
            return WindowFilterResult(
                cutter_id=cutter_id,
                allowed=False,
                reason_code="OUTSIDE_AVAILABILITY_WINDOW",
            )
        for entry in self.active_entries_for_cutter(cutter_id):
            if half_open_overlaps(req_start, req_end, entry.lock_start, entry.lock_end):
                return WindowFilterResult(
                    cutter_id=cutter_id,
                    allowed=False,
                    reason_code="TOMBSTONE_MAINTENANCE_LOCKOUT",
                    blocking_fault=entry.fault_code,
                )
        return WindowFilterResult(
            cutter_id=cutter_id,
            allowed=True,
            reason_code="WINDOW_AVAILABLE",
        )

    def rollback_to_epoch(
        self,
        target_epoch: str,
        aborted_epochs: set[str],
        external_store: Any | None = None,
    ) -> TombstoneConsistencyReport:
        retracted = 0
        retained_pinned: list[str] = []
        updated_entries: dict[tuple[str, str, str], TombstoneEntry] = {}

        for key, entry in self._entries.items():
            if entry.active and entry.epoch_id in aborted_epochs and not entry.safety_pinned:
                retracted += 1
                retracted_entry = TombstoneEntry(
                    cutter_id=entry.cutter_id,
                    epoch_id=entry.epoch_id,
                    generation=entry.generation,
                    fault_code=entry.fault_code,
                    lock_start=entry.lock_start,
                    lock_end=entry.lock_end,
                    severity=entry.severity,
                    safety_pinned=entry.safety_pinned,
                    active=False,
                    inspector=entry.inspector,
                    note=f"{entry.note} [RETRACTED_ON_ROLLBACK:{target_epoch}]".strip(),
                )
                updated_entries[key] = retracted_entry
                if external_store is not None:
                    external_store.upsert_tombstone(
                        {
                            "cutter_id": retracted_entry.cutter_id,
                            "epoch_id": retracted_entry.epoch_id,
                            "fault_code": retracted_entry.fault_code,
                            "lock_start": retracted_entry.lock_start,
                            "lock_end": retracted_entry.lock_end,
                            "severity": retracted_entry.severity,
                            "safety_pinned": retracted_entry.safety_pinned,
                            "active_flag": False,
                            "inspector": retracted_entry.inspector,
                            "note": retracted_entry.note,
                        }
                    )
            else:
                updated_entries[key] = entry
                if entry.active and entry.safety_pinned:
                    retained_pinned.append(f"{entry.cutter_id}:{entry.fault_code}")

        self._entries = updated_entries
        return self.verify_consistency(
            target_epoch=target_epoch,
            live_cutter_ids=None,
            retracted_count=retracted,
            retained_pinned=sorted(retained_pinned),
        )

    def verify_consistency(
        self,
        target_epoch: str,
        live_cutter_ids: set[str] | None = None,
        retracted_count: int = 0,
        retained_pinned: list[str] | None = None,
    ) -> TombstoneConsistencyReport:
        active_list = self.all_active_entries()
        orphans: list[str] = []
        if live_cutter_ids is not None:
            for e in active_list:
                if e.cutter_id not in live_cutter_ids:
                    orphans.append(f"{e.cutter_id}:{e.fault_code}")
        pinned = (
            retained_pinned
            if retained_pinned is not None
            else sorted(f"{e.cutter_id}:{e.fault_code}" for e in active_list if e.safety_pinned)
        )
        return TombstoneConsistencyReport(
            target_epoch=target_epoch,
            active_tombstone_count=len(active_list),
            retracted_count=retracted_count,
            retained_safety_pinned=pinned,
            orphaned_locks=sorted(orphans),
            consistent=(len(orphans) == 0),
        )

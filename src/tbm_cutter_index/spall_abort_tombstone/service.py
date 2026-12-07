from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from tbm_cutter_index.spall_abort_tombstone.contracts import (
    DEFAULT_SAFETY_PINNED_FAULTS,
    DECISION_RELEASED_REINSPECTION_PASSED,
    DECISION_RETAINED_ORPHAN_LOCK,
    DECISION_RETAINED_SAFETY_LOCK,
    DECISION_RETRACTED_SKIPPED_EPOCH,
    DECISION_UNCHANGED_LINEAGE,
    REASON_NO_MATCHING_LOCK,
    REASON_ORPHAN_LOCK_OWNERSHIP_UNRESOLVED,
    REASON_REINSPECTION_FAILED,
    REASON_REINSPECTION_PASSED,
    REASON_ROLLBACK_SKIPPED_EPOCH,
    REASON_SAFETY_REINSPECTION_REQUIRED,
    REASON_TARGET_LINEAGE_LOCK_UNCHANGED,
    REINSPECTION_FAILED,
    REINSPECTION_NONE,
    REINSPECTION_PASSED,
    ReinspectionResult,
    TombstoneConsistencyReport,
    TombstoneEntry,
    WindowAdjudication,
    WindowFilterResult,
    derive_tombstone_window_id,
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


def tombstone_store_record(entry: TombstoneEntry) -> dict[str, Any]:
    """Canonical row payload handed to the WAL store."""
    return {
        "window_id": entry.window_id,
        "cutter_id": entry.cutter_id,
        "epoch_id": entry.epoch_id,
        "fault_code": entry.fault_code,
        "lock_start": entry.lock_start,
        "lock_end": entry.lock_end,
        "severity": entry.severity,
        "safety_pinned": entry.safety_pinned,
        "active_flag": entry.active,
        "reinspection_status": entry.reinspection_status,
        "reinspection_inspector": entry.reinspection_inspector,
        "reinspection_note": entry.reinspection_note,
        "reinspected_at": entry.reinspected_at,
        "inspector": entry.inspector,
        "note": entry.note,
    }


class SpallAbortTombstoneService:
    """Manages disc cutter spall/eccentric-wear abort tombstones and half-open maintenance lockouts.

    Every maintenance interval is an independent *window* identified by
    ``window_id``: the same cutter/generation/fault may carry several windows
    and all of them stay in force until their blocking condition is lifted
    (rollback retraction for ordinary skipped-generation aborts, or a passing
    fault re-inspection for safety-pinned locks).
    """

    def __init__(self, safety_pinned_faults: set[str] | frozenset[str] | None = None) -> None:
        self.safety_pinned_faults = (
            frozenset(safety_pinned_faults)
            if safety_pinned_faults is not None
            else DEFAULT_SAFETY_PINNED_FAULTS
        )
        # Keyed by window_id so multiple windows for the same
        # (cutter_id, epoch_id, fault_code) coexist instead of overwriting.
        self._entries: dict[str, TombstoneEntry] = {}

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
        window_id: str | None = None,
    ) -> TombstoneEntry:
        if lock_start >= lock_end:
            raise ValueError(f"Invalid half-open maintenance window: [{lock_start}, {lock_end})")
        norm_fault = fault_code.strip().upper()
        norm_severity = severity.strip().upper()
        pinned = norm_fault in self.safety_pinned_faults or norm_severity == "CRITICAL"
        wid = str(window_id) if window_id else derive_tombstone_window_id(
            cutter_id, epoch_id, norm_fault, int(lock_start), int(lock_end)
        )
        entry = TombstoneEntry(
            cutter_id=cutter_id,
            epoch_id=epoch_id,
            generation=generation,
            fault_code=norm_fault,
            lock_start=int(lock_start),
            lock_end=int(lock_end),
            severity=norm_severity,
            safety_pinned=pinned,
            active=True,
            inspector=inspector,
            note=note,
            window_id=wid,
        )
        self._entries[entry.window_id] = entry
        if external_store is not None:
            external_store.upsert_tombstone(tombstone_store_record(entry))
        return entry

    def record_abort_windows(
        self,
        cutter_id: str,
        epoch_id: str,
        generation: int,
        fault_code: str,
        windows: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        severity: str = "HIGH",
        inspector: str = "SYSTEM",
        note: str = "",
        external_store: Any | None = None,
    ) -> list[TombstoneEntry]:
        """Record several half-open maintenance windows for one cutter/fault.

        Each window gets its own identity and independently participates in
        window filtering; every window must take effect.
        """
        recorded: list[TombstoneEntry] = []
        norm_fault = fault_code.strip().upper()
        for index, window in enumerate(windows):
            lock_start = int(window["lock_start"])
            lock_end = int(window["lock_end"])
            base_wid = derive_tombstone_window_id(
                cutter_id, epoch_id, norm_fault, lock_start, lock_end
            )
            # Suffix the list index so two identically-interval windows in one
            # batch still get distinct identities and both remain effective.
            wid = str(window.get("window_id") or f"{base_wid}#{index}")
            recorded.append(
                self.record_abort(
                    cutter_id=cutter_id,
                    epoch_id=epoch_id,
                    generation=generation,
                    fault_code=fault_code,
                    lock_start=lock_start,
                    lock_end=lock_end,
                    severity=str(window.get("severity", severity)),
                    inspector=str(window.get("inspector", inspector)),
                    note=str(window.get("note", note)),
                    external_store=external_store,
                    window_id=wid,
                )
            )
        return recorded

    def load_from_store(self, external_store: Any) -> None:
        rows = external_store.list_tombstones(active_only=False)
        for row in rows:
            cutter_id = str(row["cutter_id"])
            epoch_id = str(row["epoch_id"])
            fault_code = str(row["fault_code"]).strip().upper()
            lock_start = int(row["lock_start"])
            lock_end = int(row["lock_end"])
            wid = str(row.get("window_id") or "") or derive_tombstone_window_id(
                cutter_id, epoch_id, fault_code, lock_start, lock_end
            )
            entry = TombstoneEntry(
                cutter_id=cutter_id,
                epoch_id=epoch_id,
                generation=0,
                fault_code=fault_code,
                lock_start=lock_start,
                lock_end=lock_end,
                severity=str(row["severity"]),
                safety_pinned=bool(row["safety_pinned"]),
                active=bool(row["active_flag"]),
                inspector=str(row["inspector"]),
                note=str(row["note"]),
                window_id=wid,
                reinspection_status=str(row.get("reinspection_status") or REINSPECTION_NONE),
                reinspection_inspector=str(row.get("reinspection_inspector") or ""),
                reinspection_note=str(row.get("reinspection_note") or ""),
                reinspected_at=int(row.get("reinspected_at") or 0),
            )
            self._entries[entry.window_id] = entry

    def active_entries_for_cutter(self, cutter_id: str) -> list[TombstoneEntry]:
        return [
            e
            for e in self._entries.values()
            if e.active and e.cutter_id == cutter_id
        ]

    def all_entries(self) -> list[TombstoneEntry]:
        """All loaded windows including retracted/released audit records."""
        return sorted(
            self._entries.values(),
            key=lambda e: (e.cutter_id, e.lock_start, e.fault_code, e.window_id),
        )

    def all_active_entries(self) -> list[TombstoneEntry]:
        return sorted(
            (e for e in self._entries.values() if e.active),
            key=lambda e: (e.cutter_id, e.lock_start, e.fault_code, e.window_id),
        )

    def get_window(self, window_id: str) -> TombstoneEntry | None:
        return self._entries.get(window_id)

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
                    window_id=entry.window_id,
                )
        return WindowFilterResult(
            cutter_id=cutter_id,
            allowed=True,
            reason_code="WINDOW_AVAILABLE",
        )

    def record_reinspection(
        self,
        cutter_id: str,
        fault_code: str,
        passed: bool,
        inspector: str = "INSPECTOR",
        note: str = "",
        window_id: str | None = None,
        external_store: Any | None = None,
        inspected_at: int | None = None,
    ) -> ReinspectionResult:
        """Record a fault re-inspection (复检) and gate safety-lock release on it.

        A passing inspection for the *matching* ``(cutter_id, fault_code)``
        releases every matching active window (or just ``window_id`` when
        given). A failing inspection leaves every lock in place. Re-inspecting
        one fault (e.g. ``SEAL_OIL_LEAK``) never releases a different fault
        lock (e.g. ``HUB_CRACK``) on the same cutter.
        """
        norm_fault = fault_code.strip().upper()
        status = REINSPECTION_PASSED if passed else REINSPECTION_FAILED
        inspected_ts = int(inspected_at) if inspected_at is not None else int(time.time())

        matches = [
            e
            for e in self._entries.values()
            if e.active
            and e.cutter_id == cutter_id
            and e.fault_code == norm_fault
            and (window_id is None or e.window_id == window_id)
        ]

        released_ids: list[str] = []
        retained_ids: list[str] = []
        updates: dict[str, TombstoneEntry] = {}
        for entry in matches:
            if passed:
                released_note = f"{entry.note} [REINSPECTION_PASSED:{inspector}]".strip()
                new_entry = replace(
                    entry,
                    active=False,
                    reinspection_status=REINSPECTION_PASSED,
                    reinspection_inspector=inspector,
                    reinspection_note=note,
                    reinspected_at=inspected_ts,
                    note=released_note,
                )
                released_ids.append(entry.window_id)
            else:
                new_entry = replace(
                    entry,
                    reinspection_status=REINSPECTION_FAILED,
                    reinspection_inspector=inspector,
                    reinspection_note=note,
                    reinspected_at=inspected_ts,
                )
                retained_ids.append(entry.window_id)
            updates[entry.window_id] = new_entry
            if external_store is not None:
                external_store.upsert_tombstone(tombstone_store_record(new_entry))

        self._entries.update(updates)

        if not matches:
            reason_code = REASON_NO_MATCHING_LOCK
        elif passed:
            reason_code = REASON_REINSPECTION_PASSED
        else:
            reason_code = REASON_REINSPECTION_FAILED

        return ReinspectionResult(
            cutter_id=cutter_id,
            fault_code=norm_fault,
            passed=bool(passed),
            inspector=inspector,
            reason_code=reason_code,
            reinspection_status=status if matches else REINSPECTION_NONE,
            matched_window_ids=[e.window_id for e in matches],
            released_window_ids=released_ids,
            retained_window_ids=retained_ids,
        )

    # Backward-compatible / verb-oriented aliases for the re-inspection gate.
    reinspect_fault = record_reinspection
    reinspect_cutter = record_reinspection
    submit_reinspection = record_reinspection

    def release_safety_lock(
        self,
        cutter_id: str,
        fault_code: str,
        inspector: str = "INSPECTOR",
        note: str = "",
        window_id: str | None = None,
        external_store: Any | None = None,
    ) -> ReinspectionResult:
        """Explicitly record a PASSED fault re-inspection and release the lock.

        The safety gate is intentionally the same path as
        :meth:`record_reinspection` with ``passed=True``: a lock can only be
        lifted by a matching, passing fault re-inspection.
        """
        return self.record_reinspection(
            cutter_id=cutter_id,
            fault_code=fault_code,
            passed=True,
            inspector=inspector,
            note=note,
            window_id=window_id,
            external_store=external_store,
        )

    def adjudicate_rollback(
        self,
        target_epoch: str,
        skipped_epochs: set[str] | frozenset[str] | list[str] | tuple[str, ...],
        external_store: Any | None = None,
        live_cutter_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
    ) -> TombstoneConsistencyReport:
        """Rule on every active window after an index rollback.

        Rulings (fail-closed for safety):

        * Ordinary abort belonging to a skipped (rolled-over) epoch ->
          retracted; its scheduling windows are restored.
        * Safety-pinned lock whose matching fault re-inspection passed ->
          released; its windows are restored.
        * Safety-pinned lock without a passing re-inspection -> retained,
          windows stay blocked (``SAFETY_LOCK_REINSPECTION_REQUIRED``).
        * Retained lock whose cutter is absent from the target epoch index ->
          additionally flagged ``ORPHAN_LOCK_OWNERSHIP_UNRESOLVED`` and kept
          (never deleted): deleting it would release a faulty cutter that may
          already have been re-stocked in a newer generation.
        * Locks belonging to the target/ancestor lineage are unchanged.

        The returned report is the ledger verdict: ``affected_cutter_ids`` is
        the sorted cutter-number list for the audit journal and each
        ``decisions`` entry is one window's ruling.
        """
        skipped = {str(e) for e in skipped_epochs}
        live: set[str] | None = (
            {str(c) for c in live_cutter_ids} if live_cutter_ids is not None else None
        )

        decisions: list[WindowAdjudication] = []
        updates: dict[str, TombstoneEntry] = {}
        retracted_count = 0
        released_count = 0
        orphans: set[str] = set()
        affected_cutters: set[str] = set()
        restored_cutters: set[str] = set()
        retained_cutters: set[str] = set()
        retained_pinned: list[str] = []

        for entry in self.all_active_entries():
            in_skipped = entry.epoch_id in skipped
            cutter_in_target: bool | None = (entry.cutter_id in live) if live is not None else None
            orphan = live is not None and entry.cutter_id not in live
            affected_cutters.add(entry.cutter_id)

            decision = ""
            reason_code = ""
            restorable = False
            new_entry: TombstoneEntry | None = None

            if in_skipped and not entry.safety_pinned:
                # 跳过代次的普通撤单必须撤销 -> 档期恢复。
                decision = DECISION_RETRACTED_SKIPPED_EPOCH
                reason_code = REASON_ROLLBACK_SKIPPED_EPOCH
                restorable = True
                retracted_count += 1
                new_entry = TombstoneEntry(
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
                    window_id=entry.window_id,
                    reinspection_status=entry.reinspection_status,
                    reinspection_inspector=entry.reinspection_inspector,
                    reinspection_note=entry.reinspection_note,
                    reinspected_at=entry.reinspected_at,
                )
            elif entry.safety_pinned and entry.reinspection_status == REINSPECTION_PASSED:
                # 对应故障复检通过 -> 安全锁解禁，档期恢复。
                decision = DECISION_RELEASED_REINSPECTION_PASSED
                reason_code = REASON_REINSPECTION_PASSED
                restorable = True
                released_count += 1
                new_entry = replace(
                    entry,
                    active=False,
                    note=f"{entry.note} [RELEASED_ON_ROLLBACK_REINSPECTION_PASSED:{target_epoch}]".strip(),
                )
            elif entry.safety_pinned:
                # 渗油等安全锁：无通过的复检一律保持阻断；目标代找不到刀时
                # 也只登记归属待查，绝不删锁（防止放出重新入库的故障刀）。
                retained_cutters.add(entry.cutter_id)
                retained_pinned.append(f"{entry.cutter_id}:{entry.fault_code}")
                if orphan:
                    decision = DECISION_RETAINED_ORPHAN_LOCK
                    reason_code = REASON_ORPHAN_LOCK_OWNERSHIP_UNRESOLVED
                    orphans.add(f"{entry.cutter_id}:{entry.fault_code}")
                else:
                    decision = DECISION_RETAINED_SAFETY_LOCK
                    reason_code = REASON_SAFETY_REINSPECTION_REQUIRED
            else:
                # 目标代/祖先世代自身的普通锁不在本次回滚撤销范围。
                decision = DECISION_UNCHANGED_LINEAGE
                reason_code = REASON_TARGET_LINEAGE_LOCK_UNCHANGED
                retained_cutters.add(entry.cutter_id)
                if orphan:
                    orphans.add(f"{entry.cutter_id}:{entry.fault_code}")

            if restorable:
                restored_cutters.add(entry.cutter_id)

            decisions.append(
                WindowAdjudication(
                    window_id=entry.window_id,
                    cutter_id=entry.cutter_id,
                    epoch_id=entry.epoch_id,
                    fault_code=entry.fault_code,
                    lock_start=entry.lock_start,
                    lock_end=entry.lock_end,
                    safety_pinned=entry.safety_pinned,
                    in_skipped_epoch=in_skipped,
                    cutter_in_target_epoch=cutter_in_target,
                    orphan=orphan,
                    decision=decision,
                    reason_code=reason_code,
                    restorable=restorable,
                    reinspection_status=entry.reinspection_status,
                )
            )

            if new_entry is not None:
                updates[entry.window_id] = new_entry
                if external_store is not None:
                    external_store.upsert_tombstone(tombstone_store_record(new_entry))

        if updates:
            self._entries.update(updates)

        return TombstoneConsistencyReport(
            target_epoch=target_epoch,
            active_tombstone_count=len(self.all_active_entries()),
            retracted_count=retracted_count,
            retained_safety_pinned=sorted(retained_pinned),
            orphaned_locks=sorted(orphans),
            consistent=len(orphans) == 0,
            released_count=released_count,
            skipped_epochs=sorted(skipped),
            affected_cutter_ids=sorted(affected_cutters),
            restored_cutter_ids=sorted(restored_cutters),
            retained_lock_cutter_ids=sorted(retained_cutters),
            decisions=decisions,
        )

    def rollback_to_epoch(
        self,
        target_epoch: str,
        aborted_epochs: set[str],
        external_store: Any | None = None,
        live_cutter_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
    ) -> TombstoneConsistencyReport:
        """Roll back tombstones over the given skipped/aborted epoch set.

        Thin compatibility entry point around :meth:`adjudicate_rollback`;
        ``aborted_epochs`` is the set of generations the rollback jumps over
        (it may contain several epochs when the rollback skips generations).
        """
        return self.adjudicate_rollback(
            target_epoch=target_epoch,
            skipped_epochs=aborted_epochs,
            external_store=external_store,
            live_cutter_ids=live_cutter_ids,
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

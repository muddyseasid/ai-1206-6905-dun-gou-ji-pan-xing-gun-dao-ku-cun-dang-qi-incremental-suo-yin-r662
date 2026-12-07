from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_SAFETY_PINNED_FAULTS: frozenset[str] = frozenset(
    {"SEAL_OIL_LEAK", "HUB_CRACK", "BEARING_SEIZE"}
)

# Re-inspection lifecycle of a safety lock (渗油/裂纹/抱轴等).
REINSPECTION_NONE = "NONE"
REINSPECTION_PASSED = "PASSED"
REINSPECTION_FAILED = "FAILED"

# Rollback adjudication decisions for a single maintenance window.
DECISION_RETRACTED_SKIPPED_EPOCH = "RETRACTED_SKIPPED_EPOCH"
DECISION_RELEASED_REINSPECTION_PASSED = "RELEASED_REINSPECTION_PASSED"
DECISION_RETAINED_SAFETY_LOCK = "RETAINED_SAFETY_LOCK"
DECISION_RETAINED_ORPHAN_LOCK = "RETAINED_ORPHAN_SAFETY_LOCK"
DECISION_UNCHANGED_LINEAGE = "UNCHANGED_IN_TARGET_LINEAGE"

# Stable reason codes used by the adjudication ledger and retrieval filters.
REASON_ROLLBACK_SKIPPED_EPOCH = "ROLLBACK_SKIPPED_EPOCH_ABORT_RETRACTED"
REASON_SAFETY_REINSPECTION_REQUIRED = "SAFETY_LOCK_REINSPECTION_REQUIRED"
REASON_ORPHAN_LOCK_OWNERSHIP_UNRESOLVED = "ORPHAN_LOCK_OWNERSHIP_UNRESOLVED"
REASON_REINSPECTION_PASSED = "FAULT_REINSPECTION_PASSED_LOCK_RELEASED"
REASON_REINSPECTION_FAILED = "FAULT_REINSPECTION_FAILED_LOCK_RETAINED"
REASON_TARGET_LINEAGE_LOCK_UNCHANGED = "TARGET_LINEAGE_LOCK_UNCHANGED"
REASON_NO_MATCHING_LOCK = "NO_MATCHING_TOMBSTONE_LOCK"


def derive_tombstone_window_id(
    cutter_id: str,
    epoch_id: str,
    fault_code: str,
    lock_start: int,
    lock_end: int,
) -> str:
    """Deterministic window identity for one half-open maintenance interval.

    Two aborts for the same cutter/epoch/fault but different intervals are
    distinct windows and must both stay in force; replaying the exact same
    interval collapses to the same window (idempotent upsert).
    """
    norm_fault = str(fault_code).strip().upper()
    material = "|".join(
        [
            str(cutter_id),
            str(epoch_id),
            norm_fault,
            str(int(lock_start)),
            str(int(lock_end)),
        ]
    )
    return "WIN-" + hashlib.sha1(material.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class TombstoneEntry:
    cutter_id: str
    epoch_id: str
    generation: int
    fault_code: str
    lock_start: int
    lock_end: int
    severity: str
    safety_pinned: bool
    active: bool
    inspector: str
    note: str
    window_id: str = ""
    reinspection_status: str = REINSPECTION_NONE
    reinspection_inspector: str = ""
    reinspection_note: str = ""
    reinspected_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowFilterResult:
    cutter_id: str
    allowed: bool
    reason_code: str
    blocking_fault: str = ""
    window_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReinspectionResult:
    """Verdict of a fault re-inspection (复检) against one cutter/fault."""

    cutter_id: str
    fault_code: str
    passed: bool
    inspector: str
    reason_code: str
    reinspection_status: str = REINSPECTION_NONE
    matched_window_ids: list[str] = field(default_factory=list)
    released_window_ids: list[str] = field(default_factory=list)
    retained_window_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowAdjudication:
    """Per-window ruling produced by a rollback adjudication."""

    window_id: str
    cutter_id: str
    epoch_id: str
    fault_code: str
    lock_start: int
    lock_end: int
    safety_pinned: bool
    in_skipped_epoch: bool
    cutter_in_target_epoch: bool | None
    orphan: bool
    decision: str
    reason_code: str
    restorable: bool
    reinspection_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TombstoneConsistencyReport:
    target_epoch: str
    active_tombstone_count: int
    retracted_count: int
    retained_safety_pinned: list[str]
    orphaned_locks: list[str]
    consistent: bool
    # Extended rollback adjudication ledger (defaulted for backward compatibility).
    released_count: int = 0
    skipped_epochs: list[str] = field(default_factory=list)
    affected_cutter_ids: list[str] = field(default_factory=list)
    restored_cutter_ids: list[str] = field(default_factory=list)
    retained_lock_cutter_ids: list[str] = field(default_factory=list)
    decisions: list[WindowAdjudication] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Rich verdict type: a consistency report that carries every per-window ruling
# and the cutter-number ledger consumed by the audit journal.
RollbackAdjudicationReport = TombstoneConsistencyReport

# Compatibility aliases for the re-inspection verdict / per-window ruling.
ReinspectionRecord = ReinspectionResult
RollbackWindowDecision = WindowAdjudication
WindowRollbackDecision = WindowAdjudication

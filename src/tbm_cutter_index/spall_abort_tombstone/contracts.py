from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_SAFETY_PINNED_FAULTS: frozenset[str] = frozenset(
    {"SEAL_OIL_LEAK", "HUB_CRACK", "BEARING_SEIZE"}
)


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowFilterResult:
    cutter_id: str
    allowed: bool
    reason_code: str
    blocking_fault: str = ""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

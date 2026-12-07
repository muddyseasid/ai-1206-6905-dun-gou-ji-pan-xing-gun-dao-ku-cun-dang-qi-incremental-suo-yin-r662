from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DOWNSTREAM_CACHE_MODULES: tuple[str, ...] = (
    "track_ring_inv_idx",
    "cutter_window_match",
    "tbm_index_journal",
)


@dataclass(frozen=True)
class EpochPointerState:
    active_epoch: str
    generation: int
    config_hash: str
    updated_at: str
    last_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StagedEpochRecord:
    epoch_id: str
    generation: int
    config_hash: str
    parent_epoch: str
    state: str
    segment_digest: str
    doc_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EpochSwitchOutcome:
    action: str
    active_epoch: str
    previous_epoch: str
    generation: int
    config_hash: str
    invalidated_modules: list[str]
    reason_code: str
    journal_seq_id: int
    tombstone_report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

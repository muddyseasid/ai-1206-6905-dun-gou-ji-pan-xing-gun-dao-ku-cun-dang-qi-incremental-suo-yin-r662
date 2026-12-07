from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

NULL_SENTINELS: frozenset[str] = frozenset(
    {
        "",
        "-",
        "--",
        "n/a",
        "na",
        "null",
        "none",
        "未知",
        "待检",
        "tbd",
        "nan",
        "inf",
        "-inf",
        "+inf",
    }
)

ALLOWED_CUTTER_TYPES: frozenset[str] = frozenset({"center_twin", "face_single", "gage_cutter"})

DEFAULT_LIMITS: dict[str, float] = {
    "ring_diameter_mm_min": 380.0,
    "ring_diameter_mm_max": 560.0,
    "blade_width_mm_min": 12.0,
    "blade_width_mm_max": 32.0,
    "track_radius_mm_min": 120.0,
    "track_radius_mm_max": 4200.0,
    "max_wear_mm": 45.0,
    "ucs_mpa_min": 5.0,
    "ucs_mpa_max": 320.0,
}


@dataclass(frozen=True)
class CutterWearDelta:
    cutter_id: str
    event_seq: int
    depot_code: str
    cutter_type: str
    ring_diameter_mm: float
    blade_width_mm: float
    track_radius_mm: float
    wear_mm: float
    ucs_mpa: float
    quartz_pct: float
    cai_abrasivity: float
    avail_start: int
    avail_end: int
    exposure_pos: int
    strata_tags: str
    idempotency_key: str
    payload_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantinedDelta:
    index: int
    cutter_id: str
    idempotency_key: str
    reason_code: str
    detail: str
    raw_record: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntakeBatchSummary:
    batch_id: str
    total_received: int
    accepted: list[CutterWearDelta]
    quarantined: list[QuarantinedDelta]
    dedup_skipped: int
    conflict_count: int
    sentinel_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "total_received": self.total_received,
            "accepted_count": len(self.accepted),
            "quarantined_count": len(self.quarantined),
            "dedup_skipped": self.dedup_skipped,
            "conflict_count": self.conflict_count,
            "sentinel_count": self.sentinel_count,
            "accepted": [item.to_dict() for item in self.accepted],
            "quarantined": [item.to_dict() for item in self.quarantined],
        }

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CutterQuery:
    query_id: str
    text: str
    target_cutter_type: str
    target_ucs_mpa: float
    target_quartz_pct: float
    target_cai: float
    target_track_radius_mm: float
    target_blade_width_mm: float
    req_start: int
    req_end: int
    top_k: int = 5
    bm25_scale_multiplier: float = 1.0
    apply_ips_debias: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchCandidate:
    cutter_id: str
    cutter_type: str
    bm25_score: float
    bm25_rank: int
    cosine_score: float
    cosine_rank: int
    rrf_score: float
    ips_weight: float
    final_fusion_score: float
    wear_mm: float
    ucs_mpa: float
    quartz_pct: float
    cai_abrasivity: float
    track_radius_mm: float
    blade_width_mm: float
    avail_start: int
    avail_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowMatchResponse:
    query_id: str
    epoch_id: str
    config_hash: str
    cache_hit: bool
    total_segment_docs: int
    filtered_out_reasons: dict[str, int]
    candidates: list[MatchCandidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "total_segment_docs": self.total_segment_docs,
            "filtered_out_reasons": dict(self.filtered_out_reasons),
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass
class RetrievalCacheState:
    epoch_id: str = ""
    config_hash: str = ""
    invalidation_count: int = 0
    last_reason: str = ""
    entries: dict[str, WindowMatchResponse] = field(default_factory=dict)

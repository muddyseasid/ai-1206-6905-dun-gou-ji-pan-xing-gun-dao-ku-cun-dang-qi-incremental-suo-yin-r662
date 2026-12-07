from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CutterDocEntry:
    cutter_id: str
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
    track_bucket: str
    ucs_bucket: str
    blade_bucket: str
    term_freqs: dict[str, int]
    doc_len: int
    feature_vector: tuple[float, ...]
    event_seq: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_vector"] = list(self.feature_vector)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CutterDocEntry:
        return cls(
            cutter_id=str(raw["cutter_id"]),
            depot_code=str(raw["depot_code"]),
            cutter_type=str(raw["cutter_type"]),
            ring_diameter_mm=float(raw["ring_diameter_mm"]),
            blade_width_mm=float(raw["blade_width_mm"]),
            track_radius_mm=float(raw["track_radius_mm"]),
            wear_mm=float(raw["wear_mm"]),
            ucs_mpa=float(raw["ucs_mpa"]),
            quartz_pct=float(raw["quartz_pct"]),
            cai_abrasivity=float(raw["cai_abrasivity"]),
            avail_start=int(raw["avail_start"]),
            avail_end=int(raw["avail_end"]),
            exposure_pos=int(raw["exposure_pos"]),
            track_bucket=str(raw["track_bucket"]),
            ucs_bucket=str(raw["ucs_bucket"]),
            blade_bucket=str(raw["blade_bucket"]),
            term_freqs={str(k): int(v) for k, v in raw["term_freqs"].items()},
            doc_len=int(raw["doc_len"]),
            feature_vector=tuple(float(x) for x in raw["feature_vector"]),
            event_seq=int(raw["event_seq"]),
        )


@dataclass(frozen=True)
class SegmentSnapshot:
    epoch_id: str
    config_hash: str
    segment_digest: str
    doc_count: int
    avg_doc_len: float
    docs: dict[str, CutterDocEntry]
    postings: dict[str, tuple[str, ...]]
    doc_freqs: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "segment_digest": self.segment_digest,
            "doc_count": self.doc_count,
            "avg_doc_len": self.avg_doc_len,
            "docs": {cid: doc.to_dict() for cid, doc in sorted(self.docs.items())},
            "postings": {term: list(cids) for term, cids in sorted(self.postings.items())},
            "doc_freqs": dict(sorted(self.doc_freqs.items())),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SegmentSnapshot:
        docs = {cid: CutterDocEntry.from_dict(d) for cid, d in raw["docs"].items()}
        postings = {term: tuple(cids) for term, cids in raw["postings"].items()}
        doc_freqs = {term: int(df) for term, df in raw["doc_freqs"].items()}
        return cls(
            epoch_id=str(raw["epoch_id"]),
            config_hash=str(raw["config_hash"]),
            segment_digest=str(raw["segment_digest"]),
            doc_count=int(raw["doc_count"]),
            avg_doc_len=float(raw["avg_doc_len"]),
            docs=docs,
            postings=postings,
            doc_freqs=doc_freqs,
        )


@dataclass
class SegmentCacheStatus:
    active_epoch: str = ""
    config_hash: str = ""
    segment_digest: str = ""
    valid: bool = False
    invalidation_count: int = 0
    last_invalidation_reason: str = ""
    compiled_lookup: dict[str, tuple[str, ...]] = field(default_factory=dict)

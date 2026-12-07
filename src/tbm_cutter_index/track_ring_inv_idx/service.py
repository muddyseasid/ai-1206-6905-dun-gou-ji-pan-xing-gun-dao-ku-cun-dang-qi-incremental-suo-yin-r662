from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from tbm_cutter_index.cutter_delta_intake.contracts import CutterWearDelta
from tbm_cutter_index.track_ring_inv_idx.contracts import (
    CutterDocEntry,
    SegmentCacheStatus,
    SegmentSnapshot,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fa5]+", re.IGNORECASE)


def compute_track_bucket(track_radius_mm: float) -> str:
    if track_radius_mm < 600.0:
        return "track_center"
    if track_radius_mm < 2600.0:
        return "track_face"
    return "track_gage"


def compute_ucs_bucket(ucs_mpa: float) -> str:
    if ucs_mpa < 60.0:
        return "ucs_soft"
    if ucs_mpa < 140.0:
        return "ucs_medium"
    return "ucs_hard"


def compute_blade_bucket(blade_width_mm: float) -> str:
    width_int = int(round(blade_width_mm))
    return f"blade_{width_int}mm"


def build_feature_vector(
    ucs_mpa: float,
    quartz_pct: float,
    cai_abrasivity: float,
    wear_mm: float,
    track_radius_mm: float,
    blade_width_mm: float,
) -> tuple[float, ...]:
    return (
        round(ucs_mpa / 320.0, 6),
        round(quartz_pct, 6),
        round(cai_abrasivity / 6.5, 6),
        round(max(0.0, 1.0 - wear_mm / 45.0), 6),
        round(track_radius_mm / 4200.0, 6),
        round(blade_width_mm / 32.0, 6),
    )


def tokenize_cutter_terms(
    cutter_type: str,
    track_bucket: str,
    ucs_bucket: str,
    blade_bucket: str,
    strata_tags: str,
) -> list[str]:
    tokens = [
        cutter_type.lower(),
        track_bucket.lower(),
        ucs_bucket.lower(),
        blade_bucket.lower(),
    ]
    tokens.extend(m.group(0).lower() for m in _TOKEN_RE.finditer(strata_tags))
    return tokens


def _delta_to_doc(delta: CutterWearDelta) -> CutterDocEntry:
    track_b = compute_track_bucket(delta.track_radius_mm)
    ucs_b = compute_ucs_bucket(delta.ucs_mpa)
    blade_b = compute_blade_bucket(delta.blade_width_mm)
    tokens = tokenize_cutter_terms(delta.cutter_type, track_b, ucs_b, blade_b, delta.strata_tags)
    tf = dict(Counter(tokens))
    fvec = build_feature_vector(
        ucs_mpa=delta.ucs_mpa,
        quartz_pct=delta.quartz_pct,
        cai_abrasivity=delta.cai_abrasivity,
        wear_mm=delta.wear_mm,
        track_radius_mm=delta.track_radius_mm,
        blade_width_mm=delta.blade_width_mm,
    )
    return CutterDocEntry(
        cutter_id=delta.cutter_id,
        depot_code=delta.depot_code,
        cutter_type=delta.cutter_type,
        ring_diameter_mm=delta.ring_diameter_mm,
        blade_width_mm=delta.blade_width_mm,
        track_radius_mm=delta.track_radius_mm,
        wear_mm=delta.wear_mm,
        ucs_mpa=delta.ucs_mpa,
        quartz_pct=delta.quartz_pct,
        cai_abrasivity=delta.cai_abrasivity,
        avail_start=delta.avail_start,
        avail_end=delta.avail_end,
        exposure_pos=delta.exposure_pos,
        track_bucket=track_b,
        ucs_bucket=ucs_b,
        blade_bucket=blade_b,
        term_freqs=tf,
        doc_len=sum(tf.values()),
        feature_vector=fvec,
        event_seq=delta.event_seq,
    )


def _compute_segment_digest(epoch_id: str, config_hash: str, docs: dict[str, CutterDocEntry]) -> str:
    payload = {
        "epoch_id": epoch_id,
        "config_hash": config_hash,
        "docs": {cid: doc.to_dict() for cid, doc in sorted(docs.items())},
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


class TrackRingIndexService:
    """Builds and incrementally merges inverted segments over TBM cutter track, blade, and strata."""

    def __init__(self) -> None:
        self._cache = SegmentCacheStatus()
        self._cached_snapshot: SegmentSnapshot | None = None

    @property
    def cache_status(self) -> SegmentCacheStatus:
        return self._cache

    def invalidate_cache(self, new_config_hash: str, epoch_id: str, reason: str = "CONFIG_HASH_CHANGED") -> None:
        if (
            self._cache.valid
            and self._cache.config_hash == new_config_hash
            and self._cache.active_epoch == epoch_id
        ):
            return
        self._cache.valid = False
        self._cache.invalidation_count += 1
        self._cache.last_invalidation_reason = f"{reason}:{new_config_hash}"
        self._cache.compiled_lookup.clear()

    def _compile_snapshot(
        self,
        epoch_id: str,
        config_hash: str,
        docs: dict[str, CutterDocEntry],
    ) -> SegmentSnapshot:
        postings_mut: dict[str, list[str]] = {}
        total_len = 0
        ordered_docs = dict(sorted(docs.items()))
        for cid, doc in ordered_docs.items():
            total_len += doc.doc_len
            for term in doc.term_freqs:
                postings_mut.setdefault(term, []).append(cid)
        postings = {term: tuple(sorted(cids)) for term, cids in sorted(postings_mut.items())}
        doc_freqs = {term: len(cids) for term, cids in postings.items()}
        doc_count = len(ordered_docs)
        avg_dl = (total_len / doc_count) if doc_count > 0 else 0.0
        digest = _compute_segment_digest(epoch_id, config_hash, ordered_docs)
        snap = SegmentSnapshot(
            epoch_id=epoch_id,
            config_hash=config_hash,
            segment_digest=digest,
            doc_count=doc_count,
            avg_doc_len=round(avg_dl, 6),
            docs=ordered_docs,
            postings=postings,
            doc_freqs=doc_freqs,
        )
        self._update_cache(snap)
        return snap

    def _update_cache(self, snap: SegmentSnapshot) -> None:
        self._cached_snapshot = snap
        self._cache.active_epoch = snap.epoch_id
        self._cache.config_hash = snap.config_hash
        self._cache.segment_digest = snap.segment_digest
        self._cache.compiled_lookup = dict(snap.postings)
        self._cache.valid = True

    def build_segment(
        self,
        deltas: list[CutterWearDelta],
        epoch_id: str,
        config_hash: str,
    ) -> SegmentSnapshot:
        docs: dict[str, CutterDocEntry] = {}
        for delta in sorted(deltas, key=lambda d: (d.cutter_id, d.event_seq)):
            existing = docs.get(delta.cutter_id)
            if existing is None or delta.event_seq >= existing.event_seq:
                docs[delta.cutter_id] = _delta_to_doc(delta)
        return self._compile_snapshot(epoch_id=epoch_id, config_hash=config_hash, docs=docs)

    def merge_incremental(
        self,
        base_segment: SegmentSnapshot | None,
        deltas: list[CutterWearDelta],
        new_epoch_id: str,
        config_hash: str,
        removed_cutters: set[str] | None = None,
    ) -> SegmentSnapshot:
        merged_docs: dict[str, CutterDocEntry] = dict(base_segment.docs) if base_segment is not None else {}
        if removed_cutters:
            for cid in removed_cutters:
                merged_docs.pop(cid, None)
        for delta in sorted(deltas, key=lambda d: (d.cutter_id, d.event_seq)):
            existing = merged_docs.get(delta.cutter_id)
            if existing is None or delta.event_seq >= existing.event_seq:
                merged_docs[delta.cutter_id] = _delta_to_doc(delta)
        return self._compile_snapshot(epoch_id=new_epoch_id, config_hash=config_hash, docs=merged_docs)

    def get_postings_for_epoch(
        self,
        snapshot: SegmentSnapshot,
        expected_epoch_id: str,
        expected_config_hash: str,
    ) -> tuple[SegmentSnapshot, bool]:
        """Returns active segment postings, forcing cache rebuild if epoch or config_hash drifted."""
        cache_hit = (
            self._cache.valid
            and self._cached_snapshot is not None
            and self._cache.active_epoch == expected_epoch_id
            and self._cache.config_hash == expected_config_hash
            and self._cache.segment_digest == snapshot.segment_digest
        )
        if cache_hit and self._cached_snapshot is not None:
            return self._cached_snapshot, True
        if snapshot.epoch_id != expected_epoch_id or snapshot.config_hash != expected_config_hash:
            rebuilt = self._compile_snapshot(
                epoch_id=expected_epoch_id,
                config_hash=expected_config_hash,
                docs=snapshot.docs,
            )
            return rebuilt, False
        self._update_cache(snapshot)
        return snapshot, False

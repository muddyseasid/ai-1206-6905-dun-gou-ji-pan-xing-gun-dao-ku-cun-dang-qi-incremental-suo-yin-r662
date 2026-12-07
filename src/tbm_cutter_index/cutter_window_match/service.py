from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from tbm_cutter_index.cutter_window_match.contracts import (
    CutterQuery,
    MatchCandidate,
    RetrievalCacheState,
    WindowMatchResponse,
)
from tbm_cutter_index.spall_abort_tombstone.service import SpallAbortTombstoneService
from tbm_cutter_index.track_ring_inv_idx.contracts import SegmentSnapshot
from tbm_cutter_index.track_ring_inv_idx.service import (
    build_feature_vector,
    compute_track_bucket,
    compute_ucs_bucket,
    tokenize_cutter_terms,
)


def compute_bm25_scores(
    snapshot: SegmentSnapshot,
    query_terms: list[str],
    k1: float = 1.4,
    b: float = 0.72,
    scale_multiplier: float = 1.0,
) -> dict[str, float]:
    n_docs = snapshot.doc_count
    if n_docs == 0 or not query_terms:
        return {cid: 0.0 for cid in snapshot.docs}
    avgdl = snapshot.avg_doc_len if snapshot.avg_doc_len > 0.0 else 1.0
    scores: dict[str, float] = {cid: 0.0 for cid in snapshot.docs}
    unique_q = list(dict.fromkeys(query_terms))
    for term in unique_q:
        df = snapshot.doc_freqs.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for cid in snapshot.postings.get(term, ()):
            doc = snapshot.docs[cid]
            tf = doc.term_freqs.get(term, 0)
            if tf <= 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc.doc_len / avgdl))
            scores[cid] += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-12))
    if scale_multiplier != 1.0:
        scores = {cid: val * scale_multiplier for cid, val in scores.items()}
    return scores


def _cosine_similarity(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def compute_cosine_scores(
    snapshot: SegmentSnapshot,
    query_vec: tuple[float, ...],
) -> dict[str, float]:
    return {
        cid: _cosine_similarity(query_vec, doc.feature_vector)
        for cid, doc in snapshot.docs.items()
    }


def fuse_rrf_scores(
    bm25_scores: dict[str, float],
    cosine_scores: dict[str, float],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> dict[str, tuple[float, int, int]]:
    """Computes scale-invariant Reciprocal Rank Fusion scores and source ranks."""
    bm25_ordered = sorted(bm25_scores.items(), key=lambda item: (-item[1], item[0]))
    vec_ordered = sorted(cosine_scores.items(), key=lambda item: (-item[1], item[0]))
    bm25_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_ordered)}
    vec_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(vec_ordered)}

    fused: dict[str, tuple[float, int, int]] = {}
    all_ids = sorted(set(bm25_scores) | set(cosine_scores))
    for cid in all_ids:
        r_b = bm25_ranks.get(cid, len(all_ids) + 1)
        r_v = vec_ranks.get(cid, len(all_ids) + 1)
        score = (bm25_weight / (rrf_k + r_b)) + (vector_weight / (rrf_k + r_v))
        fused[cid] = (score, r_b, r_v)
    return fused


class CutterWindowMatchService:
    """Multi-way RRF retriever with half-open maintenance window & tombstone filtering."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = policy or {}
        bm25_cfg = cfg.get("bm25", {})
        rrf_cfg = cfg.get("rrf", {})
        self.k1 = float(bm25_cfg.get("k1", 1.4))
        self.b = float(bm25_cfg.get("b", 0.72))
        self.rrf_k = int(rrf_cfg.get("k", 60))
        self.bm25_weight = float(rrf_cfg.get("bm25_weight", 1.0))
        self.vector_weight = float(rrf_cfg.get("vector_weight", 1.0))
        self.ips_gamma = float(rrf_cfg.get("ips_gamma", 0.08))
        self._cache = RetrievalCacheState()

    @property
    def cache_state(self) -> RetrievalCacheState:
        return self._cache

    def invalidate_cache(self, new_config_hash: str, epoch_id: str, reason: str = "POLICY_OR_EPOCH_SWITCH") -> None:
        self._cache.entries.clear()
        self._cache.epoch_id = epoch_id
        self._cache.config_hash = new_config_hash
        self._cache.invalidation_count += 1
        self._cache.last_reason = f"{reason}:{new_config_hash}"

    def update_policy(self, policy: dict[str, Any], new_config_hash: str, epoch_id: str) -> None:
        bm25_cfg = policy.get("bm25", {})
        rrf_cfg = policy.get("rrf", {})
        self.k1 = float(bm25_cfg.get("k1", self.k1))
        self.b = float(bm25_cfg.get("b", self.b))
        self.rrf_k = int(rrf_cfg.get("k", self.rrf_k))
        self.bm25_weight = float(rrf_cfg.get("bm25_weight", self.bm25_weight))
        self.vector_weight = float(rrf_cfg.get("vector_weight", self.vector_weight))
        self.ips_gamma = float(rrf_cfg.get("ips_gamma", self.ips_gamma))
        self.invalidate_cache(new_config_hash, epoch_id, reason="POLICY_UPDATED")

    def _query_cache_key(self, query: CutterQuery, snapshot: SegmentSnapshot) -> str:
        payload = {
            "epoch_id": snapshot.epoch_id,
            "config_hash": snapshot.config_hash,
            "segment_digest": snapshot.segment_digest,
            "query": query.to_dict(),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def search(
        self,
        query: CutterQuery,
        snapshot: SegmentSnapshot,
        tombstone_service: SpallAbortTombstoneService,
        active_config_hash: str | None = None,
    ) -> WindowMatchResponse:
        effective_hash = active_config_hash or snapshot.config_hash
        if self._cache.epoch_id != snapshot.epoch_id or self._cache.config_hash != effective_hash:
            self._cache.entries.clear()
            self._cache.epoch_id = snapshot.epoch_id
            self._cache.config_hash = effective_hash

        ckey = self._query_cache_key(query, snapshot)
        if ckey in self._cache.entries and effective_hash == snapshot.config_hash:
            cached = self._cache.entries[ckey]
            return WindowMatchResponse(
                query_id=cached.query_id,
                epoch_id=cached.epoch_id,
                config_hash=cached.config_hash,
                cache_hit=True,
                total_segment_docs=cached.total_segment_docs,
                filtered_out_reasons=dict(cached.filtered_out_reasons),
                candidates=list(cached.candidates),
            )

        q_track_b = compute_track_bucket(query.target_track_radius_mm)
        q_ucs_b = compute_ucs_bucket(query.target_ucs_mpa)
        q_blade_b = f"blade_{int(round(query.target_blade_width_mm))}mm"
        query_terms = tokenize_cutter_terms(
            query.target_cutter_type, q_track_b, q_ucs_b, q_blade_b, query.text
        )
        query_vec = build_feature_vector(
            ucs_mpa=query.target_ucs_mpa,
            quartz_pct=query.target_quartz_pct,
            cai_abrasivity=query.target_cai,
            wear_mm=0.0,
            track_radius_mm=query.target_track_radius_mm,
            blade_width_mm=query.target_blade_width_mm,
        )

        bm25_scores = compute_bm25_scores(
            snapshot,
            query_terms,
            k1=self.k1,
            b=self.b,
            scale_multiplier=query.bm25_scale_multiplier,
        )
        cosine_scores = compute_cosine_scores(snapshot, query_vec)
        rrf_map = fuse_rrf_scores(
            bm25_scores,
            cosine_scores,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            vector_weight=self.vector_weight,
        )

        filtered_reasons: dict[str, int] = {}
        eligible: list[MatchCandidate] = []
        for cid, doc in sorted(snapshot.docs.items()):
            w_res = tombstone_service.check_cutter_window(
                cutter_id=cid,
                avail_start=doc.avail_start,
                avail_end=doc.avail_end,
                req_start=query.req_start,
                req_end=query.req_end,
            )
            if not w_res.allowed:
                filtered_reasons[w_res.reason_code] = filtered_reasons.get(w_res.reason_code, 0) + 1
                continue
            rrf_val, r_b, r_v = rrf_map[cid]
            ips_w = (
                1.0 + self.ips_gamma * math.log1p(max(0, doc.exposure_pos - 1))
                if query.apply_ips_debias
                else 1.0
            )
            final_score = rrf_val * ips_w
            eligible.append(
                MatchCandidate(
                    cutter_id=cid,
                    cutter_type=doc.cutter_type,
                    bm25_score=round(bm25_scores.get(cid, 0.0), 6),
                    bm25_rank=r_b,
                    cosine_score=round(cosine_scores.get(cid, 0.0), 6),
                    cosine_rank=r_v,
                    rrf_score=round(rrf_val, 8),
                    ips_weight=round(ips_w, 6),
                    final_fusion_score=round(final_score, 8),
                    wear_mm=doc.wear_mm,
                    ucs_mpa=doc.ucs_mpa,
                    quartz_pct=doc.quartz_pct,
                    cai_abrasivity=doc.cai_abrasivity,
                    track_radius_mm=doc.track_radius_mm,
                    blade_width_mm=doc.blade_width_mm,
                    avail_start=doc.avail_start,
                    avail_end=doc.avail_end,
                )
            )

        eligible.sort(key=lambda c: (-c.final_fusion_score, c.cutter_id))
        top_candidates = eligible[: max(0, query.top_k)]
        resp = WindowMatchResponse(
            query_id=query.query_id,
            epoch_id=snapshot.epoch_id,
            config_hash=effective_hash,
            cache_hit=False,
            total_segment_docs=snapshot.doc_count,
            filtered_out_reasons=filtered_reasons,
            candidates=top_candidates,
        )
        self._cache.entries[ckey] = resp
        return resp

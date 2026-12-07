from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from tbm_cutter_index.cutter_delta_intake.contracts import (
    ALLOWED_CUTTER_TYPES,
    DEFAULT_LIMITS,
    NULL_SENTINELS,
    CutterWearDelta,
    IntakeBatchSummary,
    QuarantinedDelta,
)

_UNIT_SUFFIX_RE = re.compile(r"(?:\s*(?:mm|mpa|kn|%))+$", re.IGNORECASE)
_FULLWIDTH_TRANS = str.maketrans("０１２３４５６７８９．－＋，", "0123456789.-+,")


class NumericParseError(ValueError):
    """Raised when a raw numeric field fails sentinel or finite-number checks."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


def normalize_numeric_token(raw: Any, field_name: str) -> float:
    if raw is None or isinstance(raw, bool):
        raise NumericParseError("NULL_SENTINEL_VALUE", f"{field_name} is null or boolean")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise NumericParseError("NULL_SENTINEL_VALUE", f"{field_name} is non-finite: {raw}")
        return val
    text = str(raw).translate(_FULLWIDTH_TRANS).strip()
    if text.lower() in NULL_SENTINELS:
        raise NumericParseError("NULL_SENTINEL_VALUE", f"{field_name} hit null sentinel: {raw!r}")
    cleaned = _UNIT_SUFFIX_RE.sub("", text).replace(",", "").strip()
    if cleaned.lower() in NULL_SENTINELS:
        raise NumericParseError("NULL_SENTINEL_VALUE", f"{field_name} hit null sentinel after suffix strip: {raw!r}")
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise NumericParseError("INVALID_NUMERIC_FORMAT", f"{field_name} invalid numeric value: {raw!r}") from exc
    if not math.isfinite(val):
        raise NumericParseError("NULL_SENTINEL_VALUE", f"{field_name} parsed to non-finite value: {raw!r}")
    return val


def _normalize_int_token(raw: Any, field_name: str) -> int:
    val = normalize_numeric_token(raw, field_name)
    if not val.is_integer():
        raise NumericParseError("INVALID_NUMERIC_FORMAT", f"{field_name} must be integer, got {raw!r}")
    return int(val)


def _compute_payload_digest(record: dict[str, Any]) -> str:
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class CutterDeltaIntakeService:
    """Validates, deduplicates, and quarantines raw TBM cutter wear delta events."""

    def __init__(self, limits: dict[str, float] | None = None) -> None:
        self.limits = dict(DEFAULT_LIMITS)
        if limits:
            self.limits.update(limits)
        self._seen_keys: dict[str, str] = {}

    def reset_seen(self) -> None:
        self._seen_keys.clear()

    def _validate_record(self, raw: dict[str, Any]) -> CutterWearDelta:
        cutter_id = str(raw.get("cutter_id", "")).strip()
        if not cutter_id or cutter_id.lower() in NULL_SENTINELS:
            raise NumericParseError("MISSING_CUTTER_ID", "cutter_id is empty or null sentinel")
        depot_code = str(raw.get("depot_code", "")).strip()
        if not depot_code or depot_code.lower() in NULL_SENTINELS:
            raise NumericParseError("MISSING_DEPOT_CODE", "depot_code is empty or null sentinel")
        cutter_type = str(raw.get("cutter_type", "")).strip()
        if cutter_type not in ALLOWED_CUTTER_TYPES:
            raise NumericParseError("INVALID_CUTTER_TYPE", f"Unsupported cutter_type: {cutter_type!r}")

        event_seq = _normalize_int_token(raw.get("event_seq"), "event_seq")
        if event_seq < 1:
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"event_seq must be >= 1, got {event_seq}")

        ring_diameter_mm = normalize_numeric_token(raw.get("ring_diameter_mm"), "ring_diameter_mm")
        blade_width_mm = normalize_numeric_token(raw.get("blade_width_mm"), "blade_width_mm")
        track_radius_mm = normalize_numeric_token(raw.get("track_radius_mm"), "track_radius_mm")
        wear_mm = normalize_numeric_token(raw.get("wear_mm"), "wear_mm")
        ucs_mpa = normalize_numeric_token(raw.get("ucs_mpa"), "ucs_mpa")
        quartz_pct = normalize_numeric_token(raw.get("quartz_pct"), "quartz_pct")
        cai_abrasivity = normalize_numeric_token(raw.get("cai_abrasivity"), "cai_abrasivity")
        avail_start = _normalize_int_token(raw.get("avail_start"), "avail_start")
        avail_end = _normalize_int_token(raw.get("avail_end"), "avail_end")
        exposure_pos = _normalize_int_token(raw.get("exposure_pos", 1), "exposure_pos")

        if not (self.limits["ring_diameter_mm_min"] <= ring_diameter_mm <= self.limits["ring_diameter_mm_max"]):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"ring_diameter_mm out of range: {ring_diameter_mm}")
        if not (self.limits["blade_width_mm_min"] <= blade_width_mm <= self.limits["blade_width_mm_max"]):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"blade_width_mm out of range: {blade_width_mm}")
        if not (self.limits["track_radius_mm_min"] <= track_radius_mm <= self.limits["track_radius_mm_max"]):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"track_radius_mm out of range: {track_radius_mm}")
        if not (0.0 <= wear_mm <= self.limits["max_wear_mm"]):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"wear_mm out of range: {wear_mm}")
        if not (self.limits["ucs_mpa_min"] <= ucs_mpa <= self.limits["ucs_mpa_max"]):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"ucs_mpa out of range: {ucs_mpa}")
        if not (0.0 <= quartz_pct <= 1.0):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"quartz_pct must be in [0, 1], got {quartz_pct}")
        if not (0.1 <= cai_abrasivity <= 6.5):
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"cai_abrasivity out of range: {cai_abrasivity}")
        if avail_start >= avail_end:
            raise NumericParseError("INVALID_HALF_OPEN_WINDOW", f"avail_start ({avail_start}) >= avail_end ({avail_end})")
        if exposure_pos < 1:
            raise NumericParseError("PHYSICAL_RANGE_VIOLATION", f"exposure_pos must be >= 1, got {exposure_pos}")

        strata_tags = str(raw.get("strata_tags", "")).strip()
        idem_key = f"{cutter_id}@{event_seq}#{depot_code}"
        canonical_payload = {
            "cutter_id": cutter_id,
            "event_seq": event_seq,
            "depot_code": depot_code,
            "cutter_type": cutter_type,
            "ring_diameter_mm": round(ring_diameter_mm, 4),
            "blade_width_mm": round(blade_width_mm, 4),
            "track_radius_mm": round(track_radius_mm, 4),
            "wear_mm": round(wear_mm, 4),
            "ucs_mpa": round(ucs_mpa, 4),
            "quartz_pct": round(quartz_pct, 4),
            "cai_abrasivity": round(cai_abrasivity, 4),
            "avail_start": avail_start,
            "avail_end": avail_end,
            "exposure_pos": exposure_pos,
            "strata_tags": strata_tags,
        }
        digest = _compute_payload_digest(canonical_payload)
        return CutterWearDelta(
            cutter_id=cutter_id,
            event_seq=event_seq,
            depot_code=depot_code,
            cutter_type=cutter_type,
            ring_diameter_mm=ring_diameter_mm,
            blade_width_mm=blade_width_mm,
            track_radius_mm=track_radius_mm,
            wear_mm=wear_mm,
            ucs_mpa=ucs_mpa,
            quartz_pct=quartz_pct,
            cai_abrasivity=cai_abrasivity,
            avail_start=avail_start,
            avail_end=avail_end,
            exposure_pos=exposure_pos,
            strata_tags=strata_tags,
            idempotency_key=idem_key,
            payload_digest=digest,
        )

    def ingest_batch(
        self,
        events: list[dict[str, Any]],
        batch_id: str = "BATCH-001",
        external_store: Any | None = None,
    ) -> IntakeBatchSummary:
        accepted: list[CutterWearDelta] = []
        quarantined: list[QuarantinedDelta] = []
        dedup_skipped = 0
        conflict_count = 0
        sentinel_count = 0

        for idx, raw in enumerate(events):
            if not isinstance(raw, dict):
                quarantined.append(
                    QuarantinedDelta(
                        index=idx,
                        cutter_id="",
                        idempotency_key="",
                        reason_code="MALFORMED_RECORD_TYPE",
                        detail="Expected JSON object for cutter delta event",
                        raw_record={"value": str(raw)},
                    )
                )
                continue
            raw_cid = str(raw.get("cutter_id", "")).strip()
            try:
                delta = self._validate_record(raw)
            except NumericParseError as exc:
                if exc.reason_code == "NULL_SENTINEL_VALUE":
                    sentinel_count += 1
                quarantined.append(
                    QuarantinedDelta(
                        index=idx,
                        cutter_id=raw_cid,
                        idempotency_key=f"{raw_cid}@{raw.get('event_seq', '?')}#{raw.get('depot_code', '?')}",
                        reason_code=exc.reason_code,
                        detail=str(exc),
                        raw_record=dict(raw),
                    )
                )
                continue

            if external_store is not None:
                status = external_store.check_and_record_idempotency(
                    delta.idempotency_key, delta.cutter_id, delta.payload_digest
                )
            else:
                prev_digest = self._seen_keys.get(delta.idempotency_key)
                if prev_digest is None:
                    self._seen_keys[delta.idempotency_key] = delta.payload_digest
                    status = "NEW"
                elif prev_digest == delta.payload_digest:
                    status = "IDEMPOTENT_DUPLICATE"
                else:
                    status = "CONFLICT"

            if status == "IDEMPOTENT_DUPLICATE":
                dedup_skipped += 1
                quarantined.append(
                    QuarantinedDelta(
                        index=idx,
                        cutter_id=delta.cutter_id,
                        idempotency_key=delta.idempotency_key,
                        reason_code="DUPLICATE_IDEMPOTENT_SKIP",
                        detail="Identical payload already processed for idempotency key",
                        raw_record=dict(raw),
                    )
                )
                continue
            if status == "CONFLICT":
                conflict_count += 1
                quarantined.append(
                    QuarantinedDelta(
                        index=idx,
                        cutter_id=delta.cutter_id,
                        idempotency_key=delta.idempotency_key,
                        reason_code="DUPLICATE_KEY_CONFLICT",
                        detail="Conflicting payload digest for existing idempotency key",
                        raw_record=dict(raw),
                    )
                )
                continue
            accepted.append(delta)

        return IntakeBatchSummary(
            batch_id=batch_id,
            total_received=len(events),
            accepted=accepted,
            quarantined=quarantined,
            dedup_skipped=dedup_skipped,
            conflict_count=conflict_count,
            sentinel_count=sentinel_count,
        )


def clean_cutter_deltas(
    events: list[dict[str, Any]],
    batch_id: str = "BATCH-001",
    limits: dict[str, float] | None = None,
) -> IntakeBatchSummary:
    svc = CutterDeltaIntakeService(limits=limits)
    return svc.ingest_batch(events, batch_id=batch_id)

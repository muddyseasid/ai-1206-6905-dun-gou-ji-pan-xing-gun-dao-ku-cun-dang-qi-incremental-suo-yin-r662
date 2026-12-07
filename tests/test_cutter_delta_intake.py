from __future__ import annotations

import json
import unittest
from pathlib import Path

from tbm_cutter_index.cutter_delta_intake import (
    CutterDeltaIntakeService,
    clean_cutter_deltas,
    normalize_numeric_token,
)
from tbm_cutter_index.cutter_delta_intake.service import NumericParseError


def _valid_event(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "cutter_id": "0042-C01",
        "event_seq": 1001,
        "depot_code": "DEPOT-03",
        "cutter_type": "center_twin",
        "ring_diameter_mm": 432.0,
        "blade_width_mm": 19.0,
        "track_radius_mm": 210.0,
        "wear_mm": 3.2,
        "ucs_mpa": 95.0,
        "quartz_pct": 0.28,
        "cai_abrasivity": 2.4,
        "avail_start": 1733500000,
        "avail_end": 1733900000,
        "exposure_pos": 1,
        "strata_tags": "composite fault zone",
    }
    base.update(overrides)
    return base


class TestCutterDeltaIntake(unittest.TestCase):
    def test_preserves_leading_zero_cutter_id_and_parses_units(self) -> None:
        ev = _valid_event(
            cutter_id="0007-F02",
            blade_width_mm="19.0 mm",
            ucs_mpa="145.5 MPa",
            wear_mm="４．５",
        )
        summary = clean_cutter_deltas([ev])
        self.assertEqual(len(summary.accepted), 1)
        self.assertEqual(summary.accepted[0].cutter_id, "0007-F02")
        self.assertAlmostEqual(summary.accepted[0].blade_width_mm, 19.0)
        self.assertAlmostEqual(summary.accepted[0].ucs_mpa, 145.5)
        self.assertAlmostEqual(summary.accepted[0].wear_mm, 4.5)

    def test_null_sentinels_quarantined_never_coerced_to_zero(self) -> None:
        events = [
            _valid_event(cutter_id="0042-F01", wear_mm="N/A"),
            _valid_event(cutter_id="0042-F02", event_seq=1002, ucs_mpa="未知"),
            _valid_event(cutter_id="0042-F03", event_seq=1003, quartz_pct="-"),
            _valid_event(cutter_id="0042-F04", event_seq=1004, cai_abrasivity=float("nan")),
        ]
        summary = clean_cutter_deltas(events)
        self.assertEqual(len(summary.accepted), 0)
        self.assertEqual(summary.sentinel_count, 4)
        self.assertTrue(all(q.reason_code == "NULL_SENTINEL_VALUE" for q in summary.quarantined))

    def test_idempotent_duplicate_skipped_and_conflict_isolated(self) -> None:
        ev1 = _valid_event(wear_mm=3.2)
        ev_dup = _valid_event(wear_mm=3.2)
        ev_conflict = _valid_event(wear_mm=8.8)
        svc = CutterDeltaIntakeService()
        summary = svc.ingest_batch([ev1, ev_dup, ev_conflict], batch_id="B-IDEM")
        self.assertEqual(len(summary.accepted), 1)
        self.assertEqual(summary.dedup_skipped, 1)
        self.assertEqual(summary.conflict_count, 1)
        reasons = [q.reason_code for q in summary.quarantined]
        self.assertEqual(reasons, ["DUPLICATE_IDEMPOTENT_SKIP", "DUPLICATE_KEY_CONFLICT"])

    def test_physical_range_and_half_open_window_validation(self) -> None:
        bad_wear = _valid_event(cutter_id="0042-X01", wear_mm=60.0)
        bad_window = _valid_event(cutter_id="0042-X02", event_seq=1002, avail_start=2000, avail_end=2000)
        bad_type = _valid_event(cutter_id="0042-X03", event_seq=1003, cutter_type="drag_bit")
        summary = clean_cutter_deltas([bad_wear, bad_window, bad_type])
        self.assertEqual(len(summary.accepted), 0)
        self.assertEqual(
            [q.reason_code for q in summary.quarantined],
            ["PHYSICAL_RANGE_VIOLATION", "INVALID_HALF_OPEN_WINDOW", "INVALID_CUTTER_TYPE"],
        )

    def test_normalize_numeric_token_rejects_boolean_and_garbage(self) -> None:
        with self.assertRaises(NumericParseError) as ctx_bool:
            normalize_numeric_token(True, "wear_mm")
        self.assertEqual(ctx_bool.exception.reason_code, "NULL_SENTINEL_VALUE")
        with self.assertRaises(NumericParseError) as ctx_bad:
            normalize_numeric_token("19.5abc", "blade_width_mm")
        self.assertEqual(ctx_bad.exception.reason_code, "INVALID_NUMERIC_FORMAT")

    def test_sample_data_deltas_clean_split(self) -> None:
        sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "cutter_wear_deltas.json"
        raw = json.loads(sample_path.read_text(encoding="utf-8"))
        summary = clean_cutter_deltas(raw["events"], batch_id=raw["batch_id"])
        self.assertEqual(len(summary.accepted), 8)
        self.assertEqual(summary.dedup_skipped, 1)
        self.assertEqual(summary.conflict_count, 1)
        self.assertEqual(summary.sentinel_count, 2)

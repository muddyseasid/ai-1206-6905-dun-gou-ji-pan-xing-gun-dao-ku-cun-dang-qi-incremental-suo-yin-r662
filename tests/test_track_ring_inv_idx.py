from __future__ import annotations

import unittest

from tbm_cutter_index.cutter_delta_intake import clean_cutter_deltas
from tbm_cutter_index.track_ring_inv_idx import (
    SegmentSnapshot,
    TrackRingIndexService,
    build_feature_vector,
    compute_track_bucket,
    compute_ucs_bucket,
)


def _sample_deltas() -> list[dict[str, object]]:
    return [
        {
            "cutter_id": "0011-C01",
            "event_seq": 1,
            "depot_code": "DEPOT-01",
            "cutter_type": "center_twin",
            "ring_diameter_mm": 432.0,
            "blade_width_mm": 19.0,
            "track_radius_mm": 220.0,
            "wear_mm": 2.0,
            "ucs_mpa": 85.0,
            "quartz_pct": 0.25,
            "cai_abrasivity": 2.1,
            "avail_start": 1000,
            "avail_end": 5000,
            "exposure_pos": 1,
            "strata_tags": "composite fault zone mudstone",
        },
        {
            "cutter_id": "0011-F02",
            "event_seq": 2,
            "depot_code": "DEPOT-01",
            "cutter_type": "face_single",
            "ring_diameter_mm": 483.0,
            "blade_width_mm": 22.0,
            "track_radius_mm": 1500.0,
            "wear_mm": 4.0,
            "ucs_mpa": 205.0,
            "quartz_pct": 0.45,
            "cai_abrasivity": 3.8,
            "avail_start": 1000,
            "avail_end": 5000,
            "exposure_pos": 2,
            "strata_tags": "granite hard rock quartz",
        },
    ]


class TestTrackRingInvIdx(unittest.TestCase):
    def test_bucket_classification_and_feature_vector(self) -> None:
        self.assertEqual(compute_track_bucket(240.0), "track_center")
        self.assertEqual(compute_track_bucket(1500.0), "track_face")
        self.assertEqual(compute_track_bucket(3100.0), "track_gage")
        self.assertEqual(compute_ucs_bucket(45.0), "ucs_soft")
        self.assertEqual(compute_ucs_bucket(95.0), "ucs_medium")
        self.assertEqual(compute_ucs_bucket(195.0), "ucs_hard")
        vec = build_feature_vector(160.0, 0.5, 3.25, 4.5, 2100.0, 16.0)
        self.assertEqual(len(vec), 6)
        self.assertAlmostEqual(vec[0], 0.5, places=6)

    def test_build_segment_postings_and_doc_freqs(self) -> None:
        deltas = clean_cutter_deltas(_sample_deltas()).accepted
        svc = TrackRingIndexService()
        snap = svc.build_segment(deltas, epoch_id="epoch-1", config_hash="hash-a")
        self.assertEqual(snap.doc_count, 2)
        self.assertIn("granite", snap.postings)
        self.assertEqual(snap.postings["granite"], ("0011-F02",))
        self.assertEqual(snap.doc_freqs["ucs_hard"], 1)
        self.assertGreater(snap.avg_doc_len, 0.0)

    def test_incremental_merge_upserts_without_duplicate_df(self) -> None:
        deltas_v1 = clean_cutter_deltas(_sample_deltas()).accepted
        svc = TrackRingIndexService()
        snap_v1 = svc.build_segment(deltas_v1, epoch_id="epoch-1", config_hash="hash-a")

        updated_raw = _sample_deltas()[1]
        updated_raw["event_seq"] = 10
        updated_raw["strata_tags"] = "basalt extra hard rock"
        deltas_v2 = clean_cutter_deltas([updated_raw]).accepted
        snap_v2 = svc.merge_incremental(snap_v1, deltas_v2, new_epoch_id="epoch-2", config_hash="hash-a")

        self.assertEqual(snap_v2.doc_count, 2)
        self.assertNotIn("granite", snap_v2.postings)
        self.assertEqual(snap_v2.postings["basalt"], ("0011-F02",))
        self.assertEqual(snap_v2.docs["0011-F02"].event_seq, 10)

    def test_incremental_merge_removal_deletes_cutter(self) -> None:
        deltas = clean_cutter_deltas(_sample_deltas()).accepted
        svc = TrackRingIndexService()
        snap_v1 = svc.build_segment(deltas, epoch_id="epoch-1", config_hash="hash-a")
        snap_v2 = svc.merge_incremental(
            snap_v1, [], new_epoch_id="epoch-2", config_hash="hash-a", removed_cutters={"0011-C01"}
        )
        self.assertEqual(snap_v2.doc_count, 1)
        self.assertNotIn("0011-C01", snap_v2.docs)
        self.assertNotIn("mudstone", snap_v2.postings)

    def test_snapshot_json_roundtrip_exact_parity(self) -> None:
        deltas = clean_cutter_deltas(_sample_deltas()).accepted
        svc = TrackRingIndexService()
        snap = svc.build_segment(deltas, epoch_id="epoch-1", config_hash="hash-a")
        restored = SegmentSnapshot.from_dict(snap.to_dict())
        self.assertEqual(restored.segment_digest, snap.segment_digest)
        self.assertEqual(restored.postings, snap.postings)
        self.assertEqual(restored.docs["0011-F02"].feature_vector, snap.docs["0011-F02"].feature_vector)

    def test_config_hash_invalidation_forces_cache_rebuild(self) -> None:
        deltas = clean_cutter_deltas(_sample_deltas()).accepted
        svc = TrackRingIndexService()
        snap = svc.build_segment(deltas, epoch_id="epoch-1", config_hash="hash-a")
        _, hit1 = svc.get_postings_for_epoch(snap, "epoch-1", "hash-a")
        self.assertTrue(hit1)
        svc.invalidate_cache("hash-b", "epoch-1", reason="POLICY_UPDATE")
        self.assertFalse(svc.cache_status.valid)
        rebuilt, hit2 = svc.get_postings_for_epoch(snap, "epoch-1", "hash-b")
        self.assertFalse(hit2)
        self.assertEqual(rebuilt.config_hash, "hash-b")
        self.assertNotEqual(rebuilt.segment_digest, snap.segment_digest)

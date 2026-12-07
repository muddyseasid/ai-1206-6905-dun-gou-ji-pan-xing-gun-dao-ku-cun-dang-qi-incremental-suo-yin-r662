from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tbm_cutter_index.cutter_delta_intake import clean_cutter_deltas
from tbm_cutter_index.cutter_epoch_switch import CutterEpochSwitchService, EpochSwitchError
from tbm_cutter_index.cutter_window_match import CutterQuery, CutterWindowMatchService
from tbm_cutter_index.spall_abort_tombstone import SpallAbortTombstoneService
from tbm_cutter_index.tbm_index_journal import TbmIndexJournalService
from tbm_cutter_index.track_ring_inv_idx import TrackRingIndexService
from tbm_cutter_index.wal_db import StaleGenerationError, WalEpochStore, compute_policy_config_hash


def _sample_events() -> list[dict[str, object]]:
    return [
        {
            "cutter_id": "0042-F01",
            "event_seq": 1,
            "depot_code": "DEPOT-03",
            "cutter_type": "face_single",
            "ring_diameter_mm": 483.0,
            "blade_width_mm": 22.0,
            "track_radius_mm": 1700.0,
            "wear_mm": 2.0,
            "ucs_mpa": 200.0,
            "quartz_pct": 0.45,
            "cai_abrasivity": 3.8,
            "avail_start": 1000,
            "avail_end": 5000,
            "exposure_pos": 1,
            "strata_tags": "granite hard rock",
        }
    ]


class TestCutterEpochSwitch(unittest.TestCase):
    def _setup_services(self, tmpdir: str):
        store = WalEpochStore(Path(tmpdir) / "epoch.sqlite3")
        idx = TrackRingIndexService()
        tomb = SpallAbortTombstoneService()
        match = CutterWindowMatchService()
        journal = TbmIndexJournalService(store=store)
        switcher = CutterEpochSwitchService(store, idx, match, journal, tomb)
        return store, idx, tomb, match, journal, switcher

    def test_stale_generation_switch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, idx, _, _, _, switcher = self._setup_services(tmpdir)
            deltas = clean_cutter_deltas(_sample_events()).accepted
            snap1 = idx.build_segment(deltas, epoch_id="epoch-1", config_hash="cfg-1")
            snap2 = idx.build_segment(deltas, epoch_id="epoch-2", config_hash="cfg-1")
            switcher.stage_epoch(snap1)
            switcher.stage_epoch(snap2)

            gen0 = switcher.current_pointer().generation
            out1 = switcher.switch_epoch("epoch-1", expected_generation=gen0)
            self.assertEqual(out1.active_epoch, "epoch-1")
            self.assertEqual(out1.generation, gen0 + 1)

            with self.assertRaises(StaleGenerationError):
                switcher.switch_epoch("epoch-2", expected_generation=gen0)
            self.assertEqual(switcher.current_pointer().active_epoch, "epoch-1")

    def test_config_hash_invalidates_downstream_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, idx, tomb, match, journal, switcher = self._setup_services(tmpdir)
            policy_v1 = {"bm25": {"k1": 1.4, "b": 0.72}, "rrf": {"k": 60, "ips_gamma": 0.35}}
            hash_v1 = compute_policy_config_hash(policy_v1)
            deltas = clean_cutter_deltas(_sample_events()).accepted
            snap = idx.build_segment(deltas, epoch_id="epoch-1", config_hash=hash_v1)
            switcher.stage_epoch(snap, policy=policy_v1)
            switcher.switch_epoch("epoch-1", expected_generation=0, policy=policy_v1)

            q = CutterQuery(
                query_id="Q1",
                text="granite",
                target_cutter_type="face_single",
                target_ucs_mpa=200.0,
                target_quartz_pct=0.45,
                target_cai=3.8,
                target_track_radius_mm=1700.0,
                target_blade_width_mm=22.0,
                req_start=1200,
                req_end=2000,
            )
            match.search(q, snap, tomb, active_config_hash=hash_v1)
            journal.build_epoch_summary("epoch-1", hash_v1)
            self.assertTrue(idx.cache_status.valid)
            self.assertTrue(journal.cache_status.valid)
            self.assertEqual(len(match.cache_state.entries), 1)

            policy_v2 = {"bm25": {"k1": 1.8, "b": 0.65}, "rrf": {"k": 30, "ips_gamma": 0.5}}
            gen1 = switcher.current_pointer().generation
            out = switcher.rotate_policy_config(policy_v2, expected_generation=gen1)
            self.assertEqual(
                set(out.invalidated_modules),
                {"track_ring_inv_idx", "cutter_window_match", "tbm_index_journal"},
            )
            self.assertFalse(idx.cache_status.valid)
            self.assertFalse(journal.cache_status.valid)
            self.assertEqual(len(match.cache_state.entries), 0)
            db_caches = store.get_cache_states()
            self.assertEqual(db_caches["track_ring_inv_idx"]["config_hash"], out.config_hash)
            self.assertEqual(db_caches["cutter_window_match"]["invalidated"], 1)

    def test_atomic_rollback_restores_previous_epoch_and_tombstone_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, idx, tomb, _, _, switcher = self._setup_services(tmpdir)
            deltas = clean_cutter_deltas(_sample_events()).accepted
            snap1 = idx.build_segment(deltas, epoch_id="epoch-1", config_hash="cfg-1")
            snap2 = idx.build_segment(deltas, epoch_id="epoch-2", config_hash="cfg-1")
            switcher.stage_epoch(snap1)
            switcher.switch_epoch("epoch-1", expected_generation=0)
            switcher.stage_epoch(snap2)
            switcher.switch_epoch("epoch-2", expected_generation=1)

            tomb.record_abort("0042-F01", "epoch-2", 2, "RING_SPALL", 1200, 1800, severity="HIGH")
            rb = switcher.rollback_epoch("epoch-1", expected_generation=2, reason="BAD_SEGMENT_ABORT")
            self.assertEqual(rb.active_epoch, "epoch-1")
            self.assertEqual(rb.previous_epoch, "epoch-2")
            self.assertEqual(len(tomb.all_active_entries()), 0)

    def test_switch_to_missing_epoch_raises_epoch_switch_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, _, _, _, _, switcher = self._setup_services(tmpdir)
            with self.assertRaises(EpochSwitchError):
                switcher.switch_epoch("epoch-missing", expected_generation=0)

    def test_rollback_to_missing_epoch_raises_epoch_switch_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, _, _, _, _, switcher = self._setup_services(tmpdir)
            with self.assertRaises(EpochSwitchError):
                switcher.rollback_epoch("epoch-missing", expected_generation=0)

    def test_load_staged_snapshot_from_wal_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, idx, _, _, _, switcher = self._setup_services(tmpdir)
            deltas = clean_cutter_deltas(_sample_events()).accepted
            snap = idx.build_segment(deltas, epoch_id="epoch-1", config_hash="cfg-1")
            switcher.stage_epoch(snap)
            loaded = switcher.load_epoch_snapshot("epoch-1")
            self.assertEqual(loaded.segment_digest, snap.segment_digest)
            self.assertEqual(loaded.doc_count, 1)

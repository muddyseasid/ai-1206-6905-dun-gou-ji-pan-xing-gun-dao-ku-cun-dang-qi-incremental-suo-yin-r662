from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tbm_cutter_index.spall_abort_tombstone import (
    SpallAbortTombstoneService,
    half_open_contains_window,
    half_open_overlaps,
)
from tbm_cutter_index.wal_db import WalEpochStore


class TestSpallAbortTombstone(unittest.TestCase):
    def test_half_open_maintenance_window_boundary(self) -> None:
        self.assertTrue(half_open_overlaps(100, 200, 150, 250))
        self.assertFalse(half_open_overlaps(100, 200, 200, 300))
        self.assertFalse(half_open_overlaps(200, 300, 100, 200))
        self.assertTrue(half_open_contains_window(100, 500, 100, 500))
        self.assertFalse(half_open_contains_window(100, 500, 100, 501))

        svc = SpallAbortTombstoneService()
        svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", lock_start=1000, lock_end=2000)
        at_start = svc.check_cutter_window("0042-F03", 500, 3000, 1000, 1500)
        self.assertFalse(at_start.allowed)
        self.assertEqual(at_start.reason_code, "TOMBSTONE_MAINTENANCE_LOCKOUT")

        right_at_end = svc.check_cutter_window("0042-F03", 500, 3000, 2000, 2500)
        self.assertTrue(right_at_end.allowed)
        self.assertEqual(right_at_end.reason_code, "WINDOW_AVAILABLE")

        right_before_start = svc.check_cutter_window("0042-F03", 500, 3000, 600, 1000)
        self.assertTrue(right_before_start.allowed)

    def test_adjacent_partitions_no_overlap_no_gap(self) -> None:
        svc = SpallAbortTombstoneService()
        svc.record_abort("0042-F03", "epoch-1", 1, "ECCENTRIC_WEAR", lock_start=1000, lock_end=1500)
        svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", lock_start=1500, lock_end=2000)
        self.assertFalse(svc.check_cutter_window("0042-F03", 500, 3000, 1400, 1500).allowed)
        self.assertFalse(svc.check_cutter_window("0042-F03", 500, 3000, 1500, 1600).allowed)
        self.assertTrue(svc.check_cutter_window("0042-F03", 500, 3000, 2000, 2200).allowed)

    def test_rollback_retracts_staging_fault_but_retains_safety_pinned(self) -> None:
        svc = SpallAbortTombstoneService()
        svc.record_abort("0042-F03", "epoch-2", 2, "RING_SPALL", 1000, 2000, severity="HIGH")
        svc.record_abort("0042-F05", "epoch-2", 2, "SEAL_OIL_LEAK", 1000, 2000, severity="CRITICAL")
        report = svc.rollback_to_epoch(target_epoch="epoch-1", aborted_epochs={"epoch-2"})
        self.assertEqual(report.retracted_count, 1)
        self.assertEqual(report.active_tombstone_count, 1)
        self.assertEqual(report.retained_safety_pinned, ["0042-F05:SEAL_OIL_LEAK"])
        self.assertTrue(svc.check_cutter_window("0042-F03", 500, 3000, 1200, 1400).allowed)
        self.assertFalse(svc.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)

    def test_sqlite_persistence_reload_after_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = WalEpochStore(Path(tmpdir) / "state.sqlite3")
            svc1 = SpallAbortTombstoneService()
            svc1.record_abort("0042-G07", "epoch-1", 1, "SEAL_OIL_LEAK", 1000, 2000, external_store=db)
            svc2 = SpallAbortTombstoneService()
            svc2.load_from_store(db)
            entries = svc2.all_active_entries()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].cutter_id, "0042-G07")
            self.assertTrue(entries[0].safety_pinned)

    def test_consistency_check_detects_orphaned_tombstone(self) -> None:
        svc = SpallAbortTombstoneService()
        svc.record_abort("0042-G99", "epoch-1", 1, "HUB_CRACK", 1000, 2000)
        report = svc.verify_consistency(target_epoch="epoch-1", live_cutter_ids={"0042-C01"})
        self.assertFalse(report.consistent)
        self.assertEqual(report.orphaned_locks, ["0042-G99:HUB_CRACK"])

    def test_invalid_lock_window_raises_value_error(self) -> None:
        svc = SpallAbortTombstoneService()
        with self.assertRaises(ValueError):
            svc.record_abort("0042-C01", "epoch-1", 1, "RING_SPALL", lock_start=2000, lock_end=2000)
        res = svc.check_cutter_window("0042-C01", 1000, 3000, 2500, 2400)
        self.assertFalse(res.allowed)
        self.assertEqual(res.reason_code, "INVALID_REQUEST_WINDOW")

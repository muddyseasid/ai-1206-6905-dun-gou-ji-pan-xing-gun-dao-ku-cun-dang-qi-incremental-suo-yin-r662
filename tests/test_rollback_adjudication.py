from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from tbm_cutter_index.cli import main as cli_main
from tbm_cutter_index.coordinator import CutterIndexCoordinator
from tbm_cutter_index.cutter_delta_intake import clean_cutter_deltas
from tbm_cutter_index.cutter_epoch_switch import CutterEpochSwitchService
from tbm_cutter_index.cutter_window_match import CutterQuery, CutterWindowMatchService
from tbm_cutter_index.http_service import create_app
from tbm_cutter_index.spall_abort_tombstone import (
    DECISION_RETAINED_ORPHAN_LOCK,
    DECISION_RETAINED_SAFETY_LOCK,
    DECISION_RETRACTED_SKIPPED_EPOCH,
    REASON_ORPHAN_LOCK_OWNERSHIP_UNRESOLVED,
    SpallAbortTombstoneService,
    derive_tombstone_window_id,
)
from tbm_cutter_index.tbm_index_journal import TbmIndexJournalService
from tbm_cutter_index.track_ring_inv_idx import TrackRingIndexService
from tbm_cutter_index.wal_db import StaleGenerationError, WalEpochStore


def _one_cutter_event(cutter_id: str = "0042-F01") -> dict[str, object]:
    return {
        "cutter_id": cutter_id,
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


class TestMultiWindowTombstones(unittest.TestCase):
    def test_same_epoch_same_fault_multiple_windows_all_take_effect(self) -> None:
        svc = SpallAbortTombstoneService()
        w1 = svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", 1000, 2000)
        w2 = svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", 3000, 4000)
        self.assertNotEqual(w1.window_id, w2.window_id)
        self.assertEqual(len(svc.all_active_entries()), 2)

        # Each window independently blocks overlapping requests.
        blocked_first = svc.check_cutter_window("0042-F03", 500, 5000, 1500, 1800)
        self.assertFalse(blocked_first.allowed)
        self.assertEqual(blocked_first.reason_code, "TOMBSTONE_MAINTENANCE_LOCKOUT")
        self.assertEqual(blocked_first.window_id, w1.window_id)

        blocked_second = svc.check_cutter_window("0042-F03", 500, 5000, 3500, 3800)
        self.assertFalse(blocked_second.allowed)
        self.assertEqual(blocked_second.window_id, w2.window_id)

        # The gap between the two half-open windows is allocatable.
        gap = svc.check_cutter_window("0042-F03", 500, 5000, 2100, 2900)
        self.assertTrue(gap.allowed, gap.reason_code)

        # Boundary touch semantics are preserved per window.
        self.assertTrue(svc.check_cutter_window("0042-F03", 500, 5000, 2000, 2100).allowed)
        self.assertTrue(svc.check_cutter_window("0042-F03", 500, 5000, 2900, 3000).allowed)

    def test_identical_interval_replays_as_same_window(self) -> None:
        svc = SpallAbortTombstoneService()
        a = svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", 1000, 2000)
        b = svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", 1000, 2000, inspector="OTHER")
        self.assertEqual(a.window_id, b.window_id)
        self.assertEqual(len(svc.all_active_entries()), 1)

    def test_multiple_windows_persist_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = WalEpochStore(Path(tmpdir) / "tomb.sqlite3")
            svc1 = SpallAbortTombstoneService()
            svc1.record_abort("0042-F05", "epoch-1", 1, "SEAL_OIL_LEAK", 1000, 2000, external_store=db)
            svc1.record_abort("0042-F05", "epoch-1", 1, "SEAL_OIL_LEAK", 2500, 3500, external_store=db)
            rows = db.list_tombstones(active_only=False)
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["window_id"] for r in rows}, {e.window_id for e in svc1.all_entries()})

            svc2 = SpallAbortTombstoneService()
            svc2.load_from_store(db)
            windows = svc2.all_active_entries()
            self.assertEqual(len(windows), 2)
            self.assertEqual({(e.lock_start, e.lock_end) for e in windows}, {(1000, 2000), (2500, 3500)})
            self.assertFalse(svc2.check_cutter_window("0042-F05", 500, 4000, 1200, 1600).allowed)
            self.assertFalse(svc2.check_cutter_window("0042-F05", 500, 4000, 2700, 3100).allowed)
            self.assertTrue(svc2.check_cutter_window("0042-F05", 500, 4000, 2100, 2400).allowed)

    def test_legacy_primary_key_schema_is_migrated_to_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.sqlite3"
            legacy = sqlite3.connect(str(db_path))
            legacy.executescript(
                """
                CREATE TABLE tombstone_records (
                    cutter_id TEXT NOT NULL, epoch_id TEXT NOT NULL, fault_code TEXT NOT NULL,
                    lock_start INTEGER NOT NULL, lock_end INTEGER NOT NULL, severity TEXT NOT NULL,
                    safety_pinned INTEGER NOT NULL, active_flag INTEGER NOT NULL,
                    inspector TEXT NOT NULL, note TEXT NOT NULL, recorded_at TEXT NOT NULL,
                    PRIMARY KEY (cutter_id, epoch_id, fault_code)
                );
                INSERT INTO tombstone_records VALUES
                  ('0042-F03','epoch-1','RING_SPALL',1000,2000,'HIGH',0,1,'ZHAO','old','2026-01-01T00:00:00Z');
                """
            )
            legacy.commit()
            legacy.close()

            store = WalEpochStore(db_path)  # triggers migration
            with store.read_conn() as ro_conn:
                cols = {r["name"] for r in ro_conn.execute("PRAGMA table_info(tombstone_records)").fetchall()}
            self.assertIn("window_id", cols)
            self.assertIn("reinspection_status", cols)

            svc = SpallAbortTombstoneService()
            svc.load_from_store(store)
            self.assertEqual(len(svc.all_active_entries()), 1)
            legacy_wid = derive_tombstone_window_id("0042-F03", "epoch-1", "RING_SPALL", 1000, 2000)
            self.assertEqual(svc.all_active_entries()[0].window_id, legacy_wid)

            # A second window for the same cutter/epoch/fault now coexists.
            svc.record_abort("0042-F03", "epoch-1", 1, "RING_SPALL", 2500, 3500, external_store=store)
            self.assertEqual(len(store.list_tombstones(active_only=False)), 2)


class TestReinspectionGate(unittest.TestCase):
    def test_safety_lock_released_only_by_matching_passed_reinspection(self) -> None:
        svc = SpallAbortTombstoneService()
        lock = svc.record_abort(
            "0042-F05", "epoch-2", 2, "SEAL_OIL_LEAK", 1000, 2000,
            severity="CRITICAL", inspector="INSPECTOR-WANG",
        )
        report = svc.rollback_to_epoch("epoch-1", {"epoch-2"})
        self.assertEqual(report.retained_safety_pinned, ["0042-F05:SEAL_OIL_LEAK"])
        self.assertFalse(svc.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)

        # Failed re-inspection keeps the safety lock closed.
        failed = svc.record_reinspection(
            "0042-F05", "SEAL_OIL_LEAK", passed=False, inspector="INSPECTOR-WANG",
            note="渗油仍在",
        )
        self.assertFalse(failed.passed)
        self.assertEqual(failed.retained_window_ids, [lock.window_id])
        self.assertTrue(svc.get_window(lock.window_id).active)
        self.assertFalse(svc.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)

        # A passing inspection for a DIFFERENT fault on the same cutter does not
        # release the oil-leak lock (必须对应故障).
        wrong = svc.record_reinspection("0042-F05", "HUB_CRACK", passed=True)
        self.assertEqual(wrong.reason_code, "NO_MATCHING_TOMBSTONE_LOCK")
        self.assertEqual(wrong.released_window_ids, [])
        self.assertFalse(svc.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)

        # The matching fault re-inspection pass lifts the lock.
        passed = svc.record_reinspection(
            "0042-F05", "SEAL_OIL_LEAK", passed=True,
            inspector="INSPECTOR-WANG", note="复检密封合格",
        )
        self.assertEqual(passed.released_window_ids, [lock.window_id])
        released = svc.get_window(lock.window_id)
        self.assertFalse(released.active)
        self.assertEqual(released.reinspection_status, "PASSED")
        self.assertTrue(svc.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)

    def test_failed_reinspection_state_persists_across_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = WalEpochStore(Path(tmpdir) / "rein.sqlite3")
            svc1 = SpallAbortTombstoneService()
            svc1.record_abort("0042-F05", "epoch-1", 1, "SEAL_OIL_LEAK", 1000, 2000, external_store=db)
            svc1.record_reinspection("0042-F05", "SEAL_OIL_LEAK", passed=False, external_store=db)
            svc2 = SpallAbortTombstoneService()
            svc2.load_from_store(db)
            entry = svc2.all_active_entries()[0]
            self.assertEqual(entry.reinspection_status, "FAILED")
            self.assertTrue(entry.active)
            self.assertFalse(svc2.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)

    def test_passed_reinspection_honored_during_later_rollback(self) -> None:
        svc = SpallAbortTombstoneService()
        svc.record_abort("0042-F05", "epoch-3", 3, "SEAL_OIL_LEAK", 1000, 2000)
        svc.record_reinspection("0042-F05", "SEAL_OIL_LEAK", passed=True, inspector="WANG")
        report = svc.adjudicate_rollback("epoch-1", {"epoch-2", "epoch-3"})
        self.assertEqual(report.active_tombstone_count, 0)
        self.assertEqual(report.restored_cutter_ids, [])  # already released before rollback
        self.assertTrue(svc.check_cutter_window("0042-F05", 500, 3000, 1200, 1400).allowed)


class TestSkipGenerationAndOrphanAdjudication(unittest.TestCase):
    def _setup_chain(self, tmpdir: str):
        store = WalEpochStore(Path(tmpdir) / "chain.sqlite3")
        idx = TrackRingIndexService()
        tomb = SpallAbortTombstoneService()
        match = CutterWindowMatchService()
        journal = TbmIndexJournalService(store=store)
        switcher = CutterEpochSwitchService(store, idx, match, journal, tomb)
        deltas = clean_cutter_deltas([_one_cutter_event()]).accepted
        for epoch_id, gen_expected in (("epoch-1", 0), ("epoch-2", 1), ("epoch-3", 2)):
            snap = idx.build_segment(deltas, epoch_id=epoch_id, config_hash="cfg-1")
            switcher.stage_epoch(snap)
            switcher.switch_epoch(epoch_id, expected_generation=gen_expected)
        return store, idx, tomb, match, journal, switcher

    def test_rollback_skipping_generations_revokes_intermediate_ordinary_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, idx, tomb, match, journal, switcher = self._setup_chain(tmpdir)

            # Ordinary abort in the intermediate skipped generation epoch-2.
            tomb.record_abort("0042-F01", "epoch-2", 2, "RING_SPALL", 1200, 1800, external_store=store)
            # Ordinary abort in the newest generation, on a cutter absent from
            # the target snapshot (still a plain abort -> must be revoked too).
            tomb.record_abort("0042-G88", "epoch-3", 3, "ECCENTRIC_WEAR", 1200, 1800, external_store=store)
            # Safety lock in the newest generation for a cutter the target
            # epoch index does not contain -> orphan safety lock, fail closed.
            tomb.record_abort(
                "0042-G99", "epoch-3", 3, "HUB_CRACK", 1200, 1800, severity="CRITICAL",
                external_store=store,
            )

            rb = switcher.rollback_epoch("epoch-1", expected_generation=3, reason="SKIP_GEN_ROLLBACK")
            self.assertEqual(rb.active_epoch, "epoch-1")
            self.assertEqual(rb.previous_epoch, "epoch-3")
            report = rb.tombstone_report
            self.assertIsNotNone(report)
            self.assertEqual(report["skipped_epochs"], ["epoch-2", "epoch-3"])
            self.assertEqual(report["retracted_count"], 2)
            self.assertEqual(report["active_tombstone_count"], 1)
            self.assertEqual(report["restored_cutter_ids"], ["0042-F01", "0042-G88"])
            self.assertEqual(report["affected_cutter_ids"], ["0042-F01", "0042-G88", "0042-G99"])
            self.assertEqual(report["orphaned_locks"], ["0042-G99:HUB_CRACK"])
            self.assertFalse(report["consistent"])

            decisions = {d["cutter_id"]: d for d in report["decisions"]}
            self.assertEqual(decisions["0042-F01"]["decision"], DECISION_RETRACTED_SKIPPED_EPOCH)
            self.assertTrue(decisions["0042-F01"]["restorable"])
            self.assertEqual(decisions["0042-G88"]["decision"], DECISION_RETRACTED_SKIPPED_EPOCH)
            self.assertEqual(decisions["0042-G99"]["decision"], DECISION_RETAINED_ORPHAN_LOCK)
            self.assertEqual(decisions["0042-G99"]["reason_code"], REASON_ORPHAN_LOCK_OWNERSHIP_UNRESOLVED)
            self.assertFalse(decisions["0042-G99"]["restorable"])

            # Restored schedules are allocatable again ...
            self.assertTrue(tomb.check_cutter_window("0042-F01", 1000, 5000, 1300, 1500).allowed)
            self.assertTrue(tomb.check_cutter_window("0042-G88", 500, 5000, 1300, 1500).allowed)
            # ... while the orphan safety lock still blocks and was never deleted.
            self.assertFalse(tomb.check_cutter_window("0042-G99", 500, 5000, 1300, 1500).allowed)
            self.assertEqual(len(tomb.all_active_entries()), 1)
            persisted = {r["cutter_id"]: r for r in store.list_tombstones(active_only=False)}
            self.assertEqual(persisted["0042-G99"]["active_flag"], 1)
            self.assertEqual(persisted["0042-F01"]["active_flag"], 0)
            self.assertEqual(persisted["0042-G88"]["active_flag"], 0)

            # The audit ledger (hash-chained journal) lists the affected knives.
            rollback_entries = [e for e in journal.list_entries() if e.action == "ROLLBACK"]
            self.assertEqual(len(rollback_entries), 1)
            ledger_report = rollback_entries[0].payload["tombstone_report"]
            self.assertEqual(
                ledger_report["affected_cutter_ids"],
                ["0042-F01", "0042-G88", "0042-G99"],
            )
            chain_ok, _ = journal.verify_hash_chain()
            self.assertTrue(chain_ok)

    def test_safety_lock_present_in_target_is_retained_with_reinspection_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, idx, tomb, match, journal, switcher = self._setup_chain(tmpdir)
            # F01 exists in every snapshot of the chain.
            tomb.record_abort("0042-F01", "epoch-3", 3, "SEAL_OIL_LEAK", 1200, 1800)
            rb = switcher.rollback_epoch("epoch-1", expected_generation=3)
            report = rb.tombstone_report
            self.assertEqual(report["orphaned_locks"], [])
            self.assertTrue(report["consistent"])
            decision = next(d for d in report["decisions"] if d["cutter_id"] == "0042-F01")
            self.assertEqual(decision["decision"], DECISION_RETAINED_SAFETY_LOCK)
            self.assertEqual(decision["reason_code"], "SAFETY_LOCK_REINSPECTION_REQUIRED")
            self.assertFalse(decision["restorable"])
            self.assertFalse(tomb.check_cutter_window("0042-F01", 1000, 5000, 1300, 1500).allowed)

            # Re-inspection pass after the rollback releases the lock and the
            # retrieval path (cache invalidated by the coordinator-less direct
            # service here is not involved; filter reads live state).
            res = tomb.record_reinspection("0042-F01", "SEAL_OIL_LEAK", passed=True)
            self.assertEqual(len(res.released_window_ids), 1)
            self.assertTrue(tomb.check_cutter_window("0042-F01", 1000, 5000, 1300, 1500).allowed)


class TestSwitchFailurePreservesRetrieval(unittest.TestCase):
    POLICY = Path(__file__).resolve().parents[1] / "configs" / "tbm_index_policy.json"
    DATA = Path(__file__).resolve().parents[1] / "sample_data"

    def _query(self) -> CutterQuery:
        return CutterQuery(
            query_id="Q-ROLLBACK-FAIL",
            text="granite hard rock abrasive quartz face cutter low wear",
            target_cutter_type="face_single",
            target_ucs_mpa=210.0,
            target_quartz_pct=0.46,
            target_cai=3.9,
            target_track_radius_mm=1800.0,
            target_blade_width_mm=22.0,
            req_start=1733628800,
            req_end=1733680000,
            top_k=5,
        )

    def test_stale_generation_rollback_keeps_original_search_and_locks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "fail.sqlite3"
            coord = CutterIndexCoordinator(db_path=db_path, policy_path=self.POLICY)
            deltas = json.loads((self.DATA / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
            summary = coord.clean_intake(deltas["events"], batch_id="FAIL-BATCH")
            coord.stage_from_deltas(summary.accepted, epoch_id="epoch-0001", merge_with_active=False)
            gen0 = coord.epoch_service.current_pointer().generation
            coord.publish_epoch("epoch-0001", expected_generation=gen0, reason="STABLE")

            coord.record_spall_abort(
                "0042-F04", "RING_SPALL",
                lock_start=1733620000, lock_end=1733640000,
                severity="HIGH", inspector="INSPECTOR-ZHAO",
            )

            first, _ = coord.search_and_score(self._query())
            first_ids = [c.cutter_id for c in first.candidates]
            self.assertNotIn("0042-F04", first_ids)
            self.assertFalse(first.cache_hit)

            # A concurrent/stale rollback attempt must fail at the CAS ...
            with self.assertRaises(StaleGenerationError):
                coord.rollback_epoch("epoch-0001", expected_generation=999, reason="STALE_ATTEMPT")

            # ... pointer/generation unchanged ...
            ptr = coord.epoch_service.current_pointer()
            self.assertEqual(ptr.active_epoch, "epoch-0001")
            self.assertEqual(ptr.generation, 1)
            # ... the abort lock is still active ...
            self.assertEqual(len(coord.tombstone_service.active_entries_for_cutter("0042-F04")), 1)
            # ... and the original retrieval is served unchanged (cache intact).
            second, _ = coord.search_and_score(self._query())
            second_ids = [c.cutter_id for c in second.candidates]
            self.assertEqual(second_ids, first_ids)
            self.assertTrue(second.cache_hit)
            self.assertNotIn("0042-F04", second_ids)

    def test_http_stale_rollback_returns_409_and_search_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            router = create_app(db_path=Path(tmpdir) / "http_fail.sqlite3", policy_path=self.POLICY)
            deltas = json.loads((self.DATA / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
            status, staged = router.dispatch(
                "POST", "/api/index/stage",
                {"events": deltas["events"], "epoch_id": "epoch-api-1", "merge_with_active": False},
            )
            self.assertEqual(status, 200, staged)
            status, pub = router.dispatch(
                "POST", "/api/epoch/switch", {"target_epoch": "epoch-api-1", "expected_generation": 0}
            )
            self.assertEqual(status, 200, pub)
            router.dispatch(
                "POST", "/api/tombstone/abort",
                {"cutter_id": "0042-F04", "fault_code": "RING_SPALL",
                 "lock_start": 1733620000, "lock_end": 1733640000},
            )
            status, conflict = router.dispatch(
                "POST", "/api/epoch/rollback",
                {"target_epoch": "epoch-api-1", "expected_generation": 999},
            )
            self.assertEqual(status, 409)
            self.assertEqual(conflict["error"], "STALE_GENERATION_CONFLICT")

            status, s_res = router.dispatch(
                "POST", "/api/search/cutters",
                {
                    "query_id": "Q-HTTP-FAIL",
                    "text": "granite hard rock abrasive quartz face cutter low wear",
                    "target_cutter_type": "face_single",
                    "target_ucs_mpa": 210.0,
                    "target_quartz_pct": 0.46,
                    "target_cai": 3.9,
                    "target_track_radius_mm": 1800.0,
                    "target_blade_width_mm": 22.0,
                    "req_start": 1733628800,
                    "req_end": 1733680000,
                    "top_k": 5,
                },
            )
            self.assertEqual(status, 200, s_res)
            self.assertNotIn("0042-F04", [c["cutter_id"] for c in s_res["retrieval"]["candidates"]])


class TestReinspectionAndLedgerHttp(unittest.TestCase):
    POLICY = Path(__file__).resolve().parents[1] / "configs" / "tbm_index_policy.json"
    DATA = Path(__file__).resolve().parents[1] / "sample_data"

    def _soft_rock_query(self) -> dict:
        return {
            "query_id": "Q-SEAL-REIN",
            "text": "mudstone silty soft rock face cutter narrow blade seal",
            "target_cutter_type": "face_single",
            "target_ucs_mpa": 52.0,
            "target_quartz_pct": 0.16,
            "target_cai": 1.4,
            "target_track_radius_mm": 1120.0,
            "target_blade_width_mm": 16.0,
            "req_start": 1733628800,
            "req_end": 1733680000,
            "top_k": 5,
        }

    def test_http_reinspect_gate_and_rollback_ledger_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            router = create_app(db_path=Path(tmpdir) / "rein_http.sqlite3", policy_path=self.POLICY)
            deltas = json.loads((self.DATA / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
            router.dispatch(
                "POST", "/api/index/stage",
                {"events": deltas["events"], "epoch_id": "epoch-api-1", "merge_with_active": False},
            )
            router.dispatch(
                "POST", "/api/epoch/switch", {"target_epoch": "epoch-api-1", "expected_generation": 0}
            )
            st, abort = router.dispatch(
                "POST", "/api/tombstone/abort",
                {
                    "cutter_id": "0042-F05", "fault_code": "SEAL_OIL_LEAK", "severity": "CRITICAL",
                    "lock_start": 1733600000, "lock_end": 1733700000,
                    "inspector": "INSPECTOR-WANG",
                },
            )
            self.assertEqual(st, 200, abort)
            self.assertTrue(abort["safety_pinned"])

            st, rb = router.dispatch(
                "POST", "/api/epoch/rollback",
                {"target_epoch": "epoch-api-1", "expected_generation": 1, "reason": "API_ADJUDICATION"},
            )
            self.assertEqual(st, 200, rb)
            report = rb["tombstone_report"]
            self.assertIsNotNone(report)
            self.assertEqual(report["affected_cutter_ids"], ["0042-F05"])
            decision = report["decisions"][0]
            self.assertEqual(decision["decision"], DECISION_RETAINED_SAFETY_LOCK)
            self.assertFalse(decision["restorable"])

            st, locked_search = router.dispatch("POST", "/api/search/cutters", self._soft_rock_query())
            self.assertEqual(st, 200, locked_search)
            locked_ids = [c["cutter_id"] for c in locked_search["retrieval"]["candidates"]]
            self.assertNotIn("0042-F05", locked_ids)

            # Failed inspection keeps the lock.
            st, fail_res = router.dispatch(
                "POST", "/api/tombstone/reinspect",
                {"cutter_id": "0042-F05", "fault_code": "SEAL_OIL_LEAK", "result": "failed",
                 "inspector": "INSPECTOR-WANG", "note": "仍渗漏"},
            )
            self.assertEqual(st, 200, fail_res)
            self.assertEqual(fail_res["reason_code"], "FAULT_REINSPECTION_FAILED_LOCK_RETAINED")
            st, still_locked = router.dispatch("POST", "/api/search/cutters", self._soft_rock_query())
            self.assertNotIn("0042-F05", [c["cutter_id"] for c in still_locked["retrieval"]["candidates"]])

            # Passing matching inspection releases it.
            st, pass_res = router.dispatch(
                "POST", "/api/tombstone/reinspect",
                {"cutter_id": "0042-F05", "fault_code": "SEAL_OIL_LEAK", "passed": True,
                 "inspector": "INSPECTOR-WANG", "note": "复检合格"},
            )
            self.assertEqual(st, 200, pass_res)
            self.assertEqual(pass_res["reason_code"], "FAULT_REINSPECTION_PASSED_LOCK_RELEASED")
            self.assertEqual(len(pass_res["released_window_ids"]), 1)

            st, tombs = router.dispatch("GET", "/api/tombstones")
            self.assertEqual(st, 200)
            self.assertEqual(tombs["active_count"], 0)

            st, restored_search = router.dispatch("POST", "/api/search/cutters", self._soft_rock_query())
            self.assertEqual(st, 200, restored_search)
            restored_ids = [c["cutter_id"] for c in restored_search["retrieval"]["candidates"]]
            self.assertIn("0042-F05", restored_ids)

            # The reinspection and rollback events are both in the hash chain ledger.
            st, entries = router.dispatch("GET", "/api/journal/entries")
            self.assertEqual(st, 200)
            self.assertTrue(entries["chain_verified"])
            actions = [e["action"] for e in entries["entries"]]
            self.assertIn("ROLLBACK", actions)
            self.assertIn("REINSPECTION", actions)

    def test_cli_reinspect_command_prints_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cli_rein.sqlite3"
            coord = CutterIndexCoordinator(db_path=db_path, policy_path=self.POLICY)
            deltas = json.loads((self.DATA / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
            summary = coord.clean_intake(deltas["events"], batch_id="CLI-REIN")
            coord.stage_from_deltas(summary.accepted, epoch_id="epoch-cli", merge_with_active=False)
            gen = coord.epoch_service.current_pointer().generation
            coord.publish_epoch("epoch-cli", expected_generation=gen)
            coord.record_spall_abort(
                "0042-F05", "SEAL_OIL_LEAK", 1733600000, 1733700000, severity="CRITICAL"
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db-path", str(db_path),
                        "--policy-path", str(self.POLICY),
                        "reinspect",
                        "--cutter-id", "0042-F05",
                        "--fault-code", "SEAL_OIL_LEAK",
                        "--result", "passed",
                        "--inspector", "INSPECTOR-WANG",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["reinspection"]["reason_code"], "FAULT_REINSPECTION_PASSED_LOCK_RELEASED")
            self.assertEqual(payload["active_tombstones"], [])


class TestDataDrivenMultiWindowScenario(unittest.TestCase):
    POLICY = Path(__file__).resolve().parents[1] / "configs" / "tbm_index_policy.json"
    DATA = Path(__file__).resolve().parents[1] / "sample_data"

    def test_degraded_loader_expands_multiple_windows_per_abort(self) -> None:
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "sample_data"
            shutil.copytree(self.DATA, data_dir)
            events_path = data_dir / "spall_abort_events.json"
            payload = json.loads(events_path.read_text(encoding="utf-8"))
            for item in payload["aborts"]:
                if item["cutter_id"] == "0042-F03":
                    # 同代同故障两个检修窗，都必须在回滚裁决中生效并被撤销恢复。
                    item["windows"] = [
                        {"lock_start": 1733600000, "lock_end": 1733628800},
                        {"lock_start": 1733700000, "lock_end": 1733730000},
                    ]
            events_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            coord = CutterIndexCoordinator(db_path=Path(tmpdir) / "multi.sqlite3", policy_path=self.POLICY)
            report = coord.run_degraded(data_dir)
            self.assertEqual(report["aborts_recorded"], 4)
            adjudication = report["rollback"]["tombstone_report"]
            f03_decisions = [d for d in adjudication["decisions"] if d["cutter_id"] == "0042-F03"]
            self.assertEqual(len(f03_decisions), 2)
            self.assertEqual(len({d["window_id"] for d in f03_decisions}), 2)
            self.assertTrue(all(d["decision"] == DECISION_RETRACTED_SKIPPED_EPOCH for d in f03_decisions))
            self.assertEqual(adjudication["retracted_count"], 3)  # 2 F03 windows + G07
            self.assertEqual(adjudication["restored_cutter_ids"], ["0042-F03", "0042-G07"])
            self.assertEqual(adjudication["affected_cutter_ids"], ["0042-F03", "0042-F05", "0042-G07"])
            # Both F03 windows are gone from the active filter state.
            self.assertEqual(coord.tombstone_service.active_entries_for_cutter("0042-F03"), [])
            # The safety oil-leak lock from the fixture still holds.
            f05 = coord.tombstone_service.active_entries_for_cutter("0042-F05")
            self.assertEqual(len(f05), 1)
            self.assertFalse(
                coord.tombstone_service.check_cutter_window(
                    "0042-F05", 1733500000, 1733860000, 1733628800, 1733680000
                ).allowed
            )


if __name__ == "__main__":
    unittest.main()

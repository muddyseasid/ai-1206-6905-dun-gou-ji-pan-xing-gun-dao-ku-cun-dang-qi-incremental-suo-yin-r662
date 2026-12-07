from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tbm_cutter_index.cli import main as cli_main
from tbm_cutter_index.coordinator import CutterIndexCoordinator
from tbm_cutter_index.http_service import create_app


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parents[1]
        self.data_dir = self.project_root / "sample_data"
        self.policy_path = self.project_root / "configs" / "tbm_index_policy.json"

    def test_full_demo_pipeline_and_atomic_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demo.sqlite3"
            export_path = Path(tmpdir) / "export" / "journal.json"
            coord = CutterIndexCoordinator(db_path=db_path, policy_path=self.policy_path)
            report = coord.run_demo(self.data_dir, export_path=export_path)

            self.assertEqual(report["intake"]["accepted"], 8)
            self.assertEqual(report["intake"]["quarantined"], 6)
            self.assertEqual(report["published"]["active_epoch"], "epoch-0001")
            self.assertGreater(report["metrics"]["mean_ndcg_at_k"], 0.7)
            self.assertTrue(export_path.is_file())
            exported = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertTrue(exported["chain_verified"])
            self.assertEqual(exported["epoch_id"], "epoch-0001")

    def test_degraded_spall_abort_rollback_ood_and_empty_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "degraded.sqlite3"
            coord = CutterIndexCoordinator(db_path=db_path, policy_path=self.policy_path)
            report = coord.run_degraded(self.data_dir)

            self.assertEqual(report["rollback"]["active_epoch"], "epoch-0001")
            self.assertEqual(report["rollback"]["previous_epoch"], "epoch-0002")
            self.assertEqual(report["sentinel_count"], 2)
            self.assertEqual(report["conflict_count"], 1)
            self.assertEqual(report["ood_decision"]["decision"], "REJECT_OOD")
            self.assertEqual(report["empty_eval"]["empty_hit_queries"], 1)
            self.assertEqual(report["empty_eval"]["empty_both_queries"], 1)
            pinned_ids = [item["cutter_id"] for item in report["retained_safety_pinned"]]
            self.assertIn("0042-F05", pinned_ids)

    def test_http_router_health_routes_and_publish_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "http.sqlite3"
            router = create_app(db_path=db_path, policy_path=self.policy_path)

            status, health = router.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

            status_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            deltas = json.loads((self.data_dir / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
            st_stage, staged = router.dispatch(
                "POST",
                "/api/index/stage",
                {"events": deltas["events"], "epoch_id": "epoch-api-1", "merge_with_active": False},
            )
            self.assertEqual(st_stage, 200)
            self.assertEqual(staged["intake_accepted"], 8)

            st_pub, pub = router.dispatch(
                "POST",
                "/api/epoch/switch",
                {"target_epoch": "epoch-api-1", "expected_generation": 0},
            )
            self.assertEqual(st_pub, 200)
            self.assertEqual(pub["active_epoch"], "epoch-api-1")

            st_conflict, conflict = router.dispatch(
                "POST",
                "/api/epoch/switch",
                {"target_epoch": "epoch-api-1", "expected_generation": 0},
            )
            self.assertEqual(st_conflict, 409)
            self.assertEqual(conflict["error"], "STALE_GENERATION_CONFLICT")

    def test_http_router_search_abort_and_journal_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "http2.sqlite3"
            export_path = Path(tmpdir) / "journal_api.json"
            router = create_app(db_path=db_path, policy_path=self.policy_path)

            deltas = json.loads((self.data_dir / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
            router.dispatch(
                "POST",
                "/api/index/stage",
                {"events": deltas["events"], "epoch_id": "epoch-api-1", "merge_with_active": False},
            )
            router.dispatch(
                "POST",
                "/api/epoch/switch",
                {"target_epoch": "epoch-api-1", "expected_generation": 0},
            )
            router.dispatch(
                "POST",
                "/api/tombstone/abort",
                {
                    "cutter_id": "0042-F04",
                    "fault_code": "RING_SPALL",
                    "lock_start": 1733620000,
                    "lock_end": 1733640000,
                },
            )
            st_s, s_res = router.dispatch(
                "POST",
                "/api/search/cutters",
                {
                    "query_id": "Q-HTTP",
                    "text": "granite hard rock",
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
            self.assertEqual(st_s, 200)
            hit_ids = [c["cutter_id"] for c in s_res["retrieval"]["candidates"]]
            self.assertNotIn("0042-F04", hit_ids)

            st_exp, exp_res = router.dispatch(
                "POST", "/api/journal/export", {"target_path": str(export_path)}
            )
            self.assertEqual(st_exp, 200)
            self.assertTrue(exp_res["chain_verified"])
            self.assertTrue(export_path.is_file())

    def test_cli_demo_and_degraded_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db1 = Path(tmpdir) / "cli_demo.sqlite3"
            db2 = Path(tmpdir) / "cli_deg.sqlite3"
            exp = Path(tmpdir) / "cli_journal.json"
            rc1 = cli_main(
                [
                    "--db-path",
                    str(db1),
                    "--policy-path",
                    str(self.policy_path),
                    "demo",
                    "--data-dir",
                    str(self.data_dir),
                    "--export-path",
                    str(exp),
                ]
            )
            rc2 = cli_main(
                [
                    "--db-path",
                    str(db2),
                    "--policy-path",
                    str(self.policy_path),
                    "degraded",
                    "--data-dir",
                    str(self.data_dir),
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertTrue(exp.is_file())

    def test_unwritable_wal_db_path_raises_storage_write_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "file_not_dir"
            blocker.write_text("occupied", encoding="utf-8")
            with self.assertRaises(Exception):
                CutterIndexCoordinator(db_path=blocker / "db.sqlite3", policy_path=self.policy_path)

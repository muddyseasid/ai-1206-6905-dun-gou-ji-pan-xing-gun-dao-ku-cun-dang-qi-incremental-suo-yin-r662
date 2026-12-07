from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from tbm_cutter_index.coordinator import CutterIndexCoordinator
from tbm_cutter_index.cutter_hit_metrics.contracts import QueryEvalInput
from tbm_cutter_index.cutter_window_match.contracts import CutterQuery
from tbm_cutter_index.http_service import serve


def _default_db_path() -> str:
    return os.environ.get("TBM_DB_PATH", str(Path(tempfile.gettempdir()) / "tbm_cutter_index.sqlite3"))


def _default_policy_path() -> str | None:
    return os.environ.get("TBM_POLICY_PATH")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tbm-cutter-index",
        description="Metro TBM disc cutter incremental index publisher, rollback, and retrieval CLI",
    )
    parser.add_argument("--db-path", default=_default_db_path(), help="SQLite WAL state database path")
    parser.add_argument("--policy-path", default=_default_policy_path(), help="JSON policy file path")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run normal publish, retrieval, scoring, and metrics demo")
    p_demo.add_argument("--data-dir", default="sample_data", help="Directory containing sample JSON files")
    p_demo.add_argument("--export-path", default=None, help="Optional JSON journal export path")

    p_deg = sub.add_parser("degraded", help="Run dirty intake, spall abort rollback, OOD, and empty-eval demo")
    p_deg.add_argument("--data-dir", default="sample_data", help="Directory containing sample JSON files")

    p_intake = sub.add_parser("intake", help="Clean raw delta events JSON file")
    p_intake.add_argument("--input", required=True, help="Path to delta events JSON")

    p_pub = sub.add_parser("publish", help="Stage deltas from JSON and atomically switch active epoch")
    p_pub.add_argument("--input", required=True, help="Path to delta events JSON")
    p_pub.add_argument("--epoch-id", required=True, help="Target epoch ID")

    p_abort = sub.add_parser("abort", help="Record spall/seal-leak tombstone and optionally rollback")
    p_abort.add_argument("--cutter-id", required=True)
    p_abort.add_argument("--fault-code", required=True)
    p_abort.add_argument("--lock-start", type=int, required=True)
    p_abort.add_argument("--lock-end", type=int, required=True)
    p_abort.add_argument("--severity", default="HIGH")
    p_abort.add_argument("--inspector", default="SYSTEM")
    p_abort.add_argument("--note", default="")
    p_abort.add_argument("--window-id", default=None)
    p_abort.add_argument("--rollback-to", default=None)

    p_rein = sub.add_parser(
        "reinspect",
        help="Record a fault re-inspection; a passing matching inspection releases the safety lock",
    )
    p_rein.add_argument("--cutter-id", required=True)
    p_rein.add_argument("--fault-code", required=True)
    p_rein.add_argument("--result", choices=["passed", "failed"], default="passed")
    p_rein.add_argument("--inspector", default="INSPECTOR")
    p_rein.add_argument("--note", default="")
    p_rein.add_argument("--window-id", default=None)

    p_search = sub.add_parser("search", help="Run multi-way RRF search against active epoch")
    p_search.add_argument("--query-json", required=True, help="Path to query JSON file")

    p_eval = sub.add_parser("eval", help="Compute offline Recall/MRR/NDCG metrics from JSON")
    p_eval.add_argument("--input", required=True, help="Path to evaluation input JSON")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP API server")
    p_serve.add_argument("--host", default=os.environ.get("TBM_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("TBM_PORT", "8000")))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        serve(host=args.host, port=args.port, db_path=args.db_path, policy_path=args.policy_path)
        return 0

    coord = CutterIndexCoordinator(db_path=args.db_path, policy_path=args.policy_path)
    if args.command == "demo":
        res = coord.run_demo(args.data_dir, export_path=args.export_path)
    elif args.command == "degraded":
        res = coord.run_degraded(args.data_dir)
    elif args.command == "intake":
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        res = coord.clean_intake(raw.get("events", raw), batch_id=raw.get("batch_id", "CLI-INTAKE")).to_dict()
    elif args.command == "publish":
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        summary = coord.clean_intake(raw.get("events", raw), batch_id=f"CLI-{args.epoch_id}")
        snap = coord.stage_from_deltas(summary.accepted, epoch_id=args.epoch_id)
        gen = coord.epoch_service.current_pointer().generation
        outcome = coord.publish_epoch(args.epoch_id, expected_generation=gen, reason="CLI_PUBLISH")
        res = {"snapshot_digest": snap.segment_digest, "outcome": outcome.to_dict()}
    elif args.command == "abort":
        entry = coord.record_spall_abort(
            cutter_id=args.cutter_id,
            fault_code=args.fault_code,
            lock_start=args.lock_start,
            lock_end=args.lock_end,
            severity=args.severity,
            inspector=args.inspector,
            note=args.note,
            window_id=args.window_id,
        )
        rollback_out = None
        if args.rollback_to:
            gen = coord.epoch_service.current_pointer().generation
            rollback_out = coord.rollback_epoch(args.rollback_to, expected_generation=gen).to_dict()
        res = {"tombstone": entry.to_dict(), "rollback": rollback_out}
    elif args.command == "reinspect":
        result = coord.record_reinspection(
            cutter_id=args.cutter_id,
            fault_code=args.fault_code,
            passed=(args.result == "passed"),
            inspector=args.inspector,
            note=args.note,
            window_id=args.window_id,
        )
        res = {"reinspection": result.to_dict(), "active_tombstones": [e.to_dict() for e in coord.list_tombstones()]}
    elif args.command == "search":
        q_raw = json.loads(Path(args.query_json).read_text(encoding="utf-8"))
        query = CutterQuery(
            query_id=str(q_raw.get("query_id", "CLI-Q")),
            text=str(q_raw.get("text", "")),
            target_cutter_type=str(q_raw["target_cutter_type"]),
            target_ucs_mpa=float(q_raw["target_ucs_mpa"]),
            target_quartz_pct=float(q_raw["target_quartz_pct"]),
            target_cai=float(q_raw["target_cai"]),
            target_track_radius_mm=float(q_raw["target_track_radius_mm"]),
            target_blade_width_mm=float(q_raw["target_blade_width_mm"]),
            req_start=int(q_raw["req_start"]),
            req_end=int(q_raw["req_end"]),
            top_k=int(q_raw.get("top_k", 5)),
        )
        match_resp, scored = coord.search_and_score(query)
        res = {"retrieval": match_resp.to_dict(), "life_scores": [s.to_dict() for s in scored]}
    elif args.command == "eval":
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        inputs = [
            QueryEvalInput(
                query_id=str(item["query_id"]),
                retrieved_ids=tuple(item.get("retrieved_ids", [])),
                relevant_grades={str(k): float(v) for k, v in item.get("relevant_grades", {}).items()},
                top_k=int(item.get("top_k", 5)),
            )
            for item in raw.get("queries", raw)
        ]
        res = coord.evaluate_queries(inputs).to_dict()
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

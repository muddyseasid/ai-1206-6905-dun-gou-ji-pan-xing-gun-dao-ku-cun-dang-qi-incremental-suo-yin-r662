from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from tbm_cutter_index.coordinator import CutterIndexCoordinator
from tbm_cutter_index.cutter_hit_metrics.contracts import QueryEvalInput
from tbm_cutter_index.cutter_window_match.contracts import CutterQuery
from tbm_cutter_index.ring_life_scorer.contracts import LifeScoreInput
from tbm_cutter_index.tbm_index_journal.service import JournalExportError
from tbm_cutter_index.wal_db import StaleGenerationError

ROUTE_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active epoch check"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API routes"},
    {"method": "GET", "path": "/api/epoch/current", "summary": "Inspect active epoch pointer and cache states"},
    {"method": "POST", "path": "/api/intake/clean", "summary": "Clean and validate cutter wear delta stream"},
    {"method": "POST", "path": "/api/index/stage", "summary": "Clean deltas and stage incremental segment epoch"},
    {"method": "POST", "path": "/api/epoch/switch", "summary": "Atomically switch active epoch with optimistic lock"},
    {"method": "POST", "path": "/api/epoch/rollback", "summary": "Rollback epoch and adjudicate tombstones (skip generations, safety reinspection, orphan locks)"},
    {"method": "POST", "path": "/api/tombstone/abort", "summary": "Record spall/seal-leak abort tombstone (multiple windows per cutter/fault)"},
    {"method": "POST", "path": "/api/tombstone/reinspect", "summary": "Record fault re-inspection; passing matching inspection releases safety locks (alias: /api/tombstone/reinspection)"},
    {"method": "GET", "path": "/api/tombstones", "summary": "List active (or all) tombstone lock windows"},
    {"method": "POST", "path": "/api/search/cutters", "summary": "Multi-way RRF retrieval with half-open window filter"},
    {"method": "POST", "path": "/api/score/ring-life", "summary": "Calibrated batch-invariant ring life & OOD scorer"},
    {"method": "POST", "path": "/api/eval/metrics", "summary": "Zero-division-safe retrieval hit metrics"},
    {"method": "GET", "path": "/api/journal/entries", "summary": "List hash-chained audit journal entries"},
    {"method": "POST", "path": "/api/journal/export", "summary": "Atomically export journal JSON snapshot"},
]


class CutterHttpRouter:
    """Framework-free JSON router callable directly in unit tests or via ThreadingHTTPServer."""

    def __init__(self, coordinator: CutterIndexCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        verb = method.upper().strip()
        path = urlparse(raw_path).path
        body = payload or {}

        try:
            if verb == "GET" and path == "/healthz":
                ptr = self.coordinator.epoch_service.current_pointer()
                return 200, {
                    "status": "ok",
                    "active_epoch": ptr.active_epoch,
                    "generation": ptr.generation,
                    "config_hash": ptr.config_hash,
                }
            if verb == "GET" and path == "/routes":
                return 200, {"routes": ROUTE_MANIFEST}
            if verb == "GET" and path == "/api/epoch/current":
                ptr = self.coordinator.epoch_service.current_pointer()
                return 200, {
                    "pointer": ptr.to_dict(),
                    "snapshots": self.coordinator.store.list_epoch_snapshots(),
                    "caches": self.coordinator.store.get_cache_states(),
                }
            if verb == "POST" and path == "/api/intake/clean":
                events = body.get("events", [])
                batch_id = str(body.get("batch_id", "API-BATCH"))
                persist = bool(body.get("persist_idempotency", True))
                res = self.coordinator.clean_intake(events, batch_id=batch_id, persist_idempotency=persist)
                return 200, res.to_dict()
            if verb == "POST" and path == "/api/index/stage":
                events = body.get("events", [])
                epoch_id = str(body.get("epoch_id", "epoch-0001"))
                merge_active = bool(body.get("merge_with_active", True))
                intake = self.coordinator.clean_intake(events, batch_id=f"STAGE-{epoch_id}")
                snap = self.coordinator.stage_from_deltas(
                    intake.accepted, epoch_id=epoch_id, merge_with_active=merge_active
                )
                return 200, {
                    "intake_accepted": len(intake.accepted),
                    "intake_quarantined": len(intake.quarantined),
                    "snapshot": snap.to_dict(),
                }
            if verb == "POST" and path == "/api/epoch/switch":
                target_epoch = str(body["target_epoch"])
                expected_gen = int(body["expected_generation"])
                reason = str(body.get("reason", "API_EPOCH_SWITCH"))
                outcome = self.coordinator.publish_epoch(
                    epoch_id=target_epoch, expected_generation=expected_gen, reason=reason
                )
                return 200, outcome.to_dict()
            if verb == "POST" and path == "/api/epoch/rollback":
                target_epoch = str(body["target_epoch"])
                expected_gen = int(body["expected_generation"])
                reason = str(body.get("reason", "API_SPALL_ROLLBACK"))
                skipped = body.get("skipped_epochs") or body.get("aborted_epochs")
                live_ids = body.get("live_cutter_ids")
                outcome = self.coordinator.rollback_epoch(
                    target_epoch=target_epoch,
                    expected_generation=expected_gen,
                    reason=reason,
                    skipped_epochs=skipped,
                    live_cutter_ids=live_ids,
                )
                return 200, outcome.to_dict()
            if verb == "POST" and path == "/api/tombstone/abort":
                entry = self.coordinator.record_spall_abort(
                    cutter_id=str(body["cutter_id"]),
                    fault_code=str(body["fault_code"]),
                    lock_start=int(body["lock_start"]),
                    lock_end=int(body["lock_end"]),
                    severity=str(body.get("severity", "HIGH")),
                    inspector=str(body.get("inspector", "API")),
                    note=str(body.get("note", "")),
                )
                return 200, entry.to_dict()
            if verb == "POST" and path in ("/api/tombstone/reinspect", "/api/tombstone/reinspection"):
                if "passed" in body:
                    passed = bool(body["passed"])
                else:
                    passed = str(body.get("result", "passed")).strip().lower() in (
                        "passed",
                        "pass",
                        "ok",
                        "true",
                        "1",
                    )
                result = self.coordinator.record_reinspection(
                    cutter_id=str(body["cutter_id"]),
                    fault_code=str(body["fault_code"]),
                    passed=passed,
                    inspector=str(body.get("inspector", "INSPECTOR")),
                    note=str(body.get("note", "")),
                    window_id=body.get("window_id") or None,
                )
                return 200, result.to_dict()
            if verb == "GET" and path == "/api/tombstones":
                parsed = urlparse(raw_path)
                include_inactive = parsed.query.lower() in (
                    "active_only=false",
                    "include_inactive=1",
                    "all=1",
                )
                entries = self.coordinator.list_tombstones(active_only=not include_inactive)
                return 200, {
                    "active_count": len(self.coordinator.tombstone_service.all_active_entries()),
                    "entries": [e.to_dict() for e in entries],
                }
            if verb == "POST" and path == "/api/search/cutters":
                query = CutterQuery(
                    query_id=str(body.get("query_id", "API-Q")),
                    text=str(body.get("text", "")),
                    target_cutter_type=str(body["target_cutter_type"]),
                    target_ucs_mpa=float(body["target_ucs_mpa"]),
                    target_quartz_pct=float(body["target_quartz_pct"]),
                    target_cai=float(body["target_cai"]),
                    target_track_radius_mm=float(body["target_track_radius_mm"]),
                    target_blade_width_mm=float(body["target_blade_width_mm"]),
                    req_start=int(body["req_start"]),
                    req_end=int(body["req_end"]),
                    top_k=int(body.get("top_k", 5)),
                    bm25_scale_multiplier=float(body.get("bm25_scale_multiplier", 1.0)),
                    apply_ips_debias=bool(body.get("apply_ips_debias", True)),
                )
                match_resp, scored = self.coordinator.search_and_score(query)
                return 200, {
                    "retrieval": match_resp.to_dict(),
                    "life_scores": [s.to_dict() for s in scored],
                }
            if verb == "POST" and path == "/api/score/ring-life":
                raw_items = body.get("items", [])
                masks = body.get("valid_mask")
                items = [
                    LifeScoreInput(
                        sample_id=str(it["sample_id"]),
                        cutter_id=str(it["cutter_id"]),
                        target_ucs_mpa=float(it["target_ucs_mpa"]),
                        target_quartz_pct=float(it["target_quartz_pct"]),
                        target_cai=float(it["target_cai"]),
                        wear_ratio=float(it["wear_ratio"]),
                        track_radius_mm=float(it["track_radius_mm"]),
                        blade_width_mm=float(it["blade_width_mm"]),
                        cutter_ucs_mpa=float(it["cutter_ucs_mpa"]),
                        rrf_score=float(it.get("rrf_score", 0.03)),
                    )
                    for it in raw_items
                ]
                res = self.coordinator.scorer_service.score_batch(items, valid_mask=masks)
                return 200, res.to_dict()
            if verb == "POST" and path == "/api/eval/metrics":
                queries = [
                    QueryEvalInput(
                        query_id=str(q["query_id"]),
                        retrieved_ids=tuple(q.get("retrieved_ids", [])),
                        relevant_grades={str(k): float(v) for k, v in q.get("relevant_grades", {}).items()},
                        top_k=int(q.get("top_k", 5)),
                    )
                    for q in body.get("queries", [])
                ]
                return 200, self.coordinator.evaluate_queries(queries).to_dict()
            if verb == "GET" and path == "/api/journal/entries":
                chain_ok, verified_count = self.coordinator.journal_service.verify_hash_chain()
                entries = [e.to_dict() for e in self.coordinator.journal_service.list_entries()]
                return 200, {"chain_verified": chain_ok, "verified_count": verified_count, "entries": entries}
            if verb == "POST" and path == "/api/journal/export":
                target = str(body.get("target_path", "/tmp/tbm_journal_export.json"))
                res = self.coordinator.export_journal(target)
                return 200, res.to_dict()
            return 404, {"error": "NOT_FOUND", "message": f"No route for {verb} {path}"}
        except StaleGenerationError as exc:
            return 409, {"error": "STALE_GENERATION_CONFLICT", "message": str(exc)}
        except (KeyError, ValueError, TypeError) as exc:
            return 400, {"error": "INVALID_REQUEST", "message": str(exc)}
        except (JournalExportError, RuntimeError) as exc:
            return 500, {"error": "INTERNAL_ERROR", "message": str(exc)}


def create_app(
    db_path: str | Path = "/tmp/tbm_cutter_index.sqlite3",
    policy_path: str | Path | None = None,
) -> CutterHttpRouter:
    coordinator = CutterIndexCoordinator(db_path=db_path, policy_path=policy_path)
    return CutterHttpRouter(coordinator)


def serve(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path = "/tmp/tbm_cutter_index.sqlite3",
    policy_path: str | Path | None = None,
) -> None:
    router = create_app(db_path=db_path, policy_path=policy_path)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status, body = router.dispatch("GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": "INVALID_JSON", "message": str(exc)})
                return
            status, body = router.dispatch("POST", self.path, payload)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()

from __future__ import annotations

import uuid
from typing import Any

from tbm_cutter_index.cutter_epoch_switch.contracts import (
    DOWNSTREAM_CACHE_MODULES,
    EpochPointerState,
    EpochSwitchOutcome,
    StagedEpochRecord,
)
from tbm_cutter_index.cutter_window_match.service import CutterWindowMatchService
from tbm_cutter_index.spall_abort_tombstone.service import SpallAbortTombstoneService
from tbm_cutter_index.tbm_index_journal.service import TbmIndexJournalService
from tbm_cutter_index.track_ring_inv_idx.contracts import SegmentSnapshot
from tbm_cutter_index.track_ring_inv_idx.service import TrackRingIndexService
from tbm_cutter_index.wal_db import (
    StaleGenerationError,
    WalEpochStore,
    compute_policy_config_hash,
)


class EpochSwitchError(RuntimeError):
    """Raised when staging, switching, or rolling back an index epoch fails."""


class CutterEpochSwitchService:
    """Controls atomic epoch switches, WAL optimistic locking, and downstream config_hash invalidation."""

    def __init__(
        self,
        store: WalEpochStore,
        index_service: TrackRingIndexService,
        match_service: CutterWindowMatchService,
        journal_service: TbmIndexJournalService,
        tombstone_service: SpallAbortTombstoneService | None = None,
    ) -> None:
        self.store = store
        self.index_service = index_service
        self.match_service = match_service
        self.journal_service = journal_service
        self.tombstone_service = tombstone_service

    def current_pointer(self) -> EpochPointerState:
        meta = self.store.get_epoch_meta()
        return EpochPointerState(
            active_epoch=str(meta["active_epoch"]),
            generation=int(meta["generation"]),
            config_hash=str(meta["config_hash"]),
            updated_at=str(meta["updated_at"]),
            last_reason=str(meta["last_reason"]),
        )

    def _propagate_invalidation(
        self,
        epoch_id: str,
        new_config_hash: str,
        upstream_digest: str,
        reason: str,
    ) -> list[str]:
        self.index_service.invalidate_cache(new_config_hash, epoch_id, reason=reason)
        self.match_service.invalidate_cache(new_config_hash, epoch_id, reason=reason)
        self.journal_service.invalidate_cache(new_config_hash, epoch_id, reason=reason)

        for mod_name in DOWNSTREAM_CACHE_MODULES:
            self.store.upsert_cache_state(
                module_name=mod_name,
                epoch_id=epoch_id,
                config_hash=new_config_hash,
                upstream_digest=upstream_digest,
                invalidated=True,
                reason=reason,
            )
        return list(DOWNSTREAM_CACHE_MODULES)

    def stage_epoch(
        self,
        snapshot: SegmentSnapshot,
        parent_epoch: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> StagedEpochRecord:
        meta = self.current_pointer()
        eff_parent = parent_epoch or meta.active_epoch
        eff_hash = compute_policy_config_hash(policy) if policy is not None else snapshot.config_hash
        self.store.stage_epoch_snapshot(
            epoch_id=snapshot.epoch_id,
            generation=meta.generation,
            config_hash=eff_hash,
            parent_epoch=eff_parent,
            segment_digest=snapshot.segment_digest,
            manifest=snapshot.to_dict(),
            state="STAGED",
        )
        self.journal_service.record_event(
            tx_id=f"tx-{uuid.uuid4().hex[:12]}",
            action="STAGE",
            epoch_id=snapshot.epoch_id,
            previous_epoch=eff_parent,
            generation=meta.generation,
            config_hash=eff_hash,
            reason_code="EPOCH_STAGED",
            payload={
                "segment_digest": snapshot.segment_digest,
                "doc_count": snapshot.doc_count,
            },
        )
        return StagedEpochRecord(
            epoch_id=snapshot.epoch_id,
            generation=meta.generation,
            config_hash=eff_hash,
            parent_epoch=eff_parent,
            state="STAGED",
            segment_digest=snapshot.segment_digest,
            doc_count=snapshot.doc_count,
        )

    def load_epoch_snapshot(self, epoch_id: str) -> SegmentSnapshot:
        row = self.store.get_epoch_snapshot(epoch_id)
        if row is None:
            raise EpochSwitchError(f"Epoch snapshot not found: {epoch_id}")
        return SegmentSnapshot.from_dict(row["manifest"])

    def resolve_skipped_epochs(
        self,
        target_epoch: str,
        current_epoch: str,
        explicit: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> set[str]:
        """Resolve every generation the rollback jumps over.

        The epoch snapshots record ``parent_epoch`` at staging time, so walking
        the parent chain from the active epoch to the target yields the full
        set of skipped generations (including intermediate ones when a
        rollback skips generations). An explicit set always wins; if the chain
        cannot be walked to the target, fall back to the active epoch only
        (the pre-existing one-step semantics).
        """
        if explicit is not None:
            return {str(epoch) for epoch in explicit if str(epoch) != target_epoch}
        if target_epoch == current_epoch:
            return set()
        rows = self.store.list_epoch_snapshots()
        parent_by_epoch = {
            str(row["epoch_id"]): str(row.get("parent_epoch") or "") for row in rows
        }
        skipped: list[str] = []
        seen: set[str] = set()
        cursor = current_epoch
        while cursor and cursor != target_epoch and cursor not in seen:
            seen.add(cursor)
            skipped.append(cursor)
            cursor = parent_by_epoch.get(cursor, "")
        if cursor == target_epoch:
            return set(skipped)
        return {current_epoch}

    def target_live_cutter_ids(self, target_epoch: str, snap_row: dict[str, Any]) -> set[str] | None:
        """Cutter ids present in the target epoch segment (the rollback view)."""
        manifest = snap_row.get("manifest")
        if not isinstance(manifest, dict):
            snap = self.store.get_epoch_snapshot(target_epoch)
            manifest = snap.get("manifest") if snap else None
        if not isinstance(manifest, dict):
            return None
        docs = manifest.get("docs")
        if isinstance(docs, dict):
            return {str(cid) for cid in docs.keys()}
        if isinstance(docs, list):
            return {str(doc.get("cutter_id")) for doc in docs if isinstance(doc, dict) and doc.get("cutter_id")}
        return None

    def switch_epoch(
        self,
        target_epoch: str,
        expected_generation: int,
        policy: dict[str, Any] | None = None,
        reason: str = "ATOMIC_PUBLISH",
    ) -> EpochSwitchOutcome:
        snap_row = self.store.get_epoch_snapshot(target_epoch)
        if snap_row is None:
            raise EpochSwitchError(f"Cannot switch to missing staged epoch: {target_epoch}")
        if policy is not None:
            new_hash = compute_policy_config_hash(policy)
        else:
            new_hash = str(snap_row["config_hash"])
        upstream_digest = str(snap_row["segment_digest"])

        try:
            updated = self.store.switch_epoch_cas(
                expected_generation=expected_generation,
                target_epoch=target_epoch,
                config_hash=new_hash,
                reason=reason,
                new_state="ACTIVE",
                mark_previous_state="SUPERSEDED",
            )
        except StaleGenerationError:
            raise

        if policy is not None:
            self.match_service.update_policy(policy, new_hash, target_epoch)
        invalidated = self._propagate_invalidation(
            epoch_id=target_epoch,
            new_config_hash=new_hash,
            upstream_digest=upstream_digest,
            reason=reason,
        )
        receipt = self.journal_service.record_event(
            tx_id=f"tx-{uuid.uuid4().hex[:12]}",
            action="PUBLISH",
            epoch_id=target_epoch,
            previous_epoch=str(updated["previous_epoch"]),
            generation=int(updated["generation"]),
            config_hash=new_hash,
            reason_code=reason,
            payload={
                "invalidated_modules": invalidated,
                "segment_digest": upstream_digest,
            },
        )
        return EpochSwitchOutcome(
            action="PUBLISH",
            active_epoch=str(updated["active_epoch"]),
            previous_epoch=str(updated["previous_epoch"]),
            generation=int(updated["generation"]),
            config_hash=new_hash,
            invalidated_modules=invalidated,
            reason_code=reason,
            journal_seq_id=receipt.seq_id,
        )

    def rollback_epoch(
        self,
        target_epoch: str,
        expected_generation: int,
        policy: dict[str, Any] | None = None,
        reason: str = "SPALL_ABORT_ROLLBACK",
        skipped_epochs: set[str] | list[str] | tuple[str, ...] | None = None,
        live_cutter_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> EpochSwitchOutcome:
        snap_row = self.store.get_epoch_snapshot(target_epoch)
        if snap_row is None:
            raise EpochSwitchError(f"Cannot rollback to missing epoch snapshot: {target_epoch}")
        current = self.current_pointer()
        aborted_epoch = current.active_epoch

        # Read-only planning before the CAS: no tombstone/cache state is mutated
        # yet, so a stale-generation switch failure leaves the original retrieval
        # (pointer, tombstones and match cache) exactly as it was.
        resolved_skipped = self.resolve_skipped_epochs(
            target_epoch=target_epoch,
            current_epoch=aborted_epoch,
            explicit=skipped_epochs,
        )
        target_live_ids: set[str] | None
        if live_cutter_ids is not None:
            target_live_ids = {str(cid) for cid in live_cutter_ids}
        elif self.tombstone_service is not None:
            target_live_ids = self.target_live_cutter_ids(target_epoch, snap_row)
        else:
            target_live_ids = None

        new_hash = compute_policy_config_hash(policy) if policy is not None else str(snap_row["config_hash"])
        upstream_digest = str(snap_row["segment_digest"])

        # The epoch pointer CAS is the commit point of the switch. It must run
        # before any rollback side effect; on StaleGenerationError nothing below
        # executes and the original retrieval is preserved.
        updated = self.store.switch_epoch_cas(
            expected_generation=expected_generation,
            target_epoch=target_epoch,
            config_hash=new_hash,
            reason=reason,
            new_state="ACTIVE",
            mark_previous_state="ROLLED_BACK",
        )
        tombstone_report = None
        if self.tombstone_service is not None:
            # rollback_to_epoch now performs the full generation-skip /
            # reinspection / orphan adjudication and returns the extended
            # consistency ledger (decisions + affected cutter ids).
            tombstone_report = self.tombstone_service.rollback_to_epoch(
                target_epoch=target_epoch,
                aborted_epochs=resolved_skipped,
                external_store=self.store,
                live_cutter_ids=target_live_ids,
            )

        if policy is not None:
            self.match_service.update_policy(policy, new_hash, target_epoch)
        invalidated = self._propagate_invalidation(
            epoch_id=target_epoch,
            new_config_hash=new_hash,
            upstream_digest=upstream_digest,
            reason=reason,
        )
        report_dict = tombstone_report.to_dict() if tombstone_report is not None else None
        receipt = self.journal_service.record_event(
            tx_id=f"tx-{uuid.uuid4().hex[:12]}",
            action="ROLLBACK",
            epoch_id=target_epoch,
            previous_epoch=str(updated["previous_epoch"]),
            generation=int(updated["generation"]),
            config_hash=new_hash,
            reason_code=reason,
            payload={
                "invalidated_modules": invalidated,
                "aborted_epoch": aborted_epoch,
                "skipped_epochs": sorted(resolved_skipped),
                "target_live_cutter_count": len(target_live_ids) if target_live_ids is not None else None,
                "tombstone_report": report_dict,
            },
        )
        return EpochSwitchOutcome(
            action="ROLLBACK",
            active_epoch=str(updated["active_epoch"]),
            previous_epoch=str(updated["previous_epoch"]),
            generation=int(updated["generation"]),
            config_hash=new_hash,
            invalidated_modules=invalidated,
            reason_code=reason,
            journal_seq_id=receipt.seq_id,
            tombstone_report=report_dict,
        )

    def rotate_policy_config(
        self,
        new_policy: dict[str, Any],
        expected_generation: int,
        reason: str = "POLICY_CONFIG_ROTATION",
    ) -> EpochSwitchOutcome:
        current = self.current_pointer()
        return self.switch_epoch(
            target_epoch=current.active_epoch,
            expected_generation=expected_generation,
            policy=new_policy,
            reason=reason,
        )

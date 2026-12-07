from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tbm_cutter_index.tbm_index_journal import JournalExportError, TbmIndexJournalService
from tbm_cutter_index.wal_db import WalEpochStore


class TestTbmIndexJournal(unittest.TestCase):
    def test_hash_chain_integrity_across_multiple_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = WalEpochStore(Path(tmpdir) / "journal.sqlite3")
            journal = TbmIndexJournalService(store=store)
            r1 = journal.record_event("tx-1", "STAGE", "epoch-1", "epoch-0", 0, "cfg-1", "STAGED", {"docs": 8})
            r2 = journal.record_event("tx-2", "PUBLISH", "epoch-1", "epoch-0", 1, "cfg-1", "PUBLISHED", {"ok": True})
            r3 = journal.record_event("tx-3", "ROLLBACK", "epoch-0", "epoch-1", 2, "cfg-1", "ABORT", {"fault": "SPALL"})
            self.assertEqual(r2.prev_hash, r1.entry_hash)
            self.assertEqual(r3.prev_hash, r2.entry_hash)
            verified, count = journal.verify_hash_chain()
            self.assertTrue(verified)
            self.assertEqual(count, 3)

    def test_tampered_journal_entry_fails_chain_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = WalEpochStore(Path(tmpdir) / "tamper.sqlite3")
            journal = TbmIndexJournalService(store=store)
            journal.record_event("tx-1", "PUBLISH", "epoch-1", "epoch-0", 1, "cfg-1", "OK", {"count": 5})
            with store.begin_immediate() as conn:
                conn.execute("UPDATE journal_entries SET reason_code = 'TAMPERED' WHERE seq_id = 1")
            verified, bad_seq = journal.verify_hash_chain()
            self.assertFalse(verified)
            self.assertEqual(bad_seq, 1)

    def test_atomic_json_export_writes_valid_summary_and_replaces(self) -> None:
        journal = TbmIndexJournalService(store=None)
        journal.record_event("tx-1", "PUBLISH", "epoch-1", "epoch-0", 1, "cfg-a", "INIT", {"n": 2})
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "exports" / "epoch_journal.json"
            res1 = journal.export_atomic_json(dest, "epoch-1", "cfg-a")
            self.assertTrue(dest.is_file())
            self.assertTrue(res1.chain_verified)
            self.assertFalse(res1.from_cache)
            data = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(data["entry_count"], 1)

            res2 = journal.export_atomic_json(dest, "epoch-1", "cfg-a")
            self.assertTrue(res2.from_cache)

    def test_export_unwritable_file_parent_raises_journal_export_error(self) -> None:
        journal = TbmIndexJournalService(store=None)
        journal.record_event("tx-1", "PUBLISH", "epoch-1", "epoch-0", 1, "cfg-a", "INIT")
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "not_a_directory"
            blocker.write_text("file-blocker", encoding="utf-8")
            with self.assertRaises(JournalExportError):
                journal.export_atomic_json(blocker / "nested.json", "epoch-1", "cfg-a")

    def test_config_hash_cache_invalidation_clears_cached_summary(self) -> None:
        journal = TbmIndexJournalService(store=None)
        journal.record_event("tx-1", "PUBLISH", "epoch-1", "epoch-0", 1, "cfg-a", "INIT")
        _, hit1 = journal.build_epoch_summary("epoch-1", "cfg-a")
        self.assertFalse(hit1)
        _, hit2 = journal.build_epoch_summary("epoch-1", "cfg-a")
        self.assertTrue(hit2)

        journal.invalidate_cache("cfg-b", "epoch-1", reason="POLICY_CHANGED")
        self.assertFalse(journal.cache_status.valid)
        self.assertEqual(journal.cache_status.invalidation_count, 1)
        _, hit3 = journal.build_epoch_summary("epoch-1", "cfg-b")
        self.assertFalse(hit3)

    def test_in_memory_and_sqlite_action_counts_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = WalEpochStore(Path(tmpdir) / "counts.sqlite3")
            j_db = TbmIndexJournalService(store=store)
            j_mem = TbmIndexJournalService(store=None)
            for j in (j_db, j_mem):
                j.record_event("t1", "STAGE", "e1", "e0", 0, "c1", "S")
                j.record_event("t2", "PUBLISH", "e1", "e0", 1, "c1", "P")
            s_db, _ = j_db.build_epoch_summary("e1", "c1")
            s_mem, _ = j_mem.build_epoch_summary("e1", "c1")
            self.assertEqual(s_db["action_counts"], s_mem["action_counts"])

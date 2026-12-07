from __future__ import annotations

import unittest

from tbm_cutter_index.cutter_hit_metrics import (
    CutterHitMetricsService,
    QueryEvalInput,
    evaluate_calibration_buckets,
    evaluate_single_query,
)


class TestCutterHitMetrics(unittest.TestCase):
    def test_empty_hits_and_all_negative_no_div_zero(self) -> None:
        q_empty_hits = QueryEvalInput(
            query_id="Q-NO-HITS",
            retrieved_ids=(),
            relevant_grades={"0042-F04": 3.0},
            top_k=5,
        )
        q_no_rel = QueryEvalInput(
            query_id="Q-ALL-NEG",
            retrieved_ids=("0042-F04", "0042-F06"),
            relevant_grades={"0042-C01": 0.0},
            top_k=5,
        )
        q_empty_both = QueryEvalInput(
            query_id="Q-EMPTY-BOTH",
            retrieved_ids=(),
            relevant_grades={},
            top_k=5,
        )

        r_hits = evaluate_single_query(q_empty_hits)
        r_neg = evaluate_single_query(q_no_rel)
        r_both = evaluate_single_query(q_empty_both)
        self.assertEqual(r_hits.status_code, "EMPTY_HITS")
        self.assertTrue(r_hits.valid_for_mean)
        self.assertEqual(r_hits.ndcg_at_k, 0.0)
        self.assertEqual(r_neg.status_code, "NO_RELEVANT_GT")
        self.assertFalse(r_neg.valid_for_mean)
        self.assertEqual(r_both.status_code, "EMPTY_BOTH")
        self.assertFalse(r_both.valid_for_mean)

        summary = CutterHitMetricsService().evaluate_batch([q_empty_hits, q_no_rel, q_empty_both])
        self.assertEqual(summary.total_queries, 3)
        self.assertEqual(summary.evaluable_queries, 1)
        self.assertEqual(summary.empty_hit_queries, 1)
        self.assertEqual(summary.no_relevant_queries, 1)
        self.assertEqual(summary.empty_both_queries, 1)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)

    def test_perfect_ranking_yields_unit_ndcg_and_mrr(self) -> None:
        q = QueryEvalInput(
            query_id="Q-PERF",
            retrieved_ids=("0042-F04", "0042-F06", "0042-G08"),
            relevant_grades={"0042-F04": 3.0, "0042-F06": 2.0, "0042-G08": 1.0},
            top_k=3,
        )
        res = evaluate_single_query(q)
        self.assertEqual(res.status_code, "EVAL_OK")
        self.assertAlmostEqual(res.recall_at_k, 1.0, places=6)
        self.assertAlmostEqual(res.precision_at_k, 1.0, places=6)
        self.assertAlmostEqual(res.mrr_at_k, 1.0, places=6)
        self.assertAlmostEqual(res.ndcg_at_k, 1.0, places=6)

    def test_inverted_ranking_reduces_ndcg_and_mrr(self) -> None:
        q = QueryEvalInput(
            query_id="Q-INV",
            retrieved_ids=("0042-X", "0042-G08", "0042-F04"),
            relevant_grades={"0042-F04": 3.0, "0042-G08": 1.0},
            top_k=3,
        )
        res = evaluate_single_query(q)
        self.assertAlmostEqual(res.mrr_at_k, 0.5, places=6)
        self.assertLess(res.ndcg_at_k, 1.0)
        self.assertGreater(res.ndcg_at_k, 0.0)

    def test_duplicate_retrieved_ids_are_deduplicated(self) -> None:
        q = QueryEvalInput(
            query_id="Q-DUP",
            retrieved_ids=("0042-F04", "0042-F04", "0042-F06"),
            relevant_grades={"0042-F04": 2.0, "0042-F06": 1.0},
            top_k=3,
        )
        res = evaluate_single_query(q)
        self.assertEqual(res.hit_count, 2)
        self.assertAlmostEqual(res.recall_at_k, 1.0, places=6)

    def test_calibration_buckets_compute_empirical_gaps(self) -> None:
        buckets = evaluate_calibration_buckets(
            confidences=[0.15, 0.35, 0.85, 0.92],
            labels=[0, 1, 1, 0],
            num_bins=5,
        )
        self.assertEqual(len(buckets), 5)
        self.assertEqual(buckets[0].count, 1)
        self.assertEqual(buckets[4].count, 2)
        self.assertGreater(buckets[4].abs_gap, 0.3)

    def test_empty_batch_evaluation_returns_zero_summary(self) -> None:
        summary = CutterHitMetricsService().evaluate_batch([])
        self.assertEqual(summary.total_queries, 0)
        self.assertEqual(summary.evaluable_queries, 0)
        self.assertEqual(summary.mean_recall_at_k, 0.0)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)

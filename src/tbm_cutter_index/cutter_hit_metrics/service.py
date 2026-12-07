from __future__ import annotations

import math
from typing import Sequence

from tbm_cutter_index.cutter_hit_metrics.contracts import (
    BatchEvalSummary,
    CalibrationBucketStat,
    QueryEvalInput,
    QueryMetricResult,
)


def _dcg_at_k(gains: Sequence[float]) -> float:
    total = 0.0
    for idx, gain in enumerate(gains):
        if gain > 0.0:
            total += ((2.0 ** gain) - 1.0) / math.log2(idx + 2.0)
    return total


def evaluate_single_query(item: QueryEvalInput) -> QueryMetricResult:
    k = max(0, int(item.top_k))
    dedup_hits: list[str] = []
    seen_hits: set[str] = set()
    for cid in item.retrieved_ids[:k]:
        if cid not in seen_hits:
            seen_hits.add(cid)
            dedup_hits.append(cid)

    positive_rel = {cid: float(g) for cid, g in item.relevant_grades.items() if float(g) > 0.0}
    rel_count = len(positive_rel)
    hit_len = len(dedup_hits)

    if rel_count == 0 and hit_len == 0:
        return QueryMetricResult(
            query_id=item.query_id,
            status_code="EMPTY_BOTH",
            valid_for_mean=False,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr_at_k=0.0,
            ndcg_at_k=0.0,
            hit_count=0,
            relevant_count=0,
        )
    if rel_count == 0:
        return QueryMetricResult(
            query_id=item.query_id,
            status_code="NO_RELEVANT_GT",
            valid_for_mean=False,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr_at_k=0.0,
            ndcg_at_k=0.0,
            hit_count=0,
            relevant_count=0,
        )
    if hit_len == 0:
        return QueryMetricResult(
            query_id=item.query_id,
            status_code="EMPTY_HITS",
            valid_for_mean=True,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr_at_k=0.0,
            ndcg_at_k=0.0,
            hit_count=0,
            relevant_count=rel_count,
        )

    matched = [cid for cid in dedup_hits if cid in positive_rel]
    hit_count = len(matched)
    recall = hit_count / rel_count
    precision = hit_count / hit_len

    mrr = 0.0
    for idx, cid in enumerate(dedup_hits):
        if cid in positive_rel:
            mrr = 1.0 / (idx + 1.0)
            break

    gains = [positive_rel.get(cid, 0.0) for cid in dedup_hits]
    ideal_gains = sorted(positive_rel.values(), reverse=True)[:k]
    dcg = _dcg_at_k(gains)
    idcg = _dcg_at_k(ideal_gains)
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return QueryMetricResult(
        query_id=item.query_id,
        status_code="EVAL_OK",
        valid_for_mean=True,
        recall_at_k=round(recall, 6),
        precision_at_k=round(precision, 6),
        mrr_at_k=round(mrr, 6),
        ndcg_at_k=round(ndcg, 6),
        hit_count=hit_count,
        relevant_count=rel_count,
    )


def evaluate_calibration_buckets(
    confidences: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 5,
) -> list[CalibrationBucketStat]:
    if not confidences or len(confidences) != len(labels) or num_bins <= 0:
        return []
    stats: list[CalibrationBucketStat] = []
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        rows = [
            (float(c), int(y))
            for c, y in zip(confidences, labels)
            if (low <= c <= high if b == num_bins - 1 else low <= c < high)
        ]
        if not rows:
            stats.append(
                CalibrationBucketStat(
                    bucket_index=b,
                    lower_bound=round(low, 4),
                    upper_bound=round(high, 4),
                    count=0,
                    mean_confidence=0.0,
                    empirical_accuracy=0.0,
                    abs_gap=0.0,
                )
            )
            continue
        mean_c = sum(c for c, _ in rows) / len(rows)
        emp_acc = sum(y for _, y in rows) / len(rows)
        stats.append(
            CalibrationBucketStat(
                bucket_index=b,
                lower_bound=round(low, 4),
                upper_bound=round(high, 4),
                count=len(rows),
                mean_confidence=round(mean_c, 6),
                empirical_accuracy=round(emp_acc, 6),
                abs_gap=round(abs(emp_acc - mean_c), 6),
            )
        )
    return stats


class CutterHitMetricsService:
    """Computes zero-division-safe offline retrieval quality and calibration bucket metrics."""

    def evaluate_batch(self, queries: Sequence[QueryEvalInput]) -> BatchEvalSummary:
        results = [evaluate_single_query(q) for q in queries]
        evaluable = [r for r in results if r.valid_for_mean]
        empty_hits = sum(1 for r in results if r.status_code == "EMPTY_HITS")
        no_rel = sum(1 for r in results if r.status_code == "NO_RELEVANT_GT")
        empty_both = sum(1 for r in results if r.status_code == "EMPTY_BOTH")

        if evaluable:
            n = len(evaluable)
            mean_recall = round(sum(r.recall_at_k for r in evaluable) / n, 6)
            mean_prec = round(sum(r.precision_at_k for r in evaluable) / n, 6)
            mean_mrr = round(sum(r.mrr_at_k for r in evaluable) / n, 6)
            mean_ndcg = round(sum(r.ndcg_at_k for r in evaluable) / n, 6)
        else:
            mean_recall = 0.0
            mean_prec = 0.0
            mean_mrr = 0.0
            mean_ndcg = 0.0

        return BatchEvalSummary(
            total_queries=len(results),
            evaluable_queries=len(evaluable),
            empty_hit_queries=empty_hits,
            no_relevant_queries=no_rel,
            empty_both_queries=empty_both,
            mean_recall_at_k=mean_recall,
            mean_precision_at_k=mean_prec,
            mean_mrr_at_k=mean_mrr,
            mean_ndcg_at_k=mean_ndcg,
            per_query=results,
        )

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class QueryEvalInput:
    query_id: str
    retrieved_ids: tuple[str, ...]
    relevant_grades: dict[str, float]
    top_k: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "retrieved_ids": list(self.retrieved_ids),
            "relevant_grades": dict(self.relevant_grades),
            "top_k": self.top_k,
        }


@dataclass(frozen=True)
class QueryMetricResult:
    query_id: str
    status_code: str
    valid_for_mean: bool
    recall_at_k: float
    precision_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    hit_count: int
    relevant_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchEvalSummary:
    total_queries: int
    evaluable_queries: int
    empty_hit_queries: int
    no_relevant_queries: int
    empty_both_queries: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_mrr_at_k: float
    mean_ndcg_at_k: float
    per_query: list[QueryMetricResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "evaluable_queries": self.evaluable_queries,
            "empty_hit_queries": self.empty_hit_queries,
            "no_relevant_queries": self.no_relevant_queries,
            "empty_both_queries": self.empty_both_queries,
            "mean_recall_at_k": self.mean_recall_at_k,
            "mean_precision_at_k": self.mean_precision_at_k,
            "mean_mrr_at_k": self.mean_mrr_at_k,
            "mean_ndcg_at_k": self.mean_ndcg_at_k,
            "per_query": [q.to_dict() for q in self.per_query],
        }


@dataclass(frozen=True)
class CalibrationBucketStat:
    bucket_index: int
    lower_bound: float
    upper_bound: float
    count: int
    mean_confidence: float
    empirical_accuracy: float
    abs_gap: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

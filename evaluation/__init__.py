"""Phase 6 Evaluation Framework Package."""

from evaluation.dataset import EvaluationCase, QueryCategory, get_default_dataset
from evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    hit_rate_at_k,
    reciprocal_rank,
    ndcg_at_k,
    evaluate_retrieval_ranking,
    token_overlap_f1,
    exact_match,
    evaluate_citation_validity,
    is_valid_fallback_response,
)
from evaluation.runner import EvaluationRunner
from evaluation.report import generate_markdown_report, save_results_json, save_markdown_report

__all__ = [
    "EvaluationCase",
    "QueryCategory",
    "get_default_dataset",
    "recall_at_k",
    "precision_at_k",
    "hit_rate_at_k",
    "reciprocal_rank",
    "ndcg_at_k",
    "evaluate_retrieval_ranking",
    "token_overlap_f1",
    "exact_match",
    "evaluate_citation_validity",
    "is_valid_fallback_response",
    "EvaluationRunner",
    "generate_markdown_report",
    "save_results_json",
    "save_markdown_report",
]

"""Evaluation Runner and Benchmark Harness for Phase 6.1.

Executes reproducible retrieval and generation evaluations across:
- Dense vector retrieval (ChromaDB)
- Keyword retrieval (BM25)
- Hybrid retrieval (Reciprocal Rank Fusion)
- Hybrid + Cross-Encoder reranking

Includes:
- Multiple measured repetitions per query
- Latency percentiles (mean, median, p95, min, max)
- Dedicated CrossEncoder verification and diagnostics capture
- Rigorous separation of answerable IR metrics from negative control fallback
"""

import time
import os
import sys
import tracemalloc
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple, Set

from app.config import settings
from app.retrieval import retrieve_chunks
from app.reranker import get_reranker_execution_info
from app.conversation import rewrite_query_for_retrieval
from app.generation import generate_answer, FALLBACK_MESSAGE
from app.main import check_ollama_health
from evaluation.dataset import EvaluationCase, QueryCategory, get_default_dataset
from evaluation.metrics import (
    evaluate_retrieval_ranking,
    token_overlap_f1,
    exact_match,
    evaluate_citation_validity,
    is_valid_fallback_response,
)


def calculate_percentiles(values: List[float]) -> Dict[str, float]:
    """Calculate mean, median, p95, min, max from a list of numerical values."""
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)
    mean_val = sum(s) / n
    if n % 2 == 1:
        median_val = s[n // 2]
    else:
        median_val = (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95_idx = int(round(0.95 * (n - 1)))
    p95_val = s[p95_idx]
    return {
        "mean": round(mean_val, 2),
        "median": round(median_val, 2),
        "p95": round(p95_val, 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
    }


def extract_chunk_identifiers(chunks_with_scores: List[Tuple[Any, float]]) -> List[str]:
    """Extract standardized chunk IDs from retrieved (Document, score) list."""
    ids = []
    for doc, _ in chunks_with_scores:
        cid = doc.metadata.get("chunk_id")
        if not cid:
            src = doc.metadata.get("source", "unknown")
            pg = doc.metadata.get("page", 1)
            cid = f"{src}_p{pg}"
        ids.append(cid)
    return ids


def extract_doc_identifiers(chunks_with_scores: List[Tuple[Any, float]]) -> List[str]:
    """Extract document sources from retrieved chunks."""
    return [doc.metadata.get("source", "") for doc, _ in chunks_with_scores if doc.metadata.get("source")]


class EvaluationRunner:
    """Orchestrates comprehensive RAG evaluations and benchmark measurements."""

    def __init__(
        self,
        dataset: Optional[List[EvaluationCase]] = None,
        k_values: Tuple[int, ...] = (1, 3, 5),
        warmup_iterations: int = 2,
        measured_repetitions: int = 3,
        dataset_version: str = "3.0",
    ):
        self.dataset = dataset if dataset is not None else get_default_dataset()
        self.k_values = k_values
        self.warmup_iterations = max(0, warmup_iterations)
        self.measured_repetitions = max(1, measured_repetitions)
        self.dataset_version = dataset_version
        self.retrieval_modes = ["dense", "keyword", "hybrid", "hybrid_rerank"]

    def warmup(self) -> None:
        """Run warm-up queries across modes to eliminate cold-start timing distortion."""
        for _ in range(self.warmup_iterations):
            try:
                warmup_query = "warmup query initialization"
                for mode in ["dense", "keyword", "hybrid"]:
                    retrieve_chunks(warmup_query, top_k=2, retrieval_mode=mode, enable_reranking=False)
                # Hybrid rerank warmup
                retrieve_chunks(warmup_query, top_k=2, retrieval_mode="hybrid", enable_reranking=True)
            except Exception:
                pass

    def evaluate_retrieval_for_case(
        self,
        case: EvaluationCase,
        mode: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate a single test case for a given retrieval mode with repetitions and latency percentiles."""
        # 1. Resolve query (apply conversational query rewriting for follow-ups)
        effective_query = case.query
        raw_query = case.query
        rewritten = False

        if case.category == QueryCategory.CONVERSATIONAL_FOLLOW_UP and case.chat_history:
            try:
                rewritten_query = rewrite_query_for_retrieval(case.query, chat_history=case.chat_history)
                if rewritten_query and rewritten_query.strip():
                    effective_query = rewritten_query
                    rewritten = True
            except Exception:
                effective_query = case.query

        # 2. Configure mode parameters
        if mode == "hybrid_rerank":
            retrieval_mode = "hybrid"
            enable_rerank = True
        else:
            retrieval_mode = mode
            enable_rerank = False

        # 3. Timed Retrieval Execution with repetitions
        measured_total_latencies: List[float] = []
        step_latencies: Dict[str, List[float]] = {
            "dense_retrieval_ms": [],
            "keyword_retrieval_ms": [],
            "fusion_ms": [],
            "rerank_ms": [],
        }

        retrieved_chunks = []
        last_diagnostics: Dict[str, Any] = {}

        for rep in range(self.measured_repetitions):
            t0 = time.perf_counter()
            chunks, diagnostics = retrieve_chunks(
                query=effective_query,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                enable_reranking=enable_rerank,
                return_diagnostics=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            measured_total_latencies.append(elapsed_ms)

            lat_dict = diagnostics.get("latencies_ms", {})
            for step_k in step_latencies:
                if step_k in lat_dict:
                    step_latencies[step_k].append(lat_dict[step_k])

            if rep == 0:
                retrieved_chunks = chunks
                last_diagnostics = diagnostics

        # Latency statistics
        latency_stats = calculate_percentiles(measured_total_latencies)

        # 4. Extract retrieved IDs
        retrieved_chunk_ids = extract_chunk_identifiers(retrieved_chunks)
        retrieved_doc_names = extract_doc_identifiers(retrieved_chunks)

        # 5. Determine relevant ground-truth set
        relevant_chunks = case.relevant_chunk_ids
        relevant_docs = case.relevant_docs

        # Evaluate at chunk level
        chunk_metrics = evaluate_retrieval_ranking(
            retrieved_identifiers=retrieved_chunk_ids,
            relevant_identifiers=relevant_chunks,
            k_list=self.k_values,
        )

        # Evaluate at document level
        doc_metrics = evaluate_retrieval_ranking(
            retrieved_identifiers=retrieved_doc_names,
            relevant_identifiers=relevant_docs,
            k_list=self.k_values,
        )

        # Extract reranker execution info if present
        reranker_info = last_diagnostics.get("reranker_info", {})

        return {
            "case_id": case.id,
            "category": case.category.value,
            "mode": mode,
            "raw_query": raw_query,
            "effective_query": effective_query,
            "query_rewritten": rewritten,
            "retrieved_count": len(retrieved_chunks),
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "retrieved_doc_names": retrieved_doc_names,
            "chunk_metrics": chunk_metrics,
            "doc_metrics": doc_metrics,
            "repetitions": self.measured_repetitions,
            "latency_stats": latency_stats,
            "total_elapsed_ms": latency_stats["mean"],
            "step_latencies": {k: calculate_percentiles(v) for k, v in step_latencies.items() if v},
            "reranker_info": reranker_info,
        }

    def evaluate_generation_for_case(
        self,
        case: EvaluationCase,
        mode: str = "hybrid",
        enable_reranking: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate end-to-end generation, citations, and grounding for a single test case."""
        effective_query = case.query
        if case.category == QueryCategory.CONVERSATIONAL_FOLLOW_UP and case.chat_history:
            try:
                rewritten = rewrite_query_for_retrieval(case.query, chat_history=case.chat_history)
                if rewritten:
                    effective_query = rewritten
            except Exception:
                effective_query = case.query

        t0 = time.perf_counter()
        try:
            gen_res = generate_answer(
                query=effective_query,
                top_k=settings.RETRIEVAL_TOP_K,
                retrieval_mode=mode,
                enable_reranking=enable_reranking,
                max_distance=settings.RELEVANCE_MAX_DISTANCE,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            generated_answer = gen_res.get("answer", "")
            citations = gen_res.get("citations", [])
            validation = gen_res.get("validation", {})
            short_circuited = gen_res.get("short_circuited", False)

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            generated_answer = f"Error during generation: {exc}"
            citations = []
            validation = {"status": "error", "error": str(exc)}
            short_circuited = False

        # Evaluation of generation outputs
        f1_scores = token_overlap_f1(generated_answer, case.expected_answer)
        em_score = exact_match(generated_answer, case.expected_answer)

        citation_metrics = evaluate_citation_validity(citations, validation)

        is_fallback = is_valid_fallback_response(generated_answer, FALLBACK_MESSAGE) or short_circuited
        if case.category == QueryCategory.NO_ANSWER:
            fallback_correct = is_fallback
        else:
            fallback_correct = not is_fallback

        return {
            "case_id": case.id,
            "category": case.category.value,
            "generated_answer": generated_answer,
            "expected_answer": case.expected_answer,
            "token_f1": f1_scores["f1"],
            "token_precision": f1_scores["precision"],
            "token_recall": f1_scores["recall"],
            "exact_match": em_score,
            "citation_metrics": citation_metrics,
            "is_fallback": is_fallback,
            "fallback_correct": fallback_correct,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def run_full_evaluation(
        self,
        run_generation: bool = True,
    ) -> Dict[str, Any]:
        """Execute complete benchmark suite across all cases and retrieval strategies."""
        self.warmup()

        tracemalloc.start()
        run_start_time = datetime.now(timezone.utc).isoformat()
        start_clock = time.perf_counter()

        ollama_ok, _, _ = check_ollama_health()

        retrieval_evaluations: Dict[str, List[Dict[str, Any]]] = {m: [] for m in self.retrieval_modes}
        generation_evaluations: List[Dict[str, Any]] = []

        # 1. Run Retrieval across all modes and test cases
        for case in self.dataset:
            for mode in self.retrieval_modes:
                res = self.evaluate_retrieval_for_case(case, mode=mode, top_k=5)
                retrieval_evaluations[mode].append(res)

        # Capture reranker diagnostics state
        reranker_exec_summary = get_reranker_execution_info()

        # 2. Run Generation (using default Hybrid mode)
        if run_generation and ollama_ok:
            for case in self.dataset:
                gen_res = self.evaluate_generation_for_case(case, mode="hybrid", enable_reranking=False)
                generation_evaluations.append(gen_res)
        elif not ollama_ok:
            for case in self.dataset:
                generation_evaluations.append({
                    "case_id": case.id,
                    "category": case.category.value,
                    "generated_answer": "Ollama offline during automated benchmark run.",
                    "expected_answer": case.expected_answer,
                    "token_f1": 0.0,
                    "token_precision": 0.0,
                    "token_recall": 0.0,
                    "exact_match": 0.0,
                    "citation_metrics": {"total_citations": 0, "citation_precision": 1.0, "grounding_status": "offline"},
                    "is_fallback": True,
                    "fallback_correct": (case.category == QueryCategory.NO_ANSWER),
                    "elapsed_ms": 0.0,
                })

        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        total_duration_sec = time.perf_counter() - start_clock

        # 3. Compute Aggregated Metrics
        aggregated_retrieval = self._aggregate_retrieval_metrics(retrieval_evaluations)
        aggregated_generation = self._aggregate_generation_metrics(generation_evaluations)
        category_breakdown = self._compute_category_breakdown(retrieval_evaluations)
        negative_control_metrics = self._compute_negative_control_metrics(retrieval_evaluations)

        return {
            "metadata": {
                "timestamp": run_start_time,
                "dataset_version": self.dataset_version,
                "total_cases": len(self.dataset),
                "warmup_iterations": self.warmup_iterations,
                "measured_repetitions": self.measured_repetitions,
                "duration_seconds": round(total_duration_sec, 2),
                "peak_memory_mb": round(peak_mem / (1024 * 1024), 2),
                "embedding_model": settings.EMBEDDING_MODEL,
                "reranker_model": settings.RERANKER_MODEL,
                "llm_model": settings.LLM_MODEL,
                "ollama_available": ollama_ok,
                "hardware_device": "CPU (RTX 3050 preserved)",
            },
            "reranker_diagnostics": reranker_exec_summary,
            "aggregated_retrieval": aggregated_retrieval,
            "aggregated_generation": aggregated_generation,
            "category_breakdown": category_breakdown,
            "negative_control_metrics": negative_control_metrics,
            "detailed_retrieval": retrieval_evaluations,
            "detailed_generation": generation_evaluations,
        }

    def _aggregate_retrieval_metrics(
        self,
        retrieval_evaluations: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute aggregated IR metrics and latency percentiles per strategy."""
        summary: Dict[str, Dict[str, Any]] = {}

        for mode, cases in retrieval_evaluations.items():
            # Filter to answerable queries (cases with at least 1 relevant chunk/doc)
            answerable_cases = [c for c in cases if c["category"] != QueryCategory.NO_ANSWER.value]
            n = len(answerable_cases) or 1

            chunk_metrics: Dict[str, Any] = {}
            for k in self.k_values:
                chunk_metrics[f"recall@{k}"] = round(sum(c["chunk_metrics"][f"recall@{k}"] for c in answerable_cases) / n, 4)
                chunk_metrics[f"precision@{k}"] = round(sum(c["chunk_metrics"][f"precision@{k}"] for c in answerable_cases) / n, 4)
                chunk_metrics[f"hit_rate@{k}"] = round(sum(c["chunk_metrics"][f"hit_rate@{k}"] for c in answerable_cases) / n, 4)
                chunk_metrics[f"ndcg@{k}"] = round(sum(c["chunk_metrics"][f"ndcg@{k}"] for c in answerable_cases) / n, 4)

            chunk_metrics["mrr"] = round(sum(c["chunk_metrics"]["mrr"] for c in answerable_cases) / n, 4)

            # Collect all measured latencies across all answerable cases
            all_latencies = [c["total_elapsed_ms"] for c in cases]
            lat_stats = calculate_percentiles(all_latencies)
            chunk_metrics["avg_latency_ms"] = lat_stats["mean"]
            chunk_metrics["latency_percentiles"] = lat_stats

            summary[mode] = chunk_metrics

        return summary

    def _compute_negative_control_metrics(
        self,
        retrieval_evaluations: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """Compute negative control / unanswerable query metrics across modes."""
        metrics: Dict[str, Any] = {}
        for mode, cases in retrieval_evaluations.items():
            no_ans_cases = [c for c in cases if c["category"] == QueryCategory.NO_ANSWER.value]
            total_no_ans = len(no_ans_cases)
            if total_no_ans == 0:
                metrics[mode] = {"count": 0, "false_positive_retrieval_rate": 0.0}
                continue

            # In unanswerable queries, if retrieved_count > 0, chunks were returned for out-of-domain query
            # However, distance gating / relevance threshold in generation handles actual suppression.
            metrics[mode] = {
                "count": total_no_ans,
                "avg_retrieved_candidates": round(sum(c["retrieved_count"] for c in no_ans_cases) / total_no_ans, 2),
            }
        return metrics

    def _aggregate_generation_metrics(
        self,
        generation_evaluations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compute average generation, citation, and grounding metrics."""
        if not generation_evaluations:
            return {}

        n = len(generation_evaluations)
        answerable = [g for g in generation_evaluations if g["category"] != QueryCategory.NO_ANSWER.value]
        unanswerable = [g for g in generation_evaluations if g["category"] == QueryCategory.NO_ANSWER.value]

        avg_f1 = sum(g["token_f1"] for g in answerable) / len(answerable) if answerable else 0.0
        avg_precision = sum(g["token_precision"] for g in answerable) / len(answerable) if answerable else 0.0
        avg_recall = sum(g["token_recall"] for g in answerable) / len(answerable) if answerable else 0.0
        exact_matches = sum(1 for g in answerable if g["exact_match"] == 1.0)

        fallback_acc = sum(1 for g in unanswerable if g["fallback_correct"]) / len(unanswerable) if unanswerable else 1.0

        status_counts: Dict[str, int] = {}
        for g in generation_evaluations:
            st = g["citation_metrics"].get("grounding_status", "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1

        avg_cit_precision = sum(g["citation_metrics"]["citation_precision"] for g in generation_evaluations) / n

        return {
            "answerable_count": len(answerable),
            "unanswerable_count": len(unanswerable),
            "mean_token_f1": round(avg_f1, 4),
            "mean_token_precision": round(avg_precision, 4),
            "mean_token_recall": round(avg_recall, 4),
            "exact_match_ratio": round(exact_matches / len(answerable), 4) if answerable else 0.0,
            "fallback_accuracy": round(fallback_acc, 4),
            "mean_citation_precision": round(avg_cit_precision, 4),
            "grounding_status_breakdown": status_counts,
        }

    def _compute_category_breakdown(
        self,
        retrieval_evaluations: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Compute performance breakdown segmented by query category."""
        breakdown: Dict[str, Dict[str, Dict[str, float]]] = {}
        categories = {c.category.value for c in self.dataset}

        for cat in categories:
            breakdown[cat] = {}
            for mode, cases in retrieval_evaluations.items():
                cat_cases = [c for c in cases if c["category"] == cat]
                if not cat_cases:
                    continue
                k = 3
                mean_recall = sum(c["chunk_metrics"].get(f"recall@{k}", 0.0) for c in cat_cases) / len(cat_cases)
                mean_mrr = sum(c["chunk_metrics"].get("mrr", 0.0) for c in cat_cases) / len(cat_cases)
                mean_lat = sum(c["total_elapsed_ms"] for c in cat_cases) / len(cat_cases)
                breakdown[cat][mode] = {
                    "recall@3": round(mean_recall, 4),
                    "mrr": round(mean_mrr, 4),
                    "avg_latency_ms": round(mean_lat, 2),
                }

        return breakdown

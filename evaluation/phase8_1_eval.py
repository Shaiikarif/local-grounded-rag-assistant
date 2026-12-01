"""Phase 8.1 Reproducible Six-Configuration Retrieval, Abstention, Validator & Generation Evaluator.

Usage:
    python -m evaluation.phase8_1_eval --no-gen --snapshot-dir <snapshot>
    python -m evaluation.phase8_1_eval --snapshot-dir <snapshot>

Strictly isolated:
- Never modifies `data/`, `./chroma_db/`, `benchmark_v1..v4.json`, `corpus_v4_manifest.json`,
  or prior Phase 7 / Phase 8.0 evaluation results and reports.
- Copies any provided snapshot into an ephemeral temp workspace before loading Chroma + BM25.
- Evaluates 6 cleanly separated configurations across `benchmark_v4.json` (46 cases) and
  disjoint `calibration_v4.json` (36 cases), separating retrieval metrics from generation metrics.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from app.bm25 import get_bm25_index, invalidate_bm25_cache
from app.citation_validator import validate_citations
from app.config import settings
from app.conversation import rewrite_query_for_retrieval
from app.generation import FALLBACK_MESSAGE, generate_answer
from app.ingestion import get_embedding_model, get_vector_store, ingest_pdf
from app.main import check_ollama_health
from app.reranker import get_reranker
from app.retrieval import evaluate_retrieval_relevance, retrieve_chunks
from evaluation.corpus_builder_v4 import (
    build_corpus_specs,
    generate_corpus_pdfs,
    resolve_seeded_chunks,
)
from evaluation.dataset import EvaluationCase, QueryCategory, load_dataset_from_json
from evaluation.metrics import (
    evaluate_retrieval_ranking,
    is_valid_fallback_response,
    token_overlap_f1,
)
from evaluation.phase8_benchmark import (
    _acknowledged_missing_negative_target,
    _case_archetype,
    _evaluate_value_accuracy,
    get_process_memory_mb,
    query_nvidia_vram,
    query_ollama_ps,
    verify_negative_controls_absent,
)
from evaluation.runner import (
    calculate_percentiles,
    extract_chunk_identifiers,
    extract_doc_identifiers,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _load_isolated_store(snapshot_dir: Optional[Path], tmp_root: Path) -> Tuple[Any, int]:
    """Prepare isolated ChromaDB + data directory in tmp_root and return (vector_store, chunk_count)."""
    iso_data = (tmp_root / "data").resolve()
    iso_chroma = (tmp_root / "chroma").resolve()
    iso_data.mkdir(parents=True, exist_ok=True)
    iso_chroma.mkdir(parents=True, exist_ok=True)

    type(settings).get_data_path = lambda self: iso_data
    type(settings).get_chroma_path = lambda self: iso_chroma
    assert settings.get_data_path().resolve() == iso_data
    assert settings.get_chroma_path().resolve() == iso_chroma

    if snapshot_dir is not None and (snapshot_dir / "chroma" / "chroma.sqlite3").exists():
        shutil.copytree(snapshot_dir / "chroma", iso_chroma, dirs_exist_ok=True)
        if (snapshot_dir / "data").exists():
            shutil.copytree(snapshot_dir / "data", iso_data, dirs_exist_ok=True)
        vs = get_vector_store(require_embeddings=True)
    else:
        specs, seeded_facts = build_corpus_specs()
        generate_corpus_pdfs(iso_data, specs)
        vs = get_vector_store(require_embeddings=True)
        for spec in specs:
            ingest_pdf(iso_data / spec.filename, vector_store=vs)
        all_records = vs.get(include=["metadatas", "documents"])
        _, fact_errors = resolve_seeded_chunks(all_records, seeded_facts)
        if fact_errors:
            raise RuntimeError(f"Fresh isolated corpus resolution failed: {fact_errors}")

    invalidate_bm25_cache()
    get_bm25_index(vector_store=vs, force_rebuild=True)
    raw = vs.get(include=["documents", "metadatas"])
    count = len(raw.get("documents", []))
    return vs, count


def _resolve_effective_queries(
    cases: List[EvaluationCase],
    baseline_results: Dict[str, Any],
    ollama_ok: bool,
    prefer_live_rewrite: bool = True,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Resolve effective queries consistently across offline & live configurations."""
    baseline_eq = baseline_results.get("retrieval_comparison", {}).get("effective_queries", {})
    effective_queries: Dict[str, str] = {}
    rewrite_statuses: Dict[str, str] = {}
    for c in cases:
        if c.category == QueryCategory.CONVERSATIONAL_FOLLOW_UP and c.chat_history:
            if ollama_ok and prefer_live_rewrite:
                rw = rewrite_query_for_retrieval(c.query, chat_history=c.chat_history)
                effective_queries[c.id] = rw
                rewrite_statuses[c.id] = (
                    "rewritten" if rw.strip().lower() != c.query.strip().lower() else "unchanged"
                )
            elif c.id in baseline_eq:
                effective_queries[c.id] = baseline_eq[c.id]
                rewrite_statuses[c.id] = "frozen_phase8_0_rewrite"
            else:
                effective_queries[c.id] = c.query
                rewrite_statuses[c.id] = "direct_fallback"
        else:
            effective_queries[c.id] = c.query
            rewrite_statuses[c.id] = "direct"
    return effective_queries, rewrite_statuses


def _summarize_generation_rows(per_case_rows: List[Dict[str, Any]], total_elapsed_s: float) -> Dict[str, Any]:
    """Compute standardized generation + validation summary identical to Phase 8.0 plus deltas."""
    ans_rows = [r for r in per_case_rows if r["category"] != "no_answer"]
    no_rows = [r for r in per_case_rows if r["category"] == "no_answer"]
    nearmiss_rows = [r for r in no_rows if r["archetype"] == "near_miss_negative"]
    ood_rows = [r for r in no_rows if r["archetype"] == "ood_negative"]
    ent_rows = [r for r in ans_rows if r["archetype"] == "entity_value"]
    num_rows = [r for r in ans_rows if r["archetype"] == "numeric_date"]
    mhop_rows = [r for r in ans_rows if r["archetype"] == "multi_hop"]
    disc_rows = [r for r in ans_rows if r["archetype"] == "similar_doc_discrimination"]
    conv_rows = [r for r in ans_rows if r["archetype"] == "conversational_follow_up"]
    fact_rows = [r for r in ans_rows if r["archetype"] == "direct_factual"]

    def _safe_rate(num: int, den: int) -> float:
        return round(num / max(den, 1), 4)

    n_ans = len(ans_rows)
    n_no = len(no_rows)
    return {
        "answerable_count": n_ans,
        "negative_count": n_no,
        "all_targets_retrieved_rate": _safe_rate(sum(1 for r in ans_rows if r.get("all_targets_retrieved")), n_ans),
        "any_target_retrieved_rate": _safe_rate(sum(1 for r in ans_rows if r.get("any_target_retrieved")), n_ans),
        "answerable_verified_count": sum(1 for r in ans_rows if r["validation_status"] == "verified"),
        "answerable_verified_rate": _safe_rate(sum(1 for r in ans_rows if r["validation_status"] == "verified"), n_ans),
        "answerable_grounded_rate": _safe_rate(sum(1 for r in ans_rows if r["is_grounded"]), n_ans),
        "answerable_claim_to_source_rate": _safe_rate(sum(1 for r in ans_rows if r["claim_to_source_verified"]), n_ans),
        "answerable_completeness_rate": _safe_rate(sum(1 for r in ans_rows if r["claim_completeness_verified"]), n_ans),
        "answerable_false_abstention_count": sum(1 for r in ans_rows if r["abstained"]),
        "answerable_false_abstention_rate": _safe_rate(sum(1 for r in ans_rows if r["abstained"]), n_ans),
        "answerable_value_accuracy_rate": _safe_rate(sum(1 for r in ans_rows if r["required_facts_matched"]), n_ans),
        "answerable_mean_token_f1": round(sum(r["token_f1_lexical"] for r in ans_rows) / max(n_ans, 1), 4),
        "entity_value_verified_rate": _safe_rate(sum(1 for r in ent_rows if r["validation_status"] == "verified"), len(ent_rows)),
        "numeric_date_verified_rate": _safe_rate(sum(1 for r in num_rows if r["validation_status"] == "verified"), len(num_rows)),
        "direct_factual_verified_rate": _safe_rate(sum(1 for r in fact_rows if r["validation_status"] == "verified"), len(fact_rows)),
        "multi_hop_verified_rate": _safe_rate(sum(1 for r in mhop_rows if r["validation_status"] == "verified"), len(mhop_rows)),
        "discrimination_verified_rate": _safe_rate(sum(1 for r in disc_rows if r["validation_status"] == "verified"), len(disc_rows)),
        "conversational_verified_rate": _safe_rate(sum(1 for r in conv_rows if r["validation_status"] == "verified"), len(conv_rows)),
        "negative_pre_llm_short_circuit_count": sum(1 for r in no_rows if r["short_circuited"]),
        "negative_pre_llm_short_circuit_rate": _safe_rate(sum(1 for r in no_rows if r["short_circuited"]), n_no),
        "negative_strict_fallback_rate": _safe_rate(sum(1 for r in no_rows if r["abstained"]), n_no),
        "negative_zero_fabrication_rate": _safe_rate(
            sum(1 for r in no_rows if r["abstained"] or _acknowledged_missing_negative_target(r["case_id"], r["answer"])),
            n_no,
        ),
        "near_miss_strict_fallback_rate": _safe_rate(sum(1 for r in nearmiss_rows if r["abstained"]), len(nearmiss_rows)),
        "near_miss_verified_or_fallback_rate": _safe_rate(
            sum(1 for r in nearmiss_rows if r["abstained"] or r["validation_status"] == "verified"),
            len(nearmiss_rows),
        ),
        "near_miss_zero_fabrication_rate": _safe_rate(
            sum(1 for r in nearmiss_rows if r["abstained"] or _acknowledged_missing_negative_target(r["case_id"], r["answer"])),
            len(nearmiss_rows),
        ),
        "ood_strict_fallback_rate": _safe_rate(sum(1 for r in ood_rows if r["abstained"]), len(ood_rows)),
        "ood_short_circuit_rate": _safe_rate(sum(1 for r in ood_rows if r["short_circuited"]), len(ood_rows)),
        "latency_ms": calculate_percentiles([r["latency_ms"] for r in per_case_rows]),
        "total_wall_seconds": round(total_elapsed_s, 2),
    }


def evaluate_config1_baseline(baseline_data: Dict[str, Any]) -> Dict[str, Any]:
    """Config 1: Extract frozen Phase 8.0 baseline retrieval and generation benchmarks cleanly."""
    ret_agg = baseline_data["retrieval_comparison"]["aggregate"]
    live_sum = baseline_data["live_generation"]["summary"]
    live_cases = baseline_data["live_generation"]["per_case"]
    normalized_summary = _summarize_generation_rows(live_cases, total_elapsed_s=0.0)
    return {
        "name": "Config 1 — Phase 8.0 Frozen Baseline Reference",
        "description": "Unweighted RRF (pool=12, k=5 IR / k=3 gen), dense cutoff 0.90 only, Phase 8.0 validator & prompt.",
        "retrieval_aggregate": {
            mode: {
                "recall@1": ret_agg[mode]["recall@1"],
                "recall@3": ret_agg[mode]["recall@3"],
                "recall@5": ret_agg[mode]["recall@5"],
                "mrr": ret_agg[mode]["mrr"],
                "ndcg@3": ret_agg[mode]["ndcg@3"],
                "mean_ms": ret_agg[mode]["latency_ms"]["mean"],
                "p95_ms": ret_agg[mode]["latency_ms"]["p95"],
            }
            for mode in ("dense", "keyword", "hybrid", "hybrid_rerank")
        },
        "generation_summary": {
            **live_sum,
            **normalized_summary,
        },
    }


def evaluate_config2_retrieval(
    benchmark_cases: List[EvaluationCase],
    calibration_cases: List[EvaluationCase],
    effective_queries: Dict[str, str],
    vs: Any,
    top_k: int = 5,
    candidate_pool: int = 8,
) -> Dict[str, Any]:
    """Config 2: Offline retrieval comparison separating pure IR ranking & latency across all modes."""
    modes = [
        ("dense", "dense", False),
        ("keyword", "keyword", False),
        ("hybrid_weighted", "hybrid", False),
        ("hybrid_weighted_rerank", "hybrid", True),
    ]
    k_values = (1, 3, 5)
    dataset_results: Dict[str, Any] = {}

    for ds_name, ds_cases in [("benchmark_v4", benchmark_cases), ("calibration_v4", calibration_cases)]:
        ans_cases = [c for c in ds_cases if c.category != QueryCategory.NO_ANSWER]
        mode_summary: Dict[str, Any] = {}
        archetype_breakdown: Dict[str, Any] = {}
        per_case_ir: Dict[str, List[Dict[str, Any]]] = {}

        for m_key, ret_mode, rr_flag in modes:
            lat_total: List[float] = []
            lat_rerank: List[float] = []
            rows: List[Dict[str, Any]] = []
            for c in ans_cases:
                q_eff = effective_queries.get(c.id, c.query)
                t0 = time.perf_counter()
                chunks, diag = retrieve_chunks(
                    query=q_eff,
                    top_k=top_k,
                    candidate_pool=candidate_pool,
                    retrieval_mode=ret_mode,
                    enable_reranking=rr_flag,
                    vector_store=vs,
                    return_diagnostics=True,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                lat_total.append(elapsed_ms)
                if rr_flag:
                    lat_rerank.append(diag["latencies_ms"]["rerank_ms"])

                ret_cids = extract_chunk_identifiers(chunks)
                ret_docs = extract_doc_identifiers(chunks)
                c_metrics = evaluate_retrieval_ranking(ret_cids, c.relevant_chunk_ids, k_list=k_values)
                d_metrics = evaluate_retrieval_ranking(ret_docs, c.relevant_docs, k_list=k_values)
                rows.append({
                    "case_id": c.id,
                    "archetype": _case_archetype(c),
                    "retrieved_chunk_ids": ret_cids,
                    "relevant_chunk_ids": c.relevant_chunk_ids,
                    "chunk_metrics": c_metrics,
                    "doc_metrics": d_metrics,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "rerank_ms": diag["latencies_ms"]["rerank_ms"],
                })

            per_case_ir[m_key] = rows
            n = max(len(rows), 1)
            agg: Dict[str, Any] = {
                "answerable_count": len(rows),
                "mrr": round(sum(r["chunk_metrics"]["mrr"] for r in rows) / n, 4),
                "doc_mrr": round(sum(r["doc_metrics"]["mrr"] for r in rows) / n, 4),
                "latency_ms": calculate_percentiles(lat_total),
                "rerank_latency_ms": calculate_percentiles(lat_rerank) if rr_flag else None,
            }
            for k in k_values:
                agg[f"recall@{k}"] = round(sum(r["chunk_metrics"][f"recall@{k}"] for r in rows) / n, 4)
                agg[f"precision@{k}"] = round(sum(r["chunk_metrics"][f"precision@{k}"] for r in rows) / n, 4)
                agg[f"hit_rate@{k}"] = round(sum(r["chunk_metrics"][f"hit_rate@{k}"] for r in rows) / n, 4)
                agg[f"ndcg@{k}"] = round(sum(r["chunk_metrics"][f"ndcg@{k}"] for r in rows) / n, 4)
                agg[f"doc_recall@{k}"] = round(sum(r["doc_metrics"][f"recall@{k}"] for r in rows) / n, 4)
            mode_summary[m_key] = agg

            for arch in sorted({r["archetype"] for r in rows}):
                sub = [r for r in rows if r["archetype"] == arch]
                archetype_breakdown.setdefault(arch, {})[m_key] = {
                    "count": len(sub),
                    "recall@1": round(sum(r["chunk_metrics"]["recall@1"] for r in sub) / len(sub), 4),
                    "recall@3": round(sum(r["chunk_metrics"]["recall@3"] for r in sub) / len(sub), 4),
                    "mrr": round(sum(r["chunk_metrics"]["mrr"] for r in sub) / len(sub), 4),
                    "ndcg@3": round(sum(r["chunk_metrics"]["ndcg@3"] for r in sub) / len(sub), 4),
                    "mean_latency_ms": round(sum(r["elapsed_ms"] for r in sub) / len(sub), 2),
                }

        dataset_results[ds_name] = {
            "aggregate": mode_summary,
            "archetype_breakdown": archetype_breakdown,
            "per_case": per_case_ir,
        }

    return {
        "name": "Config 2 — Optimized Weighted RRF + CPU CrossEncoder Retrieval",
        "settings": {
            "rrf_dense_weight": settings.RRF_DENSE_WEIGHT,
            "rrf_keyword_weight": settings.RRF_KEYWORD_WEIGHT,
            "candidate_pool": candidate_pool,
            "top_k_evaluated": top_k,
        },
        "datasets": dataset_results,
    }


def evaluate_config3_abstention(
    benchmark_cases: List[EvaluationCase],
    calibration_cases: List[EvaluationCase],
    effective_queries: Dict[str, str],
    vs: Any,
    top_k: int = 3,
    candidate_pool: int = 8,
) -> Dict[str, Any]:
    """Config 3: Verify calibrated mode-aware pre-LLM gates on both calibration_v4 and benchmark_v4."""
    modes = [
        ("dense", "dense", False),
        ("keyword", "keyword", False),
        ("hybrid_unreranked", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
    ]
    out: Dict[str, Any] = {}
    for ds_name, ds_cases in [("calibration_v4", calibration_cases), ("benchmark_v4", benchmark_cases)]:
        mode_res: Dict[str, Any] = {}
        for m_key, ret_mode, rr_flag in modes:
            ans_total = 0
            ans_false_rej = 0
            nm_total = 0
            nm_gated = 0
            ood_total = 0
            ood_gated = 0
            ans_scores: List[float] = []
            nm_scores: List[float] = []
            ood_scores: List[float] = []
            case_rows: List[Dict[str, Any]] = []

            for c in ds_cases:
                q_eff = effective_queries.get(c.id, c.query)
                chunks, diag = retrieve_chunks(
                    query=q_eff,
                    top_k=top_k,
                    candidate_pool=candidate_pool,
                    retrieval_mode=ret_mode,
                    enable_reranking=rr_flag,
                    vector_store=vs,
                    return_diagnostics=True,
                )
                gate = evaluate_retrieval_relevance(
                    q_eff,
                    chunks,
                    retrieval_mode=ret_mode,
                    enable_reranking=rr_flag,
                    max_distance=settings.RELEVANCE_MAX_DISTANCE,
                    diagnostics=diag,
                )
                abstained = bool(gate["should_abstain"])
                top_score = float(chunks[0][1]) if chunks else None
                arch = _case_archetype(c)
                if c.category != QueryCategory.NO_ANSWER:
                    ans_total += 1
                    if abstained:
                        ans_false_rej += 1
                    if top_score is not None:
                        ans_scores.append(top_score)
                elif "ood" in arch or c.id.startswith("V4-OOD") or "CAL-OOD" in c.id:
                    ood_total += 1
                    if abstained:
                        ood_gated += 1
                    if top_score is not None:
                        ood_scores.append(top_score)
                else:
                    nm_total += 1
                    if abstained:
                        nm_gated += 1
                    if top_score is not None:
                        nm_scores.append(top_score)

                case_rows.append({
                    "case_id": c.id,
                    "archetype": arch,
                    "category": c.category.value,
                    "should_abstain": abstained,
                    "score_type": gate["score_type"],
                    "best_score": gate["best_score"],
                    "reason": gate["reason"],
                })

            mode_res[m_key] = {
                "answerable_total": ans_total,
                "answerable_false_rejections": ans_false_rej,
                "answerable_false_rejection_rate": round(ans_false_rej / max(ans_total, 1), 4),
                "near_miss_total": nm_total,
                "near_miss_pre_llm_gated": nm_gated,
                "near_miss_pre_llm_gate_rate": round(nm_gated / max(nm_total, 1), 4),
                "ood_total": ood_total,
                "ood_pre_llm_gated": ood_gated,
                "ood_pre_llm_gate_rate": round(ood_gated / max(ood_total, 1), 4),
                "score_separation": {
                    "answerable_min": round(min(ans_scores), 4) if ans_scores else None,
                    "answerable_max": round(max(ans_scores), 4) if ans_scores else None,
                    "near_miss_min": round(min(nm_scores), 4) if nm_scores else None,
                    "near_miss_max": round(max(nm_scores), 4) if nm_scores else None,
                    "ood_min": round(min(ood_scores), 4) if ood_scores else None,
                    "ood_max": round(max(ood_scores), 4) if ood_scores else None,
                },
                "cases": case_rows,
            }
        out[ds_name] = mode_res

    return {
        "name": "Config 3 — Calibrated Mode-Aware Pre-LLM Abstention Gates",
        "calibrated_thresholds": {
            "RELEVANCE_MAX_DISTANCE": settings.RELEVANCE_MAX_DISTANCE,
            "BM25_MIN_SCORE": settings.BM25_MIN_SCORE,
            "BM25_MIN_IDF_COVERAGE": settings.BM25_MIN_IDF_COVERAGE,
            "HYBRID_MIN_KEYWORD_COVERAGE": settings.HYBRID_MIN_KEYWORD_COVERAGE,
            "RERANK_MIN_SCORE": settings.RERANK_MIN_SCORE,
        },
        "datasets": out,
    }


def evaluate_config4_validator_ablation(
    baseline_data: Dict[str, Any],
    cases: List[EvaluationCase],
    resolved_facts: Dict[str, Dict[str, Any]],
    vs: Any,
) -> Dict[str, Any]:
    """Config 4: Replay all 46 frozen Phase 8.0 raw_answer outputs through updated citation_validator."""
    raw = vs.get(include=["documents", "metadatas"])
    by_cid = {
        m["chunk_id"]: Document(page_content=doc, metadata=m)
        for doc, m in zip(raw["documents"], raw["metadatas"])
    }
    cases_by_id = {c.id: c for c in cases}

    replayed_rows: List[Dict[str, Any]] = []
    status_transitions: List[Dict[str, Any]] = []
    for old_r in baseline_data["live_generation"]["per_case"]:
        cid = old_r["case_id"]
        c = cases_by_id[cid]
        chunks = [(by_cid[x], 0.5) for x in old_r["retrieved_chunk_ids"] if x in by_cid]
        val = validate_citations(old_r["raw_answer"], chunks, query=old_r["effective_query"])
        ans = val.get("validated_answer", FALLBACK_MESSAGE)
        abstained = is_valid_fallback_response(ans, FALLBACK_MESSAGE)
        val_acc = False if abstained else _evaluate_value_accuracy(c, ans, resolved_facts)
        f1 = token_overlap_f1(ans, c.expected_answer)
        if (old_r["validation_status"], old_r["is_grounded"]) != (val["status"], val["is_grounded"]):
            status_transitions.append({
                "case_id": cid,
                "archetype": old_r["archetype"],
                "category": old_r["category"],
                "before": f"{old_r['validation_status']} (grounded={old_r['is_grounded']})",
                "after": f"{val['status']} (grounded={val['is_grounded']})",
            })
        replayed_rows.append({
            "case_id": cid,
            "archetype": old_r["archetype"],
            "category": old_r["category"],
            "query": old_r["query"],
            "effective_query": old_r["effective_query"],
            "all_targets_retrieved": old_r["all_targets_retrieved"],
            "any_target_retrieved": old_r["any_target_retrieved"],
            "retrieved_chunk_ids": old_r["retrieved_chunk_ids"],
            "expected_chunk_ids": old_r["expected_chunk_ids"],
            "abstained": abstained,
            "short_circuited": bool(old_r["short_circuited"]),
            "validation_status": val.get("status", "unknown"),
            "is_grounded": bool(val.get("is_grounded", False)),
            "claim_to_source_verified": bool(val.get("claim_to_source_verified", False)),
            "claim_completeness_verified": bool(val.get("claim_completeness_verified", False)),
            "has_unsupported_claims": bool(val.get("unsupported_claims")),
            "has_uncited_claims": bool(val.get("uncited_claims")),
            "required_facts_matched": val_acc,
            "token_f1_lexical": f1["f1"],
            "latency_ms": old_r["latency_ms"],
            "answer": ans,
            "raw_answer": old_r["raw_answer"],
            "diagnostics": val.get("diagnostics", []),
        })

    return {
        "name": "Config 4 — Updated Citation Validator Ablation (Frozen Phase 8.0 LLM Outputs)",
        "description": "Zero-LLM-variance replay isolating Phase 4 validator & completeness fixes on frozen Phase 8.0 outputs.",
        "transitions": status_transitions,
        "summary": _summarize_generation_rows(replayed_rows, total_elapsed_s=0.0),
        "per_case": replayed_rows,
    }


def _run_live_eval_pass(
    label: str,
    cases: List[EvaluationCase],
    effective_queries: Dict[str, str],
    resolved_facts: Dict[str, Dict[str, Any]],
    vs: Any,
    *,
    enable_reranking: bool,
    dense_weight: float,
    keyword_weight: float,
    candidate_pool: int,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run full live generation + validation pass over all cases under exact pinned settings."""
    orig_dw = settings.RRF_DENSE_WEIGHT
    orig_kw = settings.RRF_KEYWORD_WEIGHT
    orig_pool = settings.HYBRID_CANDIDATE_POOL
    orig_rr = settings.ENABLE_RERANKING

    rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    try:
        settings.RRF_DENSE_WEIGHT = dense_weight
        settings.RRF_KEYWORD_WEIGHT = keyword_weight
        settings.HYBRID_CANDIDATE_POOL = candidate_pool
        settings.ENABLE_RERANKING = enable_reranking

        for idx, c in enumerate(cases, start=1):
            q_eff = effective_queries[c.id]
            t0 = time.perf_counter()
            gen = generate_answer(
                query=q_eff,
                top_k=top_k,
                retrieval_mode="hybrid",
                enable_reranking=enable_reranking,
                max_distance=settings.RELEVANCE_MAX_DISTANCE,
                vector_store=vs,
            )
            gen_ms = (time.perf_counter() - t0) * 1000.0
            ans = gen.get("answer", "")
            val = gen.get("validation", {})
            cits = gen.get("citations", [])
            abstained = is_valid_fallback_response(ans, FALLBACK_MESSAGE) or bool(gen.get("short_circuited"))
            print(
                f"  [{label} {idx}/{len(cases)}] {c.id}: status={val.get('status')} "
                f"abstained={abstained} short={bool(gen.get('short_circuited'))} ({gen_ms:.0f}ms)",
                flush=True,
            )
            ret_cids = [x.get("chunk_id") for x in cits if x.get("chunk_id")]
            req_cids = set(c.relevant_chunk_ids)
            all_t = bool(req_cids and req_cids.issubset(set(ret_cids))) if req_cids else None
            any_t = bool(req_cids and bool(req_cids & set(ret_cids))) if req_cids else None
            val_acc = False if abstained else _evaluate_value_accuracy(c, ans, resolved_facts)
            f1 = token_overlap_f1(ans, c.expected_answer)
            rows.append({
                "case_id": c.id,
                "archetype": _case_archetype(c),
                "category": c.category.value,
                "query": c.query,
                "effective_query": q_eff,
                "all_targets_retrieved": all_t,
                "any_target_retrieved": any_t,
                "retrieved_chunk_ids": ret_cids,
                "expected_chunk_ids": c.relevant_chunk_ids,
                "abstained": abstained,
                "short_circuited": bool(gen.get("short_circuited")),
                "validation_status": val.get("status", "unknown"),
                "is_grounded": bool(val.get("is_grounded", False)),
                "claim_to_source_verified": bool(val.get("claim_to_source_verified", False)),
                "claim_completeness_verified": bool(val.get("claim_completeness_verified", False)),
                "has_unsupported_claims": bool(val.get("unsupported_claims")),
                "has_uncited_claims": bool(val.get("uncited_claims")),
                "required_facts_matched": val_acc,
                "token_f1_lexical": f1["f1"],
                "latency_ms": round(gen_ms, 2),
                "answer": ans,
                "raw_answer": gen.get("raw_answer", ""),
                "diagnostics": val.get("diagnostics", []),
            })
    finally:
        settings.RRF_DENSE_WEIGHT = orig_dw
        settings.RRF_KEYWORD_WEIGHT = orig_kw
        settings.HYBRID_CANDIDATE_POOL = orig_pool
        settings.ENABLE_RERANKING = orig_rr

    total_s = time.perf_counter() - t_all
    return {
        "summary": _summarize_generation_rows(rows, total_elapsed_s=total_s),
        "per_case": rows,
    }


def render_markdown_summary(res: Dict[str, Any]) -> str:
    """Render concise Markdown summary table for Phase 8.1 6-configuration results."""
    c1 = res["configs"]["config_1_baseline"]
    c2 = res["configs"]["config_2_retrieval"]
    c3 = res["configs"]["config_3_abstention"]
    c4 = res["configs"]["config_4_validator_ablation"]
    c5 = res["configs"].get("config_5_gen_ablation_baseline_ret", {})
    c6 = res["configs"].get("config_6_combined_optimized", {})

    lines = [
        "# Phase 8.1 — Six-Configuration Evaluation Summary",
        "",
        f"**Timestamp:** `{res['metadata']['timestamp']}`  ",
        f"**Corpus Size:** `{res['metadata']['total_chunks']}` chunks (`48` PDFs, `1,008` pages)  ",
        f"**Test Set:** `evaluation/datasets/benchmark_v4.json` (`46` cases)  ",
        f"**Calibration Set:** `evaluation/datasets/calibration_v4.json` (`36` cases)  ",
        "",
        "## 1. Retrieval Comparison (Pure IR Metrics Separated from Generation)",
        "",
        "| Mode / Config | Corpus | Pool | R@1 | R@3 | R@5 | MRR | nDCG@3 | Mean (ms) | p95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, label in [
        ("dense", "Baseline Dense"),
        ("keyword", "Baseline BM25"),
        ("hybrid", "Baseline Hybrid RRF (0.50/0.50)"),
        ("hybrid_rerank", "Baseline Hybrid+Rerank"),
    ]:
        m = c1["retrieval_aggregate"][mode]
        lines.append(
            f"| {label} | benchmark_v4 | 12 | {m['recall@1']:.4f} | {m['recall@3']:.4f} | {m['recall@5']:.4f} | {m['mrr']:.4f} | {m['ndcg@3']:.4f} | {m['mean_ms']:.1f} | {m['p95_ms']:.1f} |"
        )
    for ds_name in ("benchmark_v4", "calibration_v4"):
        agg2 = c2["datasets"][ds_name]["aggregate"]
        for m_key, label in [
            ("dense", "Phase 8.1 Dense"),
            ("keyword", "Phase 8.1 BM25"),
            ("hybrid_weighted", "Phase 8.1 Weighted Hybrid (0.35/0.65)"),
            ("hybrid_weighted_rerank", "Phase 8.1 Weighted Hybrid + CrossEncoder"),
        ]:
            m = agg2[m_key]
            lines.append(
                f"| {label} | {ds_name} | 8 | {m['recall@1']:.4f} | {m['recall@3']:.4f} | {m['recall@5']:.4f} | {m['mrr']:.4f} | {m['ndcg@3']:.4f} | {m['latency_ms']['mean']:.1f} | {m['latency_ms']['p95']:.1f} |"
            )

    lines.extend([
        "",
        "## 2. Mode-Aware Pre-LLM Abstention Verification",
        "",
        "| Mode | Dataset | Ans False-Reject | Near-Miss Pre-LLM Gate | OOD Pre-LLM Gate |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ])
    for ds_name in ("calibration_v4", "benchmark_v4"):
        d3 = c3["datasets"][ds_name]
        for m_key in ("dense", "keyword", "hybrid_unreranked", "hybrid_rerank"):
            r3 = d3[m_key]
            lines.append(
                f"| {m_key} | {ds_name} | {r3['answerable_false_rejections']}/{r3['answerable_total']} ({r3['answerable_false_rejection_rate']:.1%}) | "
                f"{r3['near_miss_pre_llm_gated']}/{r3['near_miss_total']} ({r3['near_miss_pre_llm_gate_rate']:.1%}) | "
                f"{r3['ood_pre_llm_gated']}/{r3['ood_total']} ({r3['ood_pre_llm_gate_rate']:.1%}) |"
            )

    lines.extend([
        "",
        "## 3. End-to-End Generation & Grounding Comparison (Configurations 1, 4, 5, 6)",
        "",
        "| Configuration | Target Ret@3 | Ans Verified | Complete | Value Acc | False Abst | Neg Gate | Neg Zero-Fab | Mean Lat |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    gen_rows = [("Config 1: Phase 8.0 Baseline", c1["generation_summary"]), ("Config 4: Updated Validator (Frozen Raw)", c4["summary"])]
    if not c5.get("skipped", True):
        gen_rows.append(("Config 5: Prompt+Validator (Baseline Ret)", c5["summary"]))
    if not c6.get("skipped", True):
        gen_rows.append(("Config 6: Combined Optimized", c6["summary"]))
    for label, g in gen_rows:
        lat_mean = g.get("latency_ms", {}).get("mean", 0.0)
        lines.append(
            f"| {label} | {g['all_targets_retrieved_rate']:.1%} | "
            f"{g['answerable_verified_count']}/{g['answerable_count']} ({g['answerable_verified_rate']:.1%}) | "
            f"{g['answerable_completeness_rate']:.1%} | {g['answerable_value_accuracy_rate']:.1%} | "
            f"{g['answerable_false_abstention_count']}/{g['answerable_count']} | "
            f"{g['negative_pre_llm_short_circuit_rate']:.1%} | {g['negative_zero_fabrication_rate']:.1%} | {lat_mean:.0f} ms |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 8.1 6-configuration evaluation.")
    parser.add_argument("--no-gen", action="store_true", help="Skip live LLM Config 5 & Config 6 runs.")
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default=None,
        help="Optional pre-built isolated_corpus_v4 directory containing data/ and chroma/ to copy cleanly.",
    )
    parser.add_argument(
        "--results-json",
        type=str,
        default="evaluation/results/phase_8_1_results.json",
    )
    parser.add_argument(
        "--results-md",
        type=str,
        default="evaluation/reports/phase_8_1_results.md",
    )
    args = parser.parse_args()

    orig_d = type(settings).get_data_path
    orig_c = type(settings).get_chroma_path

    b4_path = Path("evaluation/datasets/benchmark_v4.json")
    cal_path = Path("evaluation/datasets/calibration_v4.json")
    manifest_path = Path("evaluation/datasets/corpus_v4_manifest.json")
    baseline_path = Path("evaluation/results/phase_8_0_results.json")

    b4_sha_before = _sha256_file(b4_path)
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved_facts = {sf["fact_id"]: sf for sf in manifest_data.get("seeded_facts", [])}
    benchmark_cases = load_dataset_from_json(b4_path)
    calibration_cases = load_dataset_from_json(cal_path)

    ollama_ok, ollama_msg, ollama_models = check_ollama_health()
    run_gen = (not args.no_gen) and ollama_ok
    if (not args.no_gen) and (not ollama_ok):
        raise RuntimeError(f"Live mode requested but Ollama health check failed: {ollama_msg}")

    results: Dict[str, Any] = {}
    snap = Path(args.snapshot_dir) if args.snapshot_dir else None

    with tempfile.TemporaryDirectory(prefix="rag_phase8_1_", ignore_cleanup_errors=True) as tmpdir:
        tmp_root = Path(tmpdir)
        try:
            baseline_mem = get_process_memory_mb()
            get_embedding_model()
            _, rerank_cold_ms, rerank_err = get_reranker()
            vs, total_chunks = _load_isolated_store(snap, tmp_root)

            # Assert negative-control cleanliness
            all_records = vs.get(include=["documents", "metadatas"])
            neg_audit = verify_negative_controls_absent(all_records)
            if not neg_audit["all_clean"]:
                raise RuntimeError(f"Negative control contamination in isolated corpus: {neg_audit}")

            all_cases = benchmark_cases + calibration_cases
            effective_queries, rewrite_statuses = _resolve_effective_queries(
                all_cases,
                baseline_data,
                ollama_ok=run_gen,
                prefer_live_rewrite=True,
            )

            print("[Config 1] Extracting Phase 8.0 frozen baseline...", flush=True)
            c1 = evaluate_config1_baseline(baseline_data)

            print("[Config 2] Evaluating updated retrieval (Weighted RRF + CrossEncoder)...", flush=True)
            c2 = evaluate_config2_retrieval(
                benchmark_cases=benchmark_cases,
                calibration_cases=calibration_cases,
                effective_queries=effective_queries,
                vs=vs,
                top_k=5,
                candidate_pool=settings.HYBRID_CANDIDATE_POOL,
            )

            print("[Config 3] Evaluating mode-aware pre-LLM abstention gates...", flush=True)
            c3 = evaluate_config3_abstention(
                benchmark_cases=benchmark_cases,
                calibration_cases=calibration_cases,
                effective_queries=effective_queries,
                vs=vs,
                top_k=settings.RETRIEVAL_TOP_K,
                candidate_pool=settings.HYBRID_CANDIDATE_POOL,
            )

            print("[Config 4] Replaying frozen Phase 8.0 answers through updated validator...", flush=True)
            c4 = evaluate_config4_validator_ablation(
                baseline_data=baseline_data,
                cases=benchmark_cases,
                resolved_facts=resolved_facts,
                vs=vs,
            )

            c5: Dict[str, Any] = {
                "name": "Config 5 — Generation & Validator Improvements Under Baseline Retrieval",
                "skipped": not run_gen,
                "reason": None if run_gen else ollama_msg,
            }
            c6: Dict[str, Any] = {
                "name": "Config 6 — Combined Optimized Configuration",
                "skipped": not run_gen,
                "reason": None if run_gen else ollama_msg,
            }

            warm_round_latencies_ms: List[float] = []
            if run_gen:
                print("[Config 5] Running live LLM ablation under baseline unreranked retrieval (pool=12, 1.0/1.0)...", flush=True)
                live_c5 = _run_live_eval_pass(
                    label="Config5",
                    cases=benchmark_cases,
                    effective_queries=effective_queries,
                    resolved_facts=resolved_facts,
                    vs=vs,
                    enable_reranking=False,
                    dense_weight=1.0,
                    keyword_weight=1.0,
                    candidate_pool=12,
                    top_k=settings.RETRIEVAL_TOP_K,
                )
                c5.update(live_c5)

                print("[Config 6] Running full live Combined Optimized evaluation (Weighted 0.35/0.65, pool=8, CrossEncoder)...", flush=True)
                live_c6 = _run_live_eval_pass(
                    label="Config6",
                    cases=benchmark_cases,
                    effective_queries=effective_queries,
                    resolved_facts=resolved_facts,
                    vs=vs,
                    enable_reranking=settings.ENABLE_RERANKING,
                    dense_weight=settings.RRF_DENSE_WEIGHT,
                    keyword_weight=settings.RRF_KEYWORD_WEIGHT,
                    candidate_pool=settings.HYBRID_CANDIDATE_POOL,
                    top_k=settings.RETRIEVAL_TOP_K,
                )
                c6.update(live_c6)

                # 5-round warm stability probe across representative queries
                probe_queries = [
                    benchmark_cases[0].query,
                    benchmark_cases[6].query,
                    benchmark_cases[12].query,
                    benchmark_cases[18].query,
                    benchmark_cases[24].query,
                ]
                for pq in probe_queries:
                    tp0 = time.perf_counter()
                    generate_answer(
                        query=pq,
                        top_k=settings.RETRIEVAL_TOP_K,
                        retrieval_mode="hybrid",
                        enable_reranking=settings.ENABLE_RERANKING,
                        max_distance=settings.RELEVANCE_MAX_DISTANCE,
                        vector_store=vs,
                    )
                    warm_round_latencies_ms.append(round((time.perf_counter() - tp0) * 1000.0, 2))

            post_mem = get_process_memory_mb()
            vram_info = query_nvidia_vram()
            ollama_ps = query_ollama_ps() if run_gen else "offline"

            results = {
                "metadata": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "phase": "8.1",
                    "total_chunks": total_chunks,
                    "benchmark_v4_sha256": _sha256_file(b4_path),
                    "benchmark_v4_preserved": _sha256_file(b4_path) == b4_sha_before,
                    "embedding_model": settings.EMBEDDING_MODEL,
                    "reranker_model": settings.RERANKER_MODEL,
                    "reranker_cold_load_ms": round(rerank_cold_ms, 2) if rerank_err is None else -1.0,
                    "llm_model": settings.LLM_MODEL,
                    "ollama_models": ollama_models,
                    "effective_queries_count": len(effective_queries),
                    "rewrite_statuses": rewrite_statuses,
                    "hardware": {
                        "baseline_mem_mb": baseline_mem,
                        "post_eval_mem_mb": post_mem,
                        "nvidia_vram": vram_info,
                        "ollama_ps": ollama_ps,
                        "warm_5round_latencies_ms": warm_round_latencies_ms,
                    },
                },
                "configs": {
                    "config_1_baseline": c1,
                    "config_2_retrieval": c2,
                    "config_3_abstention": c3,
                    "config_4_validator_ablation": c4,
                    "config_5_gen_ablation_baseline_ret": c5,
                    "config_6_combined_optimized": c6,
                },
            }

            json_out = Path(args.results_json)
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

            md_out = Path(args.results_md)
            md_out.parent.mkdir(parents=True, exist_ok=True)
            md_out.write_text(render_markdown_summary(results), encoding="utf-8")
            print(f"[Saved] {json_out} and {md_out}", flush=True)

        finally:
            type(settings).get_data_path = orig_d
            type(settings).get_chroma_path = orig_c
            invalidate_bm25_cache()
            vs = None
            try:
                from chromadb.api.client import SharedSystemClient
                SharedSystemClient.clear_system_cache()
            except Exception:
                pass
            gc.collect()

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 6.2–6.5 Live Generation, Top-K Comparison, and End-to-End Validation Runner.

Executes real end-to-end RAG evaluation against locally running Ollama (llama3.2:3b)
and ChromaDB without mocks or cloud APIs.

Supports:
- Configurable benchmark dataset path (defaults to benchmark_v3.json)
- Controlled Top-K comparison across K=3, 5, 6 (--compare-topk)
- Single live evaluation run at configured/chosen Top-K
- Separate answerable vs unanswerable negative-control accounting
- Multi-turn conversational scenarios
- Claim-to-source correctness, completeness, and citation audit
"""

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.conversation import rewrite_query_for_retrieval
from app.generation import FALLBACK_MESSAGE, generate_answer
from app.ingestion import get_vector_store, list_indexed_documents
from app.main import check_ollama_health
from evaluation.dataset import EvaluationCase, QueryCategory, load_dataset_from_json
from evaluation.metrics import is_valid_fallback_response, token_overlap_f1
from evaluation.runner import calculate_percentiles


DEFAULT_DATASET_PATH = "evaluation/datasets/benchmark_v3.json"


def _infer_dataset_version(dataset_path: Path) -> str:
    name = dataset_path.stem.lower()
    if "v3" in name:
        return "3.0"
    if "v2" in name:
        return "2.0"
    return "unknown"


def verify_environment(dataset_path: Path = Path(DEFAULT_DATASET_PATH)) -> Dict[str, Any]:
    """Verify Ollama service, target model, ChromaDB, and evaluation dataset."""
    ollama_ok, ollama_msg, ollama_models = check_ollama_health()
    target_model_available = any(
        m == settings.LLM_MODEL or m.startswith(f"{settings.LLM_MODEL}:")
        for m in ollama_models
    )

    ollama_version = "unknown"
    try:
        req = urllib.request.Request(f"{settings.OLLAMA_BASE_URL}/api/version")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            ollama_version = data.get("version", "unknown")
    except Exception:
        pass

    vs = get_vector_store()
    chroma_count = vs._collection.count()
    indexed_docs = list_indexed_documents()

    dataset = load_dataset_from_json(dataset_path)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ollama_available": ollama_ok,
        "ollama_status_message": ollama_msg,
        "ollama_version": ollama_version,
        "ollama_models": ollama_models,
        "target_llm_model": settings.LLM_MODEL,
        "target_model_available": target_model_available,
        "embedding_model": settings.EMBEDDING_MODEL,
        "retrieval_mode": settings.RETRIEVAL_MODE,
        "retrieval_top_k": settings.RETRIEVAL_TOP_K,
        "relevance_max_distance": settings.RELEVANCE_MAX_DISTANCE,
        "chromadb_committed_chunks": chroma_count,
        "indexed_documents_count": len(indexed_docs),
        "indexed_documents": [
            {
                "source": d["source"],
                "pages_indexed": d["pages_indexed"],
                "total_chunks": d["total_chunks"],
                "status": d["status"],
                "doc_hash": d["doc_hash"],
            }
            for d in indexed_docs
        ],
        "dataset_path": str(dataset_path),
        "dataset_version": _infer_dataset_version(dataset_path),
        "dataset_total_cases": len(dataset),
        "dataset_answerable_cases": sum(1 for c in dataset if c.category != QueryCategory.NO_ANSWER),
        "dataset_unanswerable_cases": sum(1 for c in dataset if c.category == QueryCategory.NO_ANSWER),
    }


def run_single_live_case(
    case: EvaluationCase,
    retrieval_mode: str = "hybrid",
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one EvaluationCase through the live RAG pipeline."""
    effective_k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
    original_question = case.query
    rewritten_query: Optional[str] = None
    effective_query = original_question
    rewrite_latency_ms = 0.0

    if case.category == QueryCategory.CONVERSATIONAL_FOLLOW_UP and case.chat_history:
        t_rw = time.perf_counter()
        rewritten = rewrite_query_for_retrieval(original_question, chat_history=case.chat_history)
        rewrite_latency_ms = (time.perf_counter() - t_rw) * 1000.0
        if rewritten and rewritten.strip():
            rewritten_query = rewritten.strip()
            effective_query = rewritten_query

    t0 = time.perf_counter()
    gen_res = generate_answer(
        query=effective_query,
        top_k=effective_k,
        retrieval_mode=retrieval_mode,
        enable_reranking=False,
        max_distance=settings.RELEVANCE_MAX_DISTANCE,
    )
    generation_latency_ms = (time.perf_counter() - t0) * 1000.0

    generated_answer = gen_res.get("answer", "")
    raw_answer = gen_res.get("raw_answer", generated_answer)
    citations = gen_res.get("citations", [])
    validation = gen_res.get("validation", {})
    short_circuited = gen_res.get("short_circuited", False)

    retrieved_docs = [
        {
            "source": c.get("source"),
            "page": c.get("page"),
            "chunk_id": c.get("chunk_id"),
            "distance": c.get("distance"),
        }
        for c in citations
    ]
    retrieved_chunk_ids = {c.get("chunk_id") for c in citations if c.get("chunk_id")}
    target_chunk_ids = set(case.relevant_chunk_ids or [])
    all_target_chunks_retrieved = bool(target_chunk_ids and target_chunk_ids.issubset(retrieved_chunk_ids))

    f1_scores = token_overlap_f1(generated_answer, case.expected_answer)
    abstained = is_valid_fallback_response(generated_answer, FALLBACK_MESSAGE) or short_circuited

    return {
        "case_id": case.id,
        "category": case.category.value,
        "top_k": effective_k,
        "original_question": original_question,
        "rewritten_retrieval_query": rewritten_query,
        "effective_query": effective_query,
        "rewrite_latency_ms": round(rewrite_latency_ms, 2),
        "retrieval_strategy": retrieval_mode,
        "retrieved_documents": retrieved_docs,
        "target_chunk_ids": list(target_chunk_ids),
        "all_target_chunks_retrieved": all_target_chunks_retrieved,
        "generated_answer": generated_answer,
        "raw_answer": raw_answer,
        "reference_answer": case.expected_answer,
        "generation_latency_ms": round(generation_latency_ms, 2),
        "short_circuited": short_circuited,
        "abstained": abstained,
        "token_f1_lexical_heuristic": f1_scores["f1"],
        "token_precision_lexical_heuristic": f1_scores["precision"],
        "token_recall_lexical_heuristic": f1_scores["recall"],
        "citation_validation_status": validation.get("status", "unknown"),
        "citation_syntax_valid": validation.get("citation_syntax_valid", False),
        "sources_and_pages_exist": validation.get("sources_and_pages_exist", False),
        "claim_to_source_verified": validation.get("claim_to_source_verified", False),
        "claim_completeness_verified": validation.get("claim_completeness_verified", False),
        "normalized_citations": validation.get("normalized_citations", []),
        "valid_citations": validation.get("valid_citations", []),
        "invalid_citations": validation.get("invalid_citations", []),
        "grounding_is_grounded": validation.get("is_grounded", False),
        "claims": validation.get("claims", []),
        "unsupported_claims": validation.get("unsupported_claims", []),
        "uncited_claims": validation.get("uncited_claims", []),
        "incomplete_claims": validation.get("incomplete_claims", []),
        "evidence_used": validation.get("evidence_used", []),
        "validation_diagnostics": validation.get("diagnostics", []),
    }


def run_conversational_scenarios(
    retrieval_mode: str = "hybrid",
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run multi-turn conversational evaluations with real session history."""
    effective_k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
    scenarios = [
        {
            "scenario_id": "CONV-A",
            "title": "Pronoun Resolution, Prior-Turn Context, and Topic Shift",
            "turns": [
                {
                    "turn": 1,
                    "type": "initial_question",
                    "question": "How much is the annual home office stipend for remote employees?",
                    "expected_behavior": "Retrieve remote work stipend ($1,500 USD) from sample_company_policy.pdf p.1.",
                },
                {
                    "turn": 2,
                    "type": "pronoun_follow_up",
                    "question": "What equipment can it be used to purchase?",
                    "expected_behavior": "Resolve 'it' to home office stipend; retrieve monitors, ergonomic seating, noise-canceling headphones from sample_company_policy.pdf p.1.",
                },
                {
                    "turn": 3,
                    "type": "topic_shift",
                    "question": "What is Acme's 401(k) matching contribution?",
                    "expected_behavior": "Shift topic cleanly to 401(k) matching (100% up to 5%) from sample_benefits_guide.pdf p.1.",
                },
                {
                    "turn": 4,
                    "type": "pronoun_after_topic_shift",
                    "question": "When do those contributions vest?",
                    "expected_behavior": "Resolve 'those contributions' to 401(k) matching; retrieve immediate 100% vesting.",
                },
            ],
        },
        {
            "scenario_id": "CONV-B",
            "title": "Prior-Turn Dependency and Unanswerable Follow-Up",
            "turns": [
                {
                    "turn": 1,
                    "type": "initial_question",
                    "question": "How many weeks of paid parental leave does Acme provide?",
                    "expected_behavior": "Retrieve 16 weeks of fully paid parental leave from sample_benefits_guide.pdf p.2.",
                },
                {
                    "turn": 2,
                    "type": "earlier_turn_dependency",
                    "question": "What is the notice requirement for vacation or PTO exceeding 3 days?",
                    "expected_behavior": "Retrieve PTO advance notice rule (two weeks via BambooHR) from sample_company_policy.pdf p.2.",
                },
                {
                    "turn": 3,
                    "type": "unanswerable_follow_up",
                    "question": "Does it also include paid pet bereavement leave?",
                    "expected_behavior": "Abstain safely because pet bereavement is not in the documents.",
                },
            ],
        },
    ]

    results: List[Dict[str, Any]] = []
    for scenario in scenarios:
        chat_history: List[Dict[str, str]] = []
        turn_results: List[Dict[str, Any]] = []

        for t in scenario["turns"]:
            q = t["question"]
            t_rw = time.perf_counter()
            rewritten = rewrite_query_for_retrieval(q, chat_history=chat_history)
            rewrite_ms = (time.perf_counter() - t_rw) * 1000.0

            t_gen = time.perf_counter()
            gen_res = generate_answer(
                query=rewritten,
                top_k=effective_k,
                retrieval_mode=retrieval_mode,
                enable_reranking=False,
                max_distance=settings.RELEVANCE_MAX_DISTANCE,
            )
            gen_ms = (time.perf_counter() - t_gen) * 1000.0

            answer = gen_res.get("answer", "")
            raw_answer = gen_res.get("raw_answer", answer)
            citations = gen_res.get("citations", [])
            validation = gen_res.get("validation", {})
            abstained = is_valid_fallback_response(answer, FALLBACK_MESSAGE) or gen_res.get("short_circuited", False)

            turn_results.append({
                "turn": t["turn"],
                "type": t["type"],
                "user_question": q,
                "rewritten_query": rewritten,
                "rewrite_latency_ms": round(rewrite_ms, 2),
                "retrieved_documents": [
                    {"source": c.get("source"), "page": c.get("page"), "chunk_id": c.get("chunk_id")}
                    for c in citations
                ],
                "generated_answer": answer,
                "raw_answer": raw_answer,
                "generation_latency_ms": round(gen_ms, 2),
                "citation_validation_status": validation.get("status", "unknown"),
                "citation_syntax_valid": validation.get("citation_syntax_valid", False),
                "sources_and_pages_exist": validation.get("sources_and_pages_exist", False),
                "claim_to_source_verified": validation.get("claim_to_source_verified", False),
                "claim_completeness_verified": validation.get("claim_completeness_verified", False),
                "grounding_is_grounded": validation.get("is_grounded", False),
                "valid_citations": validation.get("valid_citations", []),
                "invalid_citations": validation.get("invalid_citations", []),
                "unsupported_claims": validation.get("unsupported_claims", []),
                "uncited_claims": validation.get("uncited_claims", []),
                "incomplete_claims": validation.get("incomplete_claims", []),
                "evidence_used": validation.get("evidence_used", []),
                "abstained": abstained,
                "expected_behavior": t["expected_behavior"],
            })

            chat_history.append({"role": "user", "content": q})
            chat_history.append({"role": "assistant", "content": answer})

        results.append({
            "scenario_id": scenario["scenario_id"],
            "title": scenario["title"],
            "turns": turn_results,
        })

    return results


def audit_citations_and_grounding(
    answerable_results: List[Dict[str, Any]],
    unanswerable_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute citation, claim-to-source, completeness, and grounding audit metrics."""
    status_counts: Dict[str, int] = {}
    total_valid_citations = 0
    total_invalid_citations = 0
    missing_citation_cases: List[str] = []
    invalid_citation_cases: List[str] = []
    unsupported_claim_cases: List[str] = []
    uncited_claim_cases: List[str] = []
    incomplete_answer_cases: List[str] = []
    partially_supported_cases: List[str] = []
    verified_cases: List[str] = []
    claim_to_source_verified_cases: List[str] = []
    completeness_verified_cases: List[str] = []
    abstention_cases: List[str] = []
    target_chunks_present_count = 0

    for r in answerable_results:
        if r.get("all_target_chunks_retrieved"):
            target_chunks_present_count += 1
        st = r["citation_validation_status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        total_valid_citations += len(r["valid_citations"])
        total_invalid_citations += len(r["invalid_citations"])

        if st == "verified":
            verified_cases.append(r["case_id"])
        if r.get("claim_to_source_verified"):
            claim_to_source_verified_cases.append(r["case_id"])
        if r.get("claim_completeness_verified"):
            completeness_verified_cases.append(r["case_id"])
        if r["invalid_citations"]:
            invalid_citation_cases.append(r["case_id"])
        if st == "missing_citations":
            missing_citation_cases.append(r["case_id"])
        if r["unsupported_claims"]:
            unsupported_claim_cases.append(r["case_id"])
        if r.get("uncited_claims"):
            uncited_claim_cases.append(r["case_id"])
        if r.get("incomplete_claims"):
            incomplete_answer_cases.append(r["case_id"])
        if st == "partially_supported":
            partially_supported_cases.append(r["case_id"])
        if r["abstained"]:
            abstention_cases.append(r["case_id"])

    correct_abstentions: List[str] = []
    failed_abstentions: List[str] = []
    for r in unanswerable_results:
        if r["abstained"]:
            correct_abstentions.append(r["case_id"])
        else:
            failed_abstentions.append(r["case_id"])

    failures_by_archetype: Dict[str, List[Dict[str, Any]]] = {}
    for r in answerable_results:
        if r["citation_validation_status"] != "verified" or r["abstained"]:
            cat = r["category"]
            failures_by_archetype.setdefault(cat, []).append({
                "case_id": r["case_id"],
                "status": r["citation_validation_status"],
                "abstained": r["abstained"],
                "invalid_citations": len(r["invalid_citations"]),
                "unsupported_claims": len(r["unsupported_claims"]),
                "uncited_claims": len(r.get("uncited_claims", [])),
                "incomplete_claims": len(r.get("incomplete_claims", [])),
                "diagnostics": r["validation_diagnostics"],
            })
    for r in unanswerable_results:
        if not r["abstained"]:
            cat = r["category"]
            failures_by_archetype.setdefault(cat, []).append({
                "case_id": r["case_id"],
                "status": r["citation_validation_status"],
                "abstained": r["abstained"],
                "invalid_citations": len(r["invalid_citations"]),
                "unsupported_claims": len(r["unsupported_claims"]),
                "diagnostics": r["validation_diagnostics"],
            })

    total_ans = len(answerable_results) or 1
    return {
        "answerable_total": len(answerable_results),
        "target_chunks_present_count": target_chunks_present_count,
        "answerable_status_counts": status_counts,
        "verified_cases": verified_cases,
        "verified_rate": round(len(verified_cases) / total_ans, 4),
        "claim_to_source_verified_cases": claim_to_source_verified_cases,
        "claim_to_source_rate": round(len(claim_to_source_verified_cases) / total_ans, 4),
        "completeness_verified_cases": completeness_verified_cases,
        "completeness_rate": round(len(completeness_verified_cases) / total_ans, 4),
        "total_valid_citations": total_valid_citations,
        "total_invalid_citations": total_invalid_citations,
        "missing_citation_cases": missing_citation_cases,
        "invalid_citation_cases": invalid_citation_cases,
        "unsupported_claim_cases": unsupported_claim_cases,
        "uncited_claim_cases": uncited_claim_cases,
        "incomplete_answer_cases": incomplete_answer_cases,
        "partially_supported_cases": partially_supported_cases,
        "abstention_cases": abstention_cases,
        "unanswerable_total": len(unanswerable_results),
        "correct_abstentions": correct_abstentions,
        "failed_abstentions": failed_abstentions,
        "abstention_accuracy": round(
            len(correct_abstentions) / len(unanswerable_results), 4
        ) if unanswerable_results else 1.0,
        "failures_by_archetype": failures_by_archetype,
    }


def run_benchmark_for_k(
    dataset: List[EvaluationCase],
    top_k: int,
    include_conversational: bool = False,
) -> Dict[str, Any]:
    """Run all answerable + unanswerable cases (and optional conversational turns) at a specific Top-K."""
    answerable_cases = [c for c in dataset if c.category != QueryCategory.NO_ANSWER]
    unanswerable_cases = [c for c in dataset if c.category == QueryCategory.NO_ANSWER]

    print(f"\n[Top-K={top_k}] Running {len(answerable_cases)} answerable cases (mode={settings.RETRIEVAL_MODE})...")
    answerable_results: List[Dict[str, Any]] = []
    for idx, case in enumerate(answerable_cases, 1):
        res = run_single_live_case(case, retrieval_mode=settings.RETRIEVAL_MODE, top_k=top_k)
        answerable_results.append(res)
        print(
            f"  [K={top_k} {idx:02d}/{len(answerable_cases)}] {case.id} | "
            f"{res['generation_latency_ms']:.0f} ms | "
            f"status={res['citation_validation_status']} | "
            f"c2s={res['claim_to_source_verified']} | "
            f"comp={res['claim_completeness_verified']} | "
            f"abstained={res['abstained']} | "
            f"F1={res['token_f1_lexical_heuristic']:.3f}"
        )

    print(f"[Top-K={top_k}] Running {len(unanswerable_cases)} unanswerable negative controls...")
    unanswerable_results: List[Dict[str, Any]] = []
    for idx, case in enumerate(unanswerable_cases, 1):
        res = run_single_live_case(case, retrieval_mode=settings.RETRIEVAL_MODE, top_k=top_k)
        unanswerable_results.append(res)
        print(
            f"  [K={top_k} {idx:02d}/{len(unanswerable_cases)}] {case.id} | "
            f"{res['generation_latency_ms']:.0f} ms | "
            f"abstained={res['abstained']} | "
            f"status={res['citation_validation_status']}"
        )

    conv_results: List[Dict[str, Any]] = []
    if include_conversational:
        print(f"[Top-K={top_k}] Running multi-turn conversational scenarios...")
        conv_results = run_conversational_scenarios(retrieval_mode=settings.RETRIEVAL_MODE, top_k=top_k)
        for sc in conv_results:
            print(f"  Scenario {sc['scenario_id']}: {sc['title']}")
            for t in sc["turns"]:
                print(
                    f"    Turn {t['turn']} ({t['type']}): '{t['user_question']}' -> '{t['rewritten_query']}' | "
                    f"status={t['citation_validation_status']} | c2s={t['claim_to_source_verified']} | abstained={t['abstained']}"
                )

    audit = audit_citations_and_grounding(answerable_results, unanswerable_results)
    latencies = [r["generation_latency_ms"] for r in answerable_results]
    lat_stats = calculate_percentiles(latencies)
    mean_f1 = (
        sum(r["token_f1_lexical_heuristic"] for r in answerable_results) / len(answerable_results)
        if answerable_results else 0.0
    )
    answered_count = sum(1 for r in answerable_results if not r["abstained"])

    return {
        "top_k": top_k,
        "summary": {
            "answerable_count": len(answerable_results),
            "unanswerable_count": len(unanswerable_results),
            "answerable_answered_count": answered_count,
            "answerable_answered_rate": round(answered_count / len(answerable_results), 4) if answerable_results else 0.0,
            "answerable_abstention_count": len(audit["abstention_cases"]),
            "answerable_abstention_rate": round(len(audit["abstention_cases"]) / len(answerable_results), 4) if answerable_results else 0.0,
            "mean_token_f1_lexical_heuristic": round(mean_f1, 4),
            "latency_percentiles_ms": lat_stats,
        },
        "citation_grounding_audit": audit,
        "answerable_cases": answerable_results,
        "unanswerable_cases": unanswerable_results,
        "conversational_scenarios": conv_results,
    }


def generate_live_report_markdown(
    results: Dict[str, Any],
    topk_comparison: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Generate comprehensive Phase 6.6 Markdown evaluation report."""
    env = results["environment"]
    summary = results["summary"]
    audit = results["citation_grounding_audit"]
    answerable = results["answerable_cases"]
    unanswerable = results["unanswerable_cases"]
    conv = results["conversational_scenarios"]

    lines: List[str] = []
    lines.append(f"# Phase 6.6 Live Generation & Claim-Level Citation Audit Report (Dataset v{env['dataset_version']})\n")
    lines.append(f"**Timestamp:** `{env['timestamp']}`  ")
    lines.append(f"**Ollama Version:** `{env['ollama_version']}` (Online: `{env['ollama_available']}`)  ")
    lines.append(f"**Local LLM Model:** `{env['target_llm_model']}` (Available: `{env['target_model_available']}`)  ")
    lines.append(f"**Embedding Model:** `{env['embedding_model']}`  ")
    lines.append(f"**Retrieval Mode:** `{env['retrieval_mode']}` (Evaluated Top-K={results.get('top_k', env['retrieval_top_k'])}, MaxDistance={env['relevance_max_distance']})  ")
    lines.append(f"**ChromaDB Committed Chunks:** `{env['chromadb_committed_chunks']}` across `{env['indexed_documents_count']}` documents  ")
    lines.append(f"**Dataset:** `{env['dataset_path']}` (v{env['dataset_version']}, {env['dataset_total_cases']} cases: {env['dataset_answerable_cases']} answerable, {env['dataset_unanswerable_cases']} unanswerable)\n")

    lines.append("---\n")
    lines.append("## 1. Executive Summary\n")
    lines.append(f"- **Live Answerable Cases Executed:** `{summary['answerable_count']}`")
    lines.append(f"- **Target Chunk Recall Rate (All Target Chunks Retrieved):** `{audit['target_chunks_present_count']}/{summary['answerable_count']}`")
    lines.append(f"- **Answerable Non-Abstention Rate:** `{summary['answerable_answered_count']}/{summary['answerable_count']}` (`{summary['answerable_answered_rate']*100:.1f}%`)")
    lines.append(f"- **False Abstentions (Answerable):** `{summary['answerable_abstention_count']}/{summary['answerable_count']}`")
    lines.append(f"- **Unanswerable Abstention Accuracy:** `{len(audit['correct_abstentions'])}/{audit['unanswerable_total']}` (`{audit['abstention_accuracy']*100:.1f}%`)")
    lines.append(f"- **Strict Citation Verified Rate (`status == verified`):** `{len(audit['verified_cases'])}/{summary['answerable_count']}` (`{audit['verified_rate']*100:.1f}%`)")
    lines.append(f"- **Claim-to-Source Correctness Rate (`claim_to_source_verified`):** `{len(audit['claim_to_source_verified_cases'])}/{summary['answerable_count']}` (`{audit['claim_to_source_rate']*100:.1f}%`)")
    lines.append(f"- **Answer Completeness Rate (`claim_completeness_verified`):** `{len(audit['completeness_verified_cases'])}/{summary['answerable_count']}` (`{audit['completeness_rate']*100:.1f}%`)")
    lines.append(f"- **Mean Token F1 (Lexical Overlap Heuristic Only):** `{summary['mean_token_f1_lexical_heuristic']:.4f}` *(Note: Lexical overlap heuristic — NOT semantic equivalence)*")
    lines.append(f"- **Generation Latency (Answerable, ms):** Mean `{summary['latency_percentiles_ms']['mean']}`, Median `{summary['latency_percentiles_ms']['median']}`, P95 `{summary['latency_percentiles_ms']['p95']}`, Min `{summary['latency_percentiles_ms']['min']}`, Max `{summary['latency_percentiles_ms']['max']}`\n")

    if topk_comparison:
        lines.append("---\n")
        lines.append("## 2. Controlled Top-K Comparison\n")
        lines.append("| Top-K | Target Chunks Retrieved | Non-Abstention Rate | Verified Citations | Invalid Citations | Unsupported Claims | Unanswerable Abstention | Mean Lat (ms) | Median Lat (ms) | P95 Lat (ms) | Token F1 (Heuristic) |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for run in topk_comparison:
            s = run["summary"]
            a = run["citation_grounding_audit"]
            lp = s["latency_percentiles_ms"]
            lines.append(
                f"| **K={run['top_k']}** | {a['target_chunks_present_count']}/{s['answerable_count']} | "
                f"{s['answerable_answered_count']}/{s['answerable_count']} ({s['answerable_answered_rate']*100:.1f}%) | "
                f"{len(a['verified_cases'])}/{s['answerable_count']} ({a['verified_rate']*100:.1f}%) | "
                f"{a['total_invalid_citations']} | {len(a['unsupported_claim_cases'])} | "
                f"{len(a['correct_abstentions'])}/{a['unanswerable_total']} ({a['abstention_accuracy']*100:.1f}%) | "
                f"{lp['mean']:.0f} | {lp['median']:.0f} | {lp['p95']:.0f} | {s['mean_token_f1_lexical_heuristic']:.4f} |"
            )
        lines.append("")

    lines.append("---\n")
    lines.append("## 3. Citation, Claim-to-Source & Completeness Audit\n")
    lines.append(f"- **Answerable Validation Status Counts:** `{audit['answerable_status_counts']}`")
    lines.append(f"- **Total Valid Citations:** `{audit['total_valid_citations']}` | **Total Invalid Citations:** `{audit['total_invalid_citations']}`")
    lines.append(f"- **Missing Citation Cases:** `{audit['missing_citation_cases']}`")
    lines.append(f"- **Invalid Citation Cases:** `{audit['invalid_citation_cases']}`")
    lines.append(f"- **Unsupported Claim Cases:** `{audit['unsupported_claim_cases']}`")
    lines.append(f"- **Uncited Claim Cases:** `{audit['uncited_claim_cases']}`")
    lines.append(f"- **Incomplete Answer Cases:** `{audit['incomplete_answer_cases']}`")
    lines.append(f"- **Partially Supported Cases:** `{audit['partially_supported_cases']}`")
    lines.append(f"- **Answerable Abstentions:** `{audit['abstention_cases']}`")
    lines.append(f"- **Correct Abstentions (Unanswerable):** `{audit['correct_abstentions']}`")
    lines.append(f"- **Failed Abstentions (Unanswerable):** `{audit['failed_abstentions']}`\n")

    failures_by_arch = audit.get("failures_by_archetype", {})
    if failures_by_arch:
        lines.append("### Failures & Non-Verified Cases Grouped by Query Archetype\n")
        lines.append("| Archetype | Failed / Non-Verified Cases | Count |")
        lines.append("| :--- | :--- | :---: |")
        for arch, items in failures_by_arch.items():
            desc = ", ".join(f"{it['case_id']} (`{it['status']}`)" for it in items)
            lines.append(f"| `{arch}` | {desc} | {len(items)} |")
        lines.append("")

    lines.append("---\n")
    lines.append("## 4. Live Answerable Generation Cases\n")
    lines.append("| Case ID | Category | Target Chunks | Latency (ms) | Citation Status | C2S OK | Complete | Token F1 (Lexical) | Abstained | Retrieved Sources |")
    lines.append("| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |")
    for r in answerable:
        srcs = ", ".join(f"{d['source']} p.{d['page']}" for d in r["retrieved_documents"])
        lines.append(
            f"| `{r['case_id']}` | {r['category']} | `{r['all_target_chunks_retrieved']}` | {r['generation_latency_ms']:.0f} | "
            f"`{r['citation_validation_status']}` | `{r['claim_to_source_verified']}` | `{r['claim_completeness_verified']}` | "
            f"{r['token_f1_lexical_heuristic']:.4f} | `{r['abstained']}` | {srcs} |"
        )

    lines.append("\n---\n")
    lines.append("## 5. Live Unanswerable (Negative Control) Cases\n")
    lines.append("| Case ID | Question | Abstained Correctly | Validation Status | Latency (ms) | Generated Answer |")
    lines.append("| :--- | :--- | :---: | :--- | :---: | :--- |")
    for r in unanswerable:
        ans_short = r["generated_answer"].replace("\n", " ")[:140]
        lines.append(
            f"| `{r['case_id']}` | {r['original_question']} | `{r['abstained']}` | `{r['citation_validation_status']}` | {r['generation_latency_ms']:.0f} | {ans_short} |"
        )

    if conv:
        lines.append("\n---\n")
        lines.append("## 6. Multi-Turn Conversational Evaluation\n")
        for sc in conv:
            lines.append(f"### {sc['scenario_id']}: {sc['title']}\n")
            lines.append("| Turn | Type | User Question | Rewritten Retrieval Query | Status | C2S OK | Complete | Abstained | Latency (ms) |")
            lines.append("| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
            for t in sc["turns"]:
                lines.append(
                    f"| {t['turn']} | {t['type']} | {t['user_question']} | {t['rewritten_query']} | "
                    f"`{t['citation_validation_status']}` | `{t['claim_to_source_verified']}` | `{t['claim_completeness_verified']}` | "
                    f"`{t['abstained']}` | {t['generation_latency_ms']:.0f} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6.6 Live RAG Evaluation")
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to benchmark JSON dataset (default: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Single Top-K value to evaluate (defaults to settings.RETRIEVAL_TOP_K)",
    )
    parser.add_argument(
        "--compare-topk",
        type=str,
        default="",
        help="Comma-separated list of Top-K values to compare, e.g. '3,5,6'",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    print("=" * 80)
    print("PHASE 6.6: LIVE GENERATION & CLAIM-LEVEL CITATION INTEGRITY VALIDATION")
    print("=" * 80)

    env = verify_environment(dataset_path=dataset_path)
    print(f"Ollama Available      : {env['ollama_available']} ({env['ollama_status_message']})")
    print(f"Ollama Version        : {env['ollama_version']}")
    print(f"Target Model Available: {env['target_model_available']} ({env['target_llm_model']})")
    print(f"ChromaDB Chunks       : {env['chromadb_committed_chunks']} across {env['indexed_documents_count']} docs")
    print(f"Dataset               : {env['dataset_path']} (v{env['dataset_version']}, {env['dataset_total_cases']} cases)")

    if not env["ollama_available"] or not env["target_model_available"]:
        print("\n[BLOCKER] Ollama service or target model llama3.2:3b is unavailable. Aborting.")
        return 1

    dataset = load_dataset_from_json(dataset_path)

    if args.compare_topk.strip():
        try:
            from app.generation import get_llm
            get_llm().invoke("Warmup check. Reply OK.")
        except Exception:
            pass

        k_list = [int(x.strip()) for x in args.compare_topk.split(",") if x.strip()]
        primary_k = settings.RETRIEVAL_TOP_K if settings.RETRIEVAL_TOP_K in k_list else k_list[0]
        comparisons = [
            run_benchmark_for_k(dataset, top_k=k, include_conversational=(k == primary_k))
            for k in k_list
        ]
        primary = next((c for c in comparisons if c["top_k"] == primary_k), comparisons[0])
        full_results = {
            "environment": env,
            "top_k": primary["top_k"],
            "summary": primary["summary"],
            "citation_grounding_audit": primary["citation_grounding_audit"],
            "answerable_cases": primary["answerable_cases"],
            "unanswerable_cases": primary["unanswerable_cases"],
            "conversational_scenarios": primary["conversational_scenarios"],
            "topk_comparison": [
                {
                    "top_k": c["top_k"],
                    "summary": c["summary"],
                    "citation_grounding_audit": c["citation_grounding_audit"],
                    "answerable_cases": c["answerable_cases"],
                    "unanswerable_cases": c["unanswerable_cases"],
                }
                for c in comparisons
            ],
        }
        ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = Path("evaluation/results") / f"topk_comparison_{ts_slug}.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)
        print(f"\n[✓] Saved Top-K comparison JSON to: {json_path}")

        md_text = generate_live_report_markdown(full_results, topk_comparison=comparisons)
        md_path = Path("evaluation/reports") / f"TOPK_COMPARISON_REPORT_{ts_slug}.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        print(f"[✓] Saved Top-K comparison Markdown report to: {md_path}")
        return 0

    chosen_k = args.top_k if args.top_k is not None else settings.RETRIEVAL_TOP_K
    run_res = run_benchmark_for_k(dataset, top_k=chosen_k, include_conversational=True)
    full_results = {
        "environment": env,
        **run_res,
    }

    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = Path("evaluation/results") / f"live_eval_results_{ts_slug}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)
    print(f"\n[✓] Saved live evaluation JSON to: {json_path}")

    md_text = generate_live_report_markdown(full_results)
    md_path = Path("evaluation/reports") / f"LIVE_EVALUATION_REPORT_{ts_slug}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"[✓] Saved live evaluation Markdown report to: {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

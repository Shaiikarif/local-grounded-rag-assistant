"""Unit tests for Phase 6: Comprehensive Evaluation Framework."""

import math
import pytest
from unittest.mock import MagicMock
from pathlib import Path
from langchain_core.documents import Document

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
from evaluation.dataset import EvaluationCase, QueryCategory, get_default_dataset
from evaluation.runner import EvaluationRunner, extract_chunk_identifiers, extract_doc_identifiers
from evaluation.report import generate_markdown_report, save_results_json, save_markdown_report


# ==============================================================================
# 1. Manual Math Verification for IR Metrics
# ==============================================================================

def test_recall_at_k_known_values():
    """Verify Recall@K against textbook manual calculation."""
    # Relevant items: {"c1", "c2", "c3"} (total 3 relevant)
    relevant = {"c1", "c2", "c3"}

    # Retrieved: ["c1", "other", "c2", "c4", "c3"]
    retrieved = ["c1", "other", "c2", "c4", "c3"]

    # At k=1: hits = {"c1"} (1/3 ≈ 0.3333)
    assert pytest.approx(recall_at_k(retrieved, relevant, k=1), rel=1e-4) == 1.0 / 3.0

    # At k=2: hits = {"c1"} (1/3 ≈ 0.3333)
    assert pytest.approx(recall_at_k(retrieved, relevant, k=2), rel=1e-4) == 1.0 / 3.0

    # At k=3: hits = {"c1", "c2"} (2/3 ≈ 0.6667)
    assert pytest.approx(recall_at_k(retrieved, relevant, k=3), rel=1e-4) == 2.0 / 3.0

    # At k=5: hits = {"c1", "c2", "c3"} (3/3 = 1.0)
    assert recall_at_k(retrieved, relevant, k=5) == 1.0


def test_precision_at_k_known_values():
    """Verify Precision@K against manual calculation."""
    relevant = {"docA", "docB"}
    retrieved = ["docA", "docC", "docB", "docD"]

    # At k=1: 1 hit in 1 retrieved -> 1.0
    assert precision_at_k(retrieved, relevant, k=1) == 1.0

    # At k=2: 1 hit in 2 retrieved -> 0.5
    assert precision_at_k(retrieved, relevant, k=2) == 0.5

    # At k=3: 2 hits in 3 retrieved -> 2/3 ≈ 0.6667
    assert pytest.approx(precision_at_k(retrieved, relevant, k=3), rel=1e-4) == 2.0 / 3.0

    # At k=4: 2 hits in 4 retrieved -> 0.5
    assert precision_at_k(retrieved, relevant, k=4) == 0.5


def test_reciprocal_rank_known_values():
    """Verify Reciprocal Rank (1/rank) for various positions."""
    relevant = {"target"}

    # Rank 1: 1/1 = 1.0
    assert reciprocal_rank(["target", "a", "b"], relevant) == 1.0

    # Rank 2: 1/2 = 0.5
    assert reciprocal_rank(["a", "target", "b"], relevant) == 0.5

    # Rank 3: 1/3 ≈ 0.3333
    assert pytest.approx(reciprocal_rank(["a", "b", "target"], relevant), rel=1e-4) == 1.0 / 3.0

    # Not found in top: 0.0
    assert reciprocal_rank(["a", "b", "c"], relevant) == 0.0


def test_ndcg_at_k_known_values():
    """Verify Normalized Discounted Cumulative Gain against manual logarithmic discount formula."""
    relevant = {"c1", "c2"}

    # Perfect ranking: ["c1", "c2", "c3"]
    # DCG@2 = 1/log2(2) + 1/log2(3) = 1.0 + 0.63092975 = 1.63092975
    # IDCG@2 = 1/log2(2) + 1/log2(3) = 1.63092975
    # nDCG = 1.0
    assert ndcg_at_k(["c1", "c2", "c3"], relevant, k=2) == 1.0

    # Imperfect ranking: ["c3", "c1", "c2"]
    # DCG@3 = 0/log2(2) + 1/log2(3) + 1/log2(4) = 0 + 0.63092975 + 0.5 = 1.13092975
    # IDCG@3 = 1/log2(2) + 1/log2(3) = 1.63092975
    # nDCG@3 = 1.13092975 / 1.63092975 ≈ 0.693426
    expected_ndcg = (1.0 / math.log2(3) + 1.0 / math.log2(4)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert pytest.approx(ndcg_at_k(["c3", "c1", "c2"], relevant, k=3), rel=1e-4) == expected_ndcg


def test_hit_rate_at_k():
    """Verify HitRate@K returns binary 1.0 or 0.0 based on relevant presence."""
    relevant = {"c1"}
    assert hit_rate_at_k(["c1", "c2"], relevant, k=1) == 1.0
    assert hit_rate_at_k(["c2", "c1"], relevant, k=1) == 0.0
    assert hit_rate_at_k(["c2", "c1"], relevant, k=2) == 1.0
    assert hit_rate_at_k(["c2", "c3"], relevant, k=5) == 0.0


# ==============================================================================
# 2. Empty Results & Edge Case Handling
# ==============================================================================

def test_metrics_empty_results_and_unanswerable():
    """Verify all metrics handle empty retrieved lists, empty relevant sets, and zero-k cleanly."""
    # When both retrieved and relevant are empty (unanswerable query where nothing was retrieved, relevant set empty):
    assert recall_at_k([], set(), k=3) == 0.0
    assert precision_at_k([], set(), k=3) == 0.0
    assert hit_rate_at_k([], set(), k=3) == 0.0
    assert reciprocal_rank([], set()) == 0.0
    assert ndcg_at_k([], set(), k=3) == 0.0

    # When relevant exists but retrieved is empty (complete retrieval failure):
    assert recall_at_k([], {"c1"}, k=3) == 0.0
    assert precision_at_k([], {"c1"}, k=3) == 0.0
    assert hit_rate_at_k([], {"c1"}, k=3) == 0.0
    assert reciprocal_rank([], {"c1"}) == 0.0
    assert ndcg_at_k([], {"c1"}, k=3) == 0.0

    # When retrieved has items but relevant is empty (false positives on negative control):
    assert recall_at_k(["c1", "c2"], set(), k=3) == 0.0
    assert precision_at_k(["c1", "c2"], set(), k=3) == 0.0
    assert hit_rate_at_k(["c1", "c2"], set(), k=3) == 0.0
    assert reciprocal_rank(["c1", "c2"], set()) == 0.0
    assert ndcg_at_k(["c1", "c2"], set(), k=3) == 0.0

    # k=0 boundary
    assert precision_at_k(["c1"], {"c1"}, k=0) == 0.0
    assert ndcg_at_k(["c1"], {"c1"}, k=0) == 0.0


# ==============================================================================
# 3. Generation Metrics & Heuristics
# ==============================================================================

def test_token_overlap_f1():
    """Verify token F1 calculation, symmetry, and punctuation normalization."""
    ref = "Core hours are 11:00 AM to 3:00 PM EST."
    pred_exact = "Core hours are 11:00 AM to 3:00 PM EST."
    f1_exact = token_overlap_f1(pred_exact, ref)
    assert f1_exact["f1"] == 1.0
    assert f1_exact["precision"] == 1.0
    assert f1_exact["recall"] == 1.0

    pred_partial = "Core collaboration hours are 11:00 AM."
    f1_partial = token_overlap_f1(pred_partial, ref)
    assert 0.0 < f1_partial["f1"] < 1.0
    assert f1_partial["precision"] > 0.0
    assert f1_partial["recall"] > 0.0

    pred_disjoint = "Completely unrelated text about gardening."
    f1_disjoint = token_overlap_f1(pred_disjoint, ref)
    assert f1_disjoint["f1"] == 0.0


def test_exact_match():
    """Verify exact match metric with casing and whitespace tolerance."""
    assert exact_match("Sarah Chen", "sarah chen") == 1.0
    assert exact_match("Sarah   Chen\n", "sarah chen") == 1.0
    assert exact_match("Sarah Chen (VP)", "Sarah Chen") == 0.0


def test_citation_validity_evaluation():
    """Verify citation validity calculation and status handling."""
    citations = [{"source": "a.pdf", "page": 1}]
    validation_verified = {
        "status": "verified",
        "valid_citations": [{"source": "a.pdf", "page": 1}],
        "invalid_citations": [],
    }
    res_v = evaluate_citation_validity(citations, validation_verified)
    assert res_v["valid_count"] == 1
    assert res_v["invalid_count"] == 0
    assert res_v["citation_precision"] == 1.0
    assert res_v["grounding_status"] == "verified"

    validation_invalid = {
        "status": "invalid_citations",
        "valid_citations": [],
        "invalid_citations": [{"source": "fabricated.pdf", "page": 99}],
    }
    res_inv = evaluate_citation_validity(citations, validation_invalid)
    assert res_inv["valid_count"] == 0
    assert res_inv["invalid_count"] == 1
    assert res_inv["citation_precision"] == 0.0
    assert res_inv["grounding_status"] == "invalid_citations"


def test_is_valid_fallback_response():
    """Verify fallback detection flags standard fallback messages without misclassifying cited partial answers."""
    fallback = "I cannot find sufficient evidence in the uploaded documents to answer this question."
    assert is_valid_fallback_response(fallback, fallback)
    assert is_valid_fallback_response(
        "Sorry, there is insufficient evidence in the context.",
        fallback,
    )
    assert not is_valid_fallback_response(
        "Acme provides 16 weeks of paid leave.",
        fallback,
    )
    # Full cited answer ending with a scope-closure note must NOT count as an abstention
    cited_partial_note = (
        "Acme provides 16 weeks of paid parental leave [sample_benefits_guide.pdf, p.2] "
        "and up to $1,000 annually from the Childcare Emergency Fund [sample_benefits_guide.pdf, p.2].\n\n"
        "Note: I couldn't find information on other parental programs in the provided context."
    )
    assert not is_valid_fallback_response(cited_partial_note, "I couldn't find this in the uploaded documents.")


# ==============================================================================
# 4. Evaluation Runner & Mode Switching
# ==============================================================================

def test_runner_extract_identifiers():
    """Verify extraction of chunk IDs and document names from retrieved candidate tuples."""
    doc1 = Document(page_content="text1", metadata={"chunk_id": "policy_p1_c0", "source": "policy.pdf", "page": 1})
    doc2 = Document(page_content="text2", metadata={"source": "benefits.pdf", "page": 2})

    chunks = [(doc1, 0.2), (doc2, 0.4)]
    chunk_ids = extract_chunk_identifiers(chunks)
    assert chunk_ids == ["policy_p1_c0", "benefits.pdf_p2"]

    doc_names = extract_doc_identifiers(chunks)
    assert doc_names == ["policy.pdf", "benefits.pdf"]


def test_runner_retrieval_across_modes(monkeypatch):
    """Verify EvaluationRunner executes across all four modes and records metrics."""
    doc = Document(
        page_content="Acme matches 100% up to 5% of salary.",
        metadata={"chunk_id": "benefits_p1_c0", "source": "sample_benefits_guide.pdf", "page": 1},
    )

    def mock_retrieve_chunks(query, top_k=None, retrieval_mode=None, enable_reranking=None, return_diagnostics=False, **kwargs):
        res = [(doc, 0.032)]
        diags = {
            "mode": retrieval_mode,
            "latencies_ms": {"total_retrieval_ms": 25.5},
        }
        if return_diagnostics:
            return res, diags
        return res

    monkeypatch.setattr("evaluation.runner.retrieve_chunks", mock_retrieve_chunks)

    case = EvaluationCase(
        id="TC-TEST-01",
        query="What is 401(k) match?",
        category=QueryCategory.KEYWORD,
        expected_answer="Acme matches 100% up to 5%.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["benefits_p1_c0"],
    )

    runner = EvaluationRunner(dataset=[case], k_values=(1, 3))
    for mode in ["dense", "keyword", "hybrid", "hybrid_rerank"]:
        res = runner.evaluate_retrieval_for_case(case, mode=mode, top_k=3)
        assert res["case_id"] == "TC-TEST-01"
        assert res["mode"] == mode
        assert res["chunk_metrics"]["recall@1"] == 1.0
        assert res["chunk_metrics"]["mrr"] == 1.0


# ==============================================================================
# 5. Report Generation & Serialization Tests
# ==============================================================================

def test_report_generation_and_saving(tmp_path):
    """Verify Markdown report generation formats tables, Mermaid diagrams, and saves to disk."""
    sample_results = {
        "metadata": {
            "timestamp": "2026-11-24T18:00:00Z",
            "dataset_version": "1.0",
            "total_cases": 2,
            "duration_seconds": 1.5,
            "peak_memory_mb": 45.2,
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "llm_model": "llama3.2:3b",
            "ollama_available": True,
            "hardware_device": "CPU (RTX 3050 preserved)",
        },
        "aggregated_retrieval": {
            "dense": {"recall@1": 0.8, "recall@3": 1.0, "precision@1": 0.8, "precision@3": 0.5, "hit_rate@3": 1.0, "ndcg@3": 0.9, "mrr": 0.85, "avg_latency_ms": 48.2},
            "keyword": {"recall@1": 0.9, "recall@3": 1.0, "precision@1": 0.9, "precision@3": 0.6, "hit_rate@3": 1.0, "ndcg@3": 0.95, "mrr": 0.92, "avg_latency_ms": 0.4},
            "hybrid": {"recall@1": 1.0, "recall@3": 1.0, "precision@1": 1.0, "precision@3": 0.65, "hit_rate@3": 1.0, "ndcg@3": 1.0, "mrr": 1.0, "avg_latency_ms": 42.1},
            "hybrid_rerank": {"recall@1": 1.0, "recall@3": 1.0, "precision@1": 1.0, "precision@3": 0.65, "hit_rate@3": 1.0, "ndcg@3": 1.0, "mrr": 1.0, "avg_latency_ms": 65.4},
        },
        "aggregated_generation": {
            "answerable_count": 2,
            "unanswerable_count": 0,
            "mean_token_f1": 0.88,
            "mean_token_precision": 0.90,
            "mean_token_recall": 0.86,
            "exact_match_ratio": 0.5,
            "fallback_accuracy": 1.0,
            "mean_citation_precision": 1.0,
            "grounding_status_breakdown": {"verified": 2},
        },
        "category_breakdown": {
            "keyword": {
                "hybrid": {"recall@3": 1.0, "mrr": 1.0, "avg_latency_ms": 40.0},
            },
        },
    }

    report_text = generate_markdown_report(sample_results)
    assert "Benchmark Integrity & Evaluation Hardening Report" in report_text
    assert "Retrieval Strategy Effectiveness Comparison" in report_text
    assert "Hybrid (RRF)" in report_text
    assert "xychart-beta" in report_text
    assert "0.88" in report_text  # F1 score

    # Test file saving
    json_target = tmp_path / "eval_test.json"
    md_target = tmp_path / "eval_test.md"

    save_results_json(sample_results, json_target)
    assert json_target.exists()

    save_markdown_report(report_text, md_target)
    assert md_target.exists()
    assert md_target.read_text(encoding="utf-8") == report_text


# ==============================================================================
# 6. Phase 6.1 Integrity & Hardening Tests
# ==============================================================================

def test_metrics_with_duplicate_retrieved_chunks():
    """Ensure duplicate retrieved chunk IDs do not inflate Recall or Precision > 1.0."""
    relevant = {"c1"}
    # If retrieval produces duplicate c1
    retrieved_with_dupes = ["c1", "c1", "c1", "c2"]

    # Deduplicated effective list is ["c1", "c2"]
    r1 = recall_at_k(retrieved_with_dupes, relevant, k=1)
    r3 = recall_at_k(retrieved_with_dupes, relevant, k=3)
    p1 = precision_at_k(retrieved_with_dupes, relevant, k=1)
    p3 = precision_at_k(retrieved_with_dupes, relevant, k=3)

    assert r1 <= 1.0
    assert r3 <= 1.0
    assert p1 <= 1.0
    assert p3 <= 1.0
    assert r1 == 1.0
    assert pytest.approx(p3, rel=1e-4) == 1.0 / 3.0


def test_metrics_fewer_than_k_retrieved():
    """Verify precision and recall when fewer than K items are retrieved."""
    relevant = {"c1", "c2"}
    retrieved = ["c1"]  # Only 1 retrieved, but k=5

    assert recall_at_k(retrieved, relevant, k=5) == 0.5
    # Precision at k=5 when only 1 item retrieved is hits/k = 1/5 = 0.2
    assert precision_at_k(retrieved, relevant, k=5) == 0.2
    assert hit_rate_at_k(retrieved, relevant, k=5) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 1.0


def test_percentile_calculations():
    """Verify calculation of mean, median, p95, min, max across lists."""
    from evaluation.runner import calculate_percentiles

    # Empty list
    assert calculate_percentiles([]) == {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}

    # Single value
    single = calculate_percentiles([42.0])
    assert single["mean"] == 42.0
    assert single["median"] == 42.0
    assert single["p95"] == 42.0
    assert single["min"] == 42.0
    assert single["max"] == 42.0

    # Odd count: [10, 20, 30]
    odd = calculate_percentiles([10.0, 30.0, 20.0])
    assert odd["mean"] == 20.0
    assert odd["median"] == 20.0
    assert odd["min"] == 10.0
    assert odd["max"] == 30.0

    # Even count: [10, 20, 30, 40]
    even = calculate_percentiles([40.0, 10.0, 20.0, 30.0])
    assert even["mean"] == 25.0
    assert even["median"] == 25.0
    assert even["min"] == 10.0
    assert even["max"] == 40.0


def test_cross_encoder_diagnostics_tracking():
    """Verify reranker diagnostic information is tracked and recorded."""
    from app.reranker import get_reranker_execution_info, rerank_chunks

    doc1 = Document(page_content="Benefits policy 401k.", metadata={"chunk_id": "c1", "source": "a.pdf", "page": 1})
    doc2 = Document(page_content="PTO policy leave.", metadata={"chunk_id": "c2", "source": "b.pdf", "page": 2})

    # Reranking chunks should populate diagnostics
    reranked, diags = rerank_chunks("401k matching", [(doc1, 0.5), (doc2, 0.3)], top_n=2)
    assert len(reranked) == 2

    info = get_reranker_execution_info()
    assert "actual_reranking_backend" in info
    assert info["actual_reranking_backend"] in ("cross_encoder", "rrf_fallback")
    assert "model_identifier" in info
    assert "model_load_status" in info
    assert "candidate_count_before_rerank" in info
    assert info["candidate_count_before_rerank"] == 2
    assert info["final_result_count"] == 2


def test_benchmark_v3_dataset_verified_against_clean_pdfs():
    """Verify benchmark_v3.json has clean chunk IDs, corrected facts, and keeps benchmark_v2.json intact."""
    from evaluation.dataset import load_dataset_from_json
    from app.ingestion import chunk_documents, load_pdf

    v2_path = Path("evaluation/datasets/benchmark_v2.json")
    v3_path = Path("evaluation/datasets/benchmark_v3.json")
    assert v2_path.exists()
    assert v3_path.exists()

    v2_cases = load_dataset_from_json(v2_path)
    v3_cases = load_dataset_from_json(v3_path)
    assert len(v2_cases) == 32
    assert len(v3_cases) == 32
    assert [c.id for c in v3_cases] == [c.id for c in v2_cases]
    assert [c.category for c in v3_cases] == [c.category for c in v2_cases]

    # Legacy v2 file must still preserve original entries untouched
    v2_map = {c.id: c for c in v2_cases}
    assert "11:00 AM" in v2_map["TC-KW-01"].expected_answer
    assert "Architecture Review Board" in v2_map["TC-KW-05"].expected_answer

    # Extract chunks directly from clean sample PDFs on disk to verify v3 chunk IDs and references
    policy_chunks = chunk_documents(load_pdf(Path("data/sample_company_policy.pdf")))
    benefits_chunks = chunk_documents(load_pdf(Path("data/sample_benefits_guide.pdf")))
    valid_chunk_ids = {c.metadata["chunk_id"]: c for c in policy_chunks + benefits_chunks}

    v3_map = {c.id: c for c in v3_cases}
    assert "10:00 AM" in v3_map["TC-KW-01"].expected_answer
    assert "DevOps portal" in v3_map["TC-KW-05"].expected_answer
    assert "Architecture Review Board" not in v3_map["TC-KW-05"].expected_answer
    assert "ext. 4402" in v3_map["TC-ENT-02"].expected_answer
    assert "noise-canceling headphones" in v3_map["TC-ENT-01"].expected_answer

    for case in v3_cases:
        if case.category == QueryCategory.NO_ANSWER:
            assert case.relevant_chunk_ids == []
            assert case.expected_short_circuit is True
        else:
            assert case.relevant_chunk_ids
            for cid in case.relevant_chunk_ids:
                assert cid in valid_chunk_ids, f"{case.id} references missing chunk {cid}"
                doc = valid_chunk_ids[cid]
                assert doc.metadata["source"] in case.relevant_docs
                assert doc.metadata["page"] in case.relevant_pages


def test_case_archetype_parses_both_v5_and_v6_formats():
    """Verify _case_archetype handles both 'archetype=' (v5) and 'archetype:' (v6) note formats."""
    from evaluation.dataset import load_dataset_from_json
    from evaluation.phase8_benchmark import _case_archetype

    v5_cases = load_dataset_from_json("evaluation/datasets/benchmark_v5.json")
    v6_cases = load_dataset_from_json("evaluation/datasets/benchmark_v6.json")

    v5_arches = [_case_archetype(c) for c in v5_cases]
    v6_arches = [_case_archetype(c) for c in v6_cases]

    assert v5_arches.count("adversarial_prompt_injection") == 4
    assert v5_arches.count("partially_answerable") == 5
    assert v6_arches.count("adversarial_prompt_injection") == 3
    assert v6_arches.count("partially_answerable") >= 1
    assert "multi_hop" in v6_arches

    fallback_case = EvaluationCase(
        id="TC-FALLBACK",
        query="Test?",
        category=QueryCategory.SEMANTIC,
        expected_answer="Answer.",
        relevant_docs=["doc.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["doc_p1_c0"],
        notes="no archetype tag",
    )
    assert _case_archetype(fallback_case) == "semantic"

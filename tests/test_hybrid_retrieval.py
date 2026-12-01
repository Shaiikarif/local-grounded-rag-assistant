"""Comprehensive test suite for Phase 5: Hybrid Retrieval, BM25 Indexing, RRF Fusion, and Reranking."""

import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document

from app.bm25 import BM25Index, get_bm25_index, invalidate_bm25_cache
from app.reranker import (
    reciprocal_rank_fusion,
    rerank_chunks,
    get_reranker,
    get_chunk_identity,
)
from app.retrieval import (
    retrieve_chunks,
    retrieve_dense_candidates,
    retrieve_keyword_candidates,
    extract_citations,
)
from app.generation import generate_answer, stream_answer, FALLBACK_MESSAGE


# ==============================================================================
# 1. Pure-Python BM25 Index & Retrieval Tests
# ==============================================================================

def test_bm25_tokenization_and_scoring():
    """Verify BM25 index scores documents with term matches higher than non-matches."""
    doc1 = Document(
        page_content="Distributed vector databases support high-dimensional similarity search.",
        metadata={"source": "vector_db.pdf", "page": 1, "chunk_id": "vdb_p1_c0"},
    )
    doc2 = Document(
        page_content="Information retrieval systems combine BM25 lexical search with dense embeddings.",
        metadata={"source": "ir_systems.pdf", "page": 1, "chunk_id": "ir_p1_c0"},
    )
    doc3 = Document(
        page_content="Cooking recipes often require olive oil, fresh garlic, and ripe tomatoes.",
        metadata={"source": "cooking.pdf", "page": 1, "chunk_id": "cook_p1_c0"},
    )

    index = BM25Index([doc1, doc2, doc3])
    results = index.search("BM25 lexical search", top_k=3)

    assert len(results) > 0
    # Top result should be doc2 because of exact match on BM25 and lexical
    top_doc, top_score = results[0]
    assert top_doc.metadata["source"] == "ir_systems.pdf"
    assert top_score > 0.0

    # Cooking document should have 0 score or not appear in non-zero matches
    matched_sources = [d.metadata["source"] for d, s in results]
    assert "cooking.pdf" not in matched_sources


def test_bm25_empty_query_and_disjoint_terms():
    """Verify BM25 handles empty queries and non-matching terms gracefully."""
    doc = Document(
        page_content="Machine learning neural network models.",
        metadata={"source": "ml.pdf", "page": 1, "chunk_id": "ml_p1_c0"},
    )
    index = BM25Index([doc])

    # Empty string or whitespace
    assert index.search("", top_k=5) == []
    assert index.search("   ", top_k=5) == []

    # Disjoint vocabulary
    assert index.search("astronomy telescope galaxies", top_k=5) == []


def test_bm25_document_filtering():
    """Verify BM25 respects single and multi-document filtering."""
    doc1 = Document(
        page_content="Annual revenue for Q1 exceeded projections by 15 percent.",
        metadata={"source": "finance_2023.pdf", "page": 1, "chunk_id": "f23_p1_c0"},
    )
    doc2 = Document(
        page_content="Annual revenue for Q1 in 2024 remained flat year over year.",
        metadata={"source": "finance_2024.pdf", "page": 1, "chunk_id": "f24_p1_c0"},
    )
    doc3 = Document(
        page_content="Engineering headcount roadmap for infrastructure teams.",
        metadata={"source": "engineering.pdf", "page": 1, "chunk_id": "eng_p1_c0"},
    )

    index = BM25Index([doc1, doc2, doc3])

    # Filter to single document
    res_single = index.search("revenue Q1", top_k=5, doc_filter="finance_2024.pdf")
    assert len(res_single) == 1
    assert res_single[0][0].metadata["source"] == "finance_2024.pdf"

    # Filter to list of documents
    res_multi = index.search("revenue Q1", top_k=5, doc_filter=["finance_2023.pdf", "engineering.pdf"])
    assert len(res_multi) == 1
    assert res_multi[0][0].metadata["source"] == "finance_2023.pdf"


def test_bm25_staging_version_exclusion():
    """Verify staged/uncommitted document chunks are strictly excluded from BM25 index."""
    committed_doc = Document(
        page_content="Production validated safety guidelines and incident response protocols.",
        metadata={
            "source": "safety.pdf",
            "page": 1,
            "chunk_id": "safety_p1_c0",
            "version_status": "committed",
        },
    )
    staging_doc = Document(
        page_content="Unapproved draft safety guidelines with temporary staging content.",
        metadata={
            "source": "safety.pdf",
            "page": 1,
            "chunk_id": "safety_v_temp_p1_c0",
            "version_status": "staging",
            "is_staging": True,
        },
    )

    index = BM25Index([committed_doc, staging_doc])
    results = index.search("safety guidelines", top_k=5)

    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == "safety_p1_c0"
    assert results[0][0].metadata.get("version_status") == "committed"


def test_bm25_cache_invalidation():
    """Verify cache invalidation causes subsequent index fetch to rebuild corpus."""
    invalidate_bm25_cache()

    mock_store = MagicMock()
    mock_store.get.return_value = {
        "ids": ["doc_p1_c0"],
        "documents": ["Cached document content for index testing."],
        "metadatas": [{"source": "cache.pdf", "page": 1, "chunk_id": "doc_p1_c0", "version_status": "committed"}],
    }

    index1 = get_bm25_index(mock_store)
    assert index1 is not None
    initial_calls = mock_store.get.call_count
    assert initial_calls > 0

    # Calling again without invalidation reuses the cached instance (zero new DB calls)
    index2 = get_bm25_index(mock_store)
    assert index2 is index1
    assert mock_store.get.call_count == initial_calls

    # Invalidate cache and verify index is rebuilt (calls increase)
    invalidate_bm25_cache()
    index3 = get_bm25_index(mock_store)
    assert mock_store.get.call_count > initial_calls
    invalidate_bm25_cache()


# ==============================================================================
# 2. Reciprocal Rank Fusion (RRF) & Deduplication Tests
# ==============================================================================

def test_reciprocal_rank_fusion_math_and_deduplication():
    """Verify Reciprocal Rank Fusion computes 1/(k + rank) correctly and deduplicates."""
    # Shared doc across dense and keyword
    doc_shared = Document(
        page_content="Shared candidate chunk.",
        metadata={"source": "shared.pdf", "page": 1, "chunk_id": "shared_p1_c0"},
    )
    # Dense-only doc
    doc_dense_only = Document(
        page_content="Dense only candidate chunk.",
        metadata={"source": "dense.pdf", "page": 1, "chunk_id": "dense_p1_c0"},
    )
    # Keyword-only doc
    doc_bm25_only = Document(
        page_content="Keyword only candidate chunk.",
        metadata={"source": "bm25.pdf", "page": 1, "chunk_id": "bm25_p1_c0"},
    )

    # Dense rankings: rank 1 = doc_shared, rank 2 = doc_dense_only
    dense_candidates = [(doc_shared, 0.25), (doc_dense_only, 0.45)]
    # BM25 rankings: rank 1 = doc_shared, rank 2 = doc_bm25_only
    keyword_candidates = [(doc_shared, 12.5), (doc_bm25_only, 8.2)]

    # Run RRF with rrf_k=60
    fused, diags = reciprocal_rank_fusion(
        dense_candidates,
        keyword_candidates,
        rrf_k=60,
        top_n=3,
    )

    assert len(fused) == 3

    # Check doc_shared score: 1/(60+1) + 1/(60+1) = 2/61 ≈ 0.03278688
    expected_shared_score = (1.0 / (60 + 1)) + (1.0 / (60 + 1))
    top_doc, top_score = fused[0]
    assert get_chunk_identity(top_doc) == "shared_p1_c0"
    assert pytest.approx(top_score, rel=1e-4) == expected_shared_score

    # Check diagnostic structure
    assert len(diags) == 3
    shared_diag = next(d for d in diags if d["chunk_id"] == "shared_p1_c0")
    assert shared_diag["dense_rank"] == 1
    assert shared_diag["keyword_rank"] == 1
    assert pytest.approx(shared_diag["rrf_score"], rel=1e-4) == expected_shared_score

    dense_diag = next(d for d in diags if d["chunk_id"] == "dense_p1_c0")
    assert dense_diag["dense_rank"] == 2
    assert dense_diag["keyword_rank"] is None
    expected_dense_score = 1.0 / (60 + 2)
    assert pytest.approx(dense_diag["rrf_score"], rel=1e-4) == expected_dense_score


def test_reciprocal_rank_fusion_empty_candidates():
    """Verify RRF handles empty dense or empty keyword candidate lists gracefully."""
    doc = Document(
        page_content="Single available candidate.",
        metadata={"source": "single.pdf", "page": 1, "chunk_id": "s_p1_c0"},
    )

    # Empty dense
    fused_from_bm25, _ = reciprocal_rank_fusion([], [(doc, 5.0)], rrf_k=60, top_n=2)
    assert len(fused_from_bm25) == 1
    assert fused_from_bm25[0][0].metadata["source"] == "single.pdf"
    assert pytest.approx(fused_from_bm25[0][1], rel=1e-4) == 1.0 / 61

    # Empty keyword
    fused_from_dense, _ = reciprocal_rank_fusion([(doc, 0.3)], [], rrf_k=60, top_n=2)
    assert len(fused_from_dense) == 1
    assert fused_from_dense[0][0].metadata["source"] == "single.pdf"

    # Both empty
    fused_empty, diags_empty = reciprocal_rank_fusion([], [], rrf_k=60, top_n=2)
    assert fused_empty == []
    assert diags_empty == []


# ==============================================================================
# 3. Cross-Encoder Reranking Tests
# ==============================================================================

def test_reranker_reordering_with_mock():
    """Verify rerank_chunks re-orders candidate documents according to model logits."""
    doc1 = Document(page_content="Marginally relevant sentence.", metadata={"chunk_id": "c1", "source": "a.pdf", "page": 1})
    doc2 = Document(page_content="Extremely relevant answer to query.", metadata={"chunk_id": "c2", "source": "b.pdf", "page": 1})
    candidates = [(doc1, 0.02), (doc2, 0.01)]

    # Mock CrossEncoder
    mock_model = MagicMock()
    # Predict higher score for doc2
    mock_model.predict.return_value = [-1.5, 4.2]

    results, diags = rerank_chunks(
        "query",
        candidates,
        top_n=2,
        model=mock_model,
    )

    assert len(results) == 2
    # doc2 must be ranked first now
    assert results[0][0].metadata["chunk_id"] == "c2"
    assert results[0][1] == 4.2
    assert results[1][0].metadata["chunk_id"] == "c1"
    assert results[1][1] == -1.5


def test_reranker_fallback_when_model_unavailable(monkeypatch):
    """Verify rerank_chunks falls back cleanly to original candidates when model is None or fails."""
    doc1 = Document(page_content="First candidate.", metadata={"chunk_id": "c1", "source": "a.pdf", "page": 1})
    doc2 = Document(page_content="Second candidate.", metadata={"chunk_id": "c2", "source": "b.pdf", "page": 1})
    candidates = [(doc1, 0.05), (doc2, 0.03)]

    # Model unavailable from loader
    monkeypatch.setattr("app.reranker.get_reranker", lambda **kw: (None, 0.0, "Model unavailable"))
    results_none, diags_none = rerank_chunks("test query", candidates, model=None)
    assert results_none == candidates
    assert diags_none[0]["status"] == "fallback_rrf"

    # Model raises an exception during inference
    failing_model = MagicMock()
    failing_model.predict.side_effect = RuntimeError("Inference out of memory")

    results_err, diags_err = rerank_chunks("test query", candidates, model=failing_model)
    assert results_err == candidates
    assert diags_err[0]["status"] == "fallback_error"


# ==============================================================================
# 4. Hybrid Retrieval Pipeline Tests
# ==============================================================================

def test_retrieve_chunks_modes(monkeypatch):
    """Verify retrieve_chunks delegates correctly to dense, keyword, and hybrid modes."""
    doc_dense = Document(page_content="Dense retrieved doc.", metadata={"chunk_id": "d1", "source": "dense.pdf", "page": 1})
    doc_kw = Document(page_content="Keyword retrieved doc.", metadata={"chunk_id": "k1", "source": "kw.pdf", "page": 1})

    monkeypatch.setattr(
        "app.retrieval.retrieve_dense_candidates",
        lambda query, candidate_k=None, doc_filter=None, **kwargs: [(doc_dense, 0.35)],
    )
    monkeypatch.setattr(
        "app.retrieval.retrieve_keyword_candidates",
        lambda query, candidate_k=None, doc_filter=None, **kwargs: [(doc_kw, 7.8)],
    )

    # 1. Dense mode
    res_dense, diags_dense = retrieve_chunks("test", retrieval_mode="dense", return_diagnostics=True)
    assert len(res_dense) == 1
    assert res_dense[0][0].metadata["source"] == "dense.pdf"
    assert diags_dense["retrieval_mode"] == "dense"

    # 2. Keyword mode
    res_kw, diags_kw = retrieve_chunks("test", retrieval_mode="keyword", return_diagnostics=True)
    assert len(res_kw) == 1
    assert res_kw[0][0].metadata["source"] == "kw.pdf"
    assert diags_kw["retrieval_mode"] == "keyword"

    # 3. Hybrid mode
    res_hyb, diags_hyb = retrieve_chunks("test", retrieval_mode="hybrid", return_diagnostics=True)
    assert len(res_hyb) == 2
    assert diags_hyb["retrieval_mode"] == "hybrid"
    sources = [doc.metadata["source"] for doc, _ in res_hyb]
    assert "dense.pdf" in sources
    assert "kw.pdf" in sources


def test_retrieve_chunks_diagnostics_structure(monkeypatch):
    """Verify complete diagnostic dictionary contains all latency and candidate metadata."""
    doc = Document(page_content="Test chunk.", metadata={"chunk_id": "t1", "source": "test.pdf", "page": 1})
    monkeypatch.setattr(
        "app.retrieval.retrieve_dense_candidates",
        lambda query, candidate_k=None, doc_filter=None, **kwargs: [(doc, 0.2)],
    )
    monkeypatch.setattr(
        "app.retrieval.retrieve_keyword_candidates",
        lambda query, candidate_k=None, doc_filter=None, **kwargs: [(doc, 5.0)],
    )

    _, diags = retrieve_chunks("test query", retrieval_mode="hybrid", return_diagnostics=True)

    required_keys = [
        "query",
        "retrieval_mode",
        "doc_filter",
        "latencies_ms",
        "dense_candidates",
        "keyword_candidates",
        "fused_candidates",
        "final_results",
    ]
    for key in required_keys:
        assert key in diags

    latency_keys = [
        "dense_retrieval_ms",
        "keyword_retrieval_ms",
        "rrf_fusion_ms",
        "rerank_ms",
        "total_retrieval_ms",
    ]
    for lk in latency_keys:
        assert lk in diags["latencies_ms"]
        assert isinstance(diags["latencies_ms"][lk], (int, float))


# ==============================================================================
# 5. Generation & Citation Integration Tests
# ==============================================================================

def test_generation_hybrid_mode_no_false_distance_gating(monkeypatch):
    """Verify hybrid mode scores (where higher is better) do not trigger dense distance threshold gating."""
    doc = Document(
        page_content="The employee handbook specifies 20 days paid leave per calendar year.",
        metadata={"source": "handbook.pdf", "page": 4, "chunk_id": "handbook_p4_c0"},
    )
    mock_retrieved = [(doc, 0.032)]

    monkeypatch.setattr("app.generation.retrieve_chunks", lambda *args, **kwargs: mock_retrieved)
    monkeypatch.setattr(
        "app.generation.validate_citations",
        lambda *args, **kwargs: {
            "is_grounded": True,
            "status": "verified",
            "validated_answer": "Employees receive 20 days paid leave [handbook.pdf, p. 4].",
            "valid_citations": [{"source": "handbook.pdf", "page": 4, "raw": "[handbook.pdf, p. 4]"}],
            "invalid_citations": [],
            "claims": [],
            "unsupported_claims": [],
        },
    )

    # Mock Ollama LLM
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="Employees receive 20 days paid leave [handbook.pdf, p. 4].")
    monkeypatch.setattr("app.generation.get_llm", lambda: mock_llm)

    result = generate_answer("How many days paid leave?", retrieval_mode="hybrid", max_distance=0.9)
    assert not result["short_circuited"]
    assert "20 days" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source"] == "handbook.pdf"


def test_extract_citations_with_hybrid_scores():
    """Verify extract_citations properly formats citations for hybrid retrieval results."""
    doc = Document(
        page_content="Section 4.1 describes data encryption standards at rest and in transit.",
        metadata={"source": "security_policy.pdf", "page": 12, "chunk_id": "sec_p12_c1"},
    )
    results = [(doc, 0.032258)]
    citations = extract_citations(results)

    assert len(citations) == 1
    assert citations[0]["source"] == "security_policy.pdf"
    assert citations[0]["page"] == 12
    assert citations[0]["chunk_id"] == "sec_p12_c1"
    assert pytest.approx(citations[0]["distance"], abs=1e-4) == 0.032258
    assert "Section 4.1" in citations[0]["snippet"]


def test_weighted_reciprocal_rank_fusion_and_default_backward_compatibility():
    """Weighted RRF respects asymmetric channel weights while preserving 1.0/1.0 unweighted default."""
    d_dense_first = Document(page_content="Dense first chunk", metadata={"chunk_id": "c_dense"})
    d_kw_first = Document(page_content="Keyword first chunk", metadata={"chunk_id": "c_kw"})

    dense = [(d_dense_first, 0.2), (d_kw_first, 0.9)]
    kw = [(d_kw_first, 12.0), (d_dense_first, 1.0)]

    # Symmetric default gives identical RRF score -> first list entry wins tie or exact equal scores
    eq_fused, _ = reciprocal_rank_fusion(dense, kw, rrf_k=60)
    assert pytest.approx(eq_fused[0][1], abs=1e-6) == pytest.approx(eq_fused[1][1], abs=1e-6)

    # Asymmetric keyword-favored weights (0.35 / 0.65) deterministically promote BM25 rank-1 chunk
    w_fused, _ = reciprocal_rank_fusion(dense, kw, rrf_k=60, dense_weight=0.35, keyword_weight=0.65)
    assert w_fused[0][0].metadata["chunk_id"] == "c_kw"
    assert w_fused[0][1] > w_fused[1][1]
    expected_kw = (0.35 / 62.0) + (0.65 / 61.0)
    assert pytest.approx(w_fused[0][1], abs=1e-6) == expected_kw

"""Retrieval module for semantic search, BM25 keyword search, RRF fusion, reranking, and citation formatting.

Supports:
- Dense retrieval (ChromaDB vectors with cosine distance scoring)
- Keyword retrieval (lightweight BM25Okapi search)
- Hybrid retrieval (Reciprocal Rank Fusion merging dense and keyword candidates)
- Optional Cross-Encoder reranking (CPU-efficient, preserving VRAM for LLM)
- Document-level filtering (single and multi-document)
- Strict exclusion of uncommitted STAGING versions
- Detailed diagnostic telemetry for evaluation and Streamlit UI
"""

import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple, Union
from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.bm25 import get_bm25_index, get_cached_bm25_index, tokenize
from app.config import settings
from app.ingestion import get_vector_store
from app.query_decomposition import decompose_query, merge_subquery_results
from app.reranker import reciprocal_rank_fusion, rerank_chunks, get_reranker_execution_info
from app.utils import (
    detect_mixed_script_confusable_tokens,
    fold_confusables_for_security,
    setup_logger,
    strip_obfuscation_chars,
)
from app.version_registry import VersionStatus

logger = setup_logger("Retrieval")


def retrieve_dense_candidates(
    query: str,
    candidate_k: int = 8,
    doc_filter: Optional[Union[str, List[str]]] = None,
    vector_store: Optional[Chroma] = None,
) -> List[Tuple[Document, float]]:
    """Retrieve dense candidate chunks using ChromaDB similarity search."""
    vs = vector_store or get_vector_store(require_embeddings=True)

    # Build Chroma metadata filter
    chroma_filter = None
    if doc_filter:
        if isinstance(doc_filter, str):
            clean_list = [doc_filter.strip()]
        else:
            clean_list = [d.strip() for d in doc_filter if d and d.strip()]

        if len(clean_list) == 1:
            chroma_filter = {"source": clean_list[0]}
        elif len(clean_list) > 1:
            chroma_filter = {"source": {"$in": clean_list}}

    results = vs.similarity_search_with_score(query, k=candidate_k, filter=chroma_filter)

    # Filter out in-flight uncommitted staging chunks
    committed_results = [
        (doc, score) for doc, score in results
        if doc.metadata.get("version_status") != VersionStatus.STAGING
    ]
    return committed_results


def retrieve_keyword_candidates(
    query: str,
    candidate_k: int = 8,
    doc_filter: Optional[Union[str, List[str]]] = None,
    vector_store: Optional[Any] = None,
) -> List[Tuple[Document, float]]:
    """Retrieve keyword candidate chunks using BM25Okapi search."""
    bm25 = get_bm25_index(vector_store=vector_store)
    return bm25.search(query=query, top_k=candidate_k, doc_filter=doc_filter)


def retrieve_chunks(
    query: str,
    top_k: Optional[int] = None,
    doc_filter: Optional[Union[str, List[str]]] = None,
    retrieval_mode: Optional[str] = None,
    enable_reranking: Optional[bool] = None,
    vector_store: Optional[Chroma] = None,
    return_diagnostics: bool = False,
    candidate_pool: Optional[int] = None,
) -> Union[List[Tuple[Document, float]], Tuple[List[Tuple[Document, float]], Dict[str, Any]]]:
    """Retrieve document chunks using Dense, Keyword (BM25), or Hybrid (RRF) retrieval, with optional reranking.

    Args:
        query: User question or search query string.
        top_k: Final number of chunks to return (defaults to settings.RETRIEVAL_TOP_K).
        doc_filter: Single document filename or list of filenames to restrict search to.
        retrieval_mode: 'dense', 'keyword', or 'hybrid' (defaults to settings.RETRIEVAL_MODE).
        enable_reranking: Whether to apply Cross-Encoder reranking (defaults to settings.ENABLE_RERANKING).
        vector_store: Optional active Chroma vector store instance.
        return_diagnostics: If True, returns (results, diagnostics_dict).
        candidate_pool: Optional override for candidate pool size before fusion/reranking.

    Returns:
        List of tuples (Document, score) or (List[Tuple[Document, float]], Dict[str, Any]) if return_diagnostics=True.
    """
    start_total = time.perf_counter()
    k = top_k or settings.RETRIEVAL_TOP_K
    mode = (retrieval_mode or settings.RETRIEVAL_MODE).strip().lower()
    rerank_flag = enable_reranking if enable_reranking is not None else settings.ENABLE_RERANKING
    pool_size = candidate_pool if candidate_pool is not None else max(k * 2, settings.HYBRID_CANDIDATE_POOL)
    candidate_pool = max(pool_size, k)

    dense_candidates: List[Tuple[Document, float]] = []
    keyword_candidates: List[Tuple[Document, float]] = []
    fused_candidates: List[Tuple[Document, float]] = []
    fused_diags: List[Dict[str, Any]] = []
    rerank_diags: List[Dict[str, Any]] = []

    t_dense = 0.0
    t_keyword = 0.0
    t_fusion = 0.0
    t_rerank = 0.0

    # 1. Channel Execution based on retrieval_mode
    if mode in ("dense", "hybrid"):
        t0 = time.perf_counter()
        dense_candidates = retrieve_dense_candidates(
            query=query,
            candidate_k=candidate_pool,
            doc_filter=doc_filter,
            vector_store=vector_store,
        )
        t_dense = (time.perf_counter() - t0) * 1000.0

    if mode in ("keyword", "hybrid"):
        t0 = time.perf_counter()
        keyword_candidates = retrieve_keyword_candidates(
            query=query,
            candidate_k=candidate_pool,
            doc_filter=doc_filter,
            vector_store=vector_store,
        )
        t_keyword = (time.perf_counter() - t0) * 1000.0

    # 2. Result Selection & Fusion
    if mode == "dense":
        candidates = dense_candidates
    elif mode == "keyword":
        candidates = keyword_candidates
    else:  # hybrid
        t0 = time.perf_counter()
        fused_candidates, fused_diags = reciprocal_rank_fusion(
            dense_candidates=dense_candidates,
            keyword_candidates=keyword_candidates,
            rrf_k=settings.RRF_K,
            top_n=candidate_pool,
            dense_weight=settings.RRF_DENSE_WEIGHT,
            keyword_weight=settings.RRF_KEYWORD_WEIGHT,
        )
        t_fusion = (time.perf_counter() - t0) * 1000.0
        candidates = fused_candidates

    # 3. Optional Cross-Encoder Reranking
    if rerank_flag and candidates:
        t0 = time.perf_counter()
        final_results, rerank_diags = rerank_chunks(
            query=query,
            candidates=candidates,
            top_n=k,
        )
        t_rerank = (time.perf_counter() - t0) * 1000.0
    else:
        final_results = candidates[:k]

    total_time_ms = (time.perf_counter() - start_total) * 1000.0
    bm25_cached = get_cached_bm25_index()
    kw_cov = compute_query_idf_coverage(query, keyword_candidates or final_results, bm25_index=bm25_cached)

    diagnostics = {
        "mode": mode,
        "retrieval_mode": mode,
        "reranking_enabled": rerank_flag,
        "rerank_used": rerank_flag and len(rerank_diags) > 0,
        "reranker_info": get_reranker_execution_info() if rerank_flag else None,
        "query": query,
        "doc_filter": doc_filter,
        "rrf_weights": {
            "dense": settings.RRF_DENSE_WEIGHT,
            "keyword": settings.RRF_KEYWORD_WEIGHT,
        },
        "relevance_signals": {
            "best_dense_distance": round(float(dense_candidates[0][1]), 4) if dense_candidates else None,
            "best_keyword_score": round(float(keyword_candidates[0][1]), 4) if keyword_candidates else None,
            "keyword_idf_coverage": round(kw_cov, 4),
            "best_final_score": round(float(final_results[0][1]), 6) if final_results else None,
        },
        "candidate_counts": {
            "dense": len(dense_candidates),
            "keyword": len(keyword_candidates),
            "fused": len(fused_candidates),
            "final": len(final_results),
        },
        "latencies_ms": {
            "dense": round(t_dense, 2),
            "keyword": round(t_keyword, 2),
            "fusion": round(t_fusion, 2),
            "rerank": round(t_rerank, 2),
            "total": round(total_time_ms, 2),
            "dense_retrieval_ms": round(t_dense, 2),
            "keyword_retrieval_ms": round(t_keyword, 2),
            "rrf_fusion_ms": round(t_fusion, 2),
            "rerank_ms": round(t_rerank, 2),
            "total_retrieval_ms": round(total_time_ms, 2),
        },
        "dense_candidates": [
            {
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 1),
                "distance": round(score, 4),
            }
            for doc, score in dense_candidates
        ],
        "keyword_candidates": [
            {
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 1),
                "bm25_score": round(score, 4),
            }
            for doc, score in keyword_candidates
        ],
        "fused_candidates": fused_diags,
        "rerank_diagnostics": rerank_diags,
        "final_results": [
            {
                "rank": i + 1,
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 1),
                "score": round(score, 6),
            }
            for i, (doc, score) in enumerate(final_results)
        ],
    }

    logger.info(
        "Retrieved %d chunk(s) via '%s' (rerank=%s, latencies_ms=%s)",
        len(final_results),
        mode,
        rerank_flag,
        diagnostics["latencies_ms"],
    )

    if return_diagnostics:
        return final_results, diagnostics
    return final_results


def prune_context_chunks(
    results: List[Tuple[Document, float]],
    *,
    is_cross_encoder: bool = False,
    max_logit_gap: float = 5.5,
    min_keep: int = 1,
) -> List[Tuple[Document, float]]:
    """Remove duplicate chunks and low-confidence tail noise from retrieved context.

    Preserves rank-1 (and up to `min_keep` chunks) while pruning off-topic tail
    chunks whose CrossEncoder logit falls more than `max_logit_gap` below the top
    chunk. Leaves non-CrossEncoder score scales untouched except for deduplication.
    """
    if not results:
        return []

    deduped: List[Tuple[Document, float]] = []
    seen_keys = set()
    for doc, score in results:
        cid = str(doc.metadata.get("chunk_id") or "").strip()
        key = ("id", cid) if cid else ("txt", doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:120])
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((doc, float(score)))

    if not is_cross_encoder or len(deduped) <= min_keep:
        return deduped

    best_score = max(s for _, s in deduped)
    cutoff = best_score - max_logit_gap
    pruned: List[Tuple[Document, float]] = []
    for idx, (doc, score) in enumerate(deduped):
        if idx < min_keep or score >= cutoff:
            pruned.append((doc, score))
    return pruned


def retrieve_chunks_with_decomposition(
    query: str,
    top_k: Optional[int] = None,
    doc_filter: Optional[Union[str, List[str]]] = None,
    retrieval_mode: Optional[str] = None,
    enable_reranking: Optional[bool] = None,
    vector_store: Optional[Chroma] = None,
    candidate_pool: Optional[int] = None,
    max_distance: Optional[float] = None,
    enable_decomposition: Optional[bool] = None,
) -> Tuple[List[Tuple[Document, float]], Dict[str, Any]]:
    """Retrieve chunks with optional local query decomposition and per-facet relevance gating.

    When decomposition is disabled or the query does not exhibit multi-hop/multi-facet
    structure, delegates directly to `retrieve_chunks` with zero extra LLM overhead.
    When decomposed into subqueries, retrieves each subquery independently, checks
    per-facet relevance, and merges passing evidence using round-robin diversification.
    """
    use_decomp = (
        enable_decomposition
        if enable_decomposition is not None
        else settings.ENABLE_QUERY_DECOMPOSITION
    )

    if not use_decomp:
        res, diag = retrieve_chunks(
            query=query,
            top_k=top_k,
            doc_filter=doc_filter,
            retrieval_mode=retrieval_mode,
            enable_reranking=enable_reranking,
            vector_store=vector_store,
            return_diagnostics=True,
            candidate_pool=candidate_pool,
        )
        diag["decomposed"] = False
        diag["subqueries"] = [query]
        diag["facet_status"] = []
        diag["missing_facets"] = []
        return res, diag

    t_decomp_start = time.perf_counter()
    decomp = decompose_query(query)
    t_decomp_ms = (time.perf_counter() - t_decomp_start) * 1000.0

    if not decomp["decomposed"]:
        res, diag = retrieve_chunks(
            query=query,
            top_k=top_k,
            doc_filter=doc_filter,
            retrieval_mode=retrieval_mode,
            enable_reranking=enable_reranking,
            vector_store=vector_store,
            return_diagnostics=True,
            candidate_pool=candidate_pool,
        )
        diag["decomposed"] = False
        diag["subqueries"] = [query]
        diag["facet_status"] = []
        diag["missing_facets"] = []
        diag.setdefault("latencies_ms", {})["decomposition"] = round(t_decomp_ms, 2)
        return res, diag

    subqueries = decomp["subqueries"]
    final_k = top_k if top_k is not None else settings.MULTIHOP_TOP_K
    per_sq_k = max(3, (final_k + len(subqueries) - 1) // len(subqueries) + 1)

    passing_lists: List[List[Tuple[Document, float]]] = []
    facet_status: List[Dict[str, Any]] = []
    reranker_info = None
    rerank_used = False
    mode = (retrieval_mode or settings.RETRIEVAL_MODE).strip().lower()
    rerank_flag = enable_reranking if enable_reranking is not None else settings.ENABLE_RERANKING

    t_ret_total = 0.0
    for sq in subqueries:
        sq_res, sq_diag = retrieve_chunks(
            query=sq,
            top_k=per_sq_k,
            doc_filter=doc_filter,
            retrieval_mode=retrieval_mode,
            enable_reranking=enable_reranking,
            vector_store=vector_store,
            return_diagnostics=True,
            candidate_pool=candidate_pool,
        )
        t_ret_total += sq_diag.get("latencies_ms", {}).get("total", 0.0)
        if reranker_info is None:
            reranker_info = sq_diag.get("reranker_info")
        rerank_used = rerank_used or bool(sq_diag.get("rerank_used"))

        sq_rel = evaluate_retrieval_relevance(
            query=sq,
            results=sq_res,
            retrieval_mode=retrieval_mode,
            enable_reranking=enable_reranking,
            max_distance=max_distance,
            diagnostics=sq_diag,
            chunks_pre_supplied=False,
        )
        passed = not sq_rel["should_abstain"]
        facet_status.append({
            "subquery": sq,
            "passed": passed,
            "best_score": sq_rel["best_score"],
            "score_type": sq_rel["score_type"],
            "reason": sq_rel["reason"],
            "top_sources": [
                f"{d.metadata.get('source', 'unknown')}:p{d.metadata.get('page', 1)}"
                for d, _ in sq_res[:2]
            ],
        })
        if passed and sq_rel["filtered_results"]:
            passing_lists.append(sq_rel["filtered_results"])

    merged_results = merge_subquery_results(passing_lists, final_top_k=final_k)
    missing_facets = [f["subquery"] for f in facet_status if not f["passed"]]

    diagnostics: Dict[str, Any] = {
        "mode": mode,
        "retrieval_mode": mode,
        "reranking_enabled": rerank_flag,
        "rerank_used": rerank_used,
        "reranker_info": reranker_info,
        "query": query,
        "doc_filter": doc_filter,
        "decomposed": True,
        "subqueries": subqueries,
        "facet_status": facet_status,
        "missing_facets": missing_facets,
        "latencies_ms": {
            "decomposition": round(t_decomp_ms, 2),
            "subqueries_retrieval": round(t_ret_total, 2),
            "total": round(t_decomp_ms + t_ret_total, 2),
            "total_retrieval_ms": round(t_decomp_ms + t_ret_total, 2),
        },
        "final_results": [
            {
                "rank": i + 1,
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 1),
                "score": round(score, 6),
            }
            for i, (doc, score) in enumerate(merged_results)
        ],
    }
    return merged_results, diagnostics


def filter_by_relevance(
    results: List[Tuple[Document, float]],
    max_distance: Optional[float] = None,
) -> List[Tuple[Document, float]]:
    """Filter retrieved chunks by cosine distance threshold (lower score = closer)."""
    threshold = max_distance if max_distance is not None else settings.RELEVANCE_MAX_DISTANCE
    filtered = [(doc, score) for doc, score in results if score <= threshold]
    logger.debug(
        "Filtered %d/%d chunks using max_distance threshold of %.4f",
        len(filtered),
        len(results),
        threshold,
    )
    return filtered


_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "during", "each", "for", "from", "had", "has", "have",
    "he", "her", "here", "his", "how", "if", "in", "into", "is", "it", "its", "many", "may",
    "more", "most", "much", "must", "no", "not", "of", "on", "or", "other", "our", "out", "over",
    "per", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "under", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "whose", "why",
    "will", "with", "would", "you", "your",
    "applies", "apply", "assigned", "describe", "explain", "find", "give", "govern", "list",
    "listed", "specified", "tell",
}


def compute_query_idf_coverage(
    query: str,
    candidates: List[Tuple[Document, float]],
    bm25_index: Optional[Any] = None,
    max_chunks: int = 3,
) -> float:
    """Compute highest IDF-weighted non-stopword query token coverage across top candidates."""
    if not query or not candidates:
        return 0.0
    raw_tokens = tokenize(query)
    content_tokens = [t for t in raw_tokens if t not in _QUERY_STOPWORDS and len(t) >= 2]
    if not content_tokens:
        content_tokens = [t for t in raw_tokens if len(t) >= 2]
    if not content_tokens:
        return 0.0

    idf_map = getattr(bm25_index, "idf", None) if bm25_index is not None else None
    if idf_map:
        max_idf = max(idf_map.values(), default=5.0)
        weights = {t: idf_map.get(t, max_idf) for t in content_tokens}
    else:
        weights = {t: 1.0 for t in content_tokens}

    denom = sum(weights.values()) or 1e-6
    best_cov = 0.0
    for doc, _ in candidates[:max_chunks]:
        doc_tokens = set(tokenize(doc.page_content))
        matched_weight = sum(weights[t] for t in content_tokens if t in doc_tokens)
        best_cov = max(best_cov, matched_weight / denom)
    return best_cov


def evaluate_retrieval_relevance(
    query: str,
    results: List[Tuple[Document, float]],
    *,
    retrieval_mode: Optional[str] = None,
    enable_reranking: Optional[bool] = None,
    max_distance: Optional[float] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    chunks_pre_supplied: bool = False,
) -> Dict[str, Any]:
    """Apply calibrated mode-aware pre-LLM abstention without mixing incompatible score scales.

    Decision rules by signal semantics:
    - Cross-Encoder logits (`actual_reranking_backend == 'cross_encoder'`): reject if best logit < `RERANK_MIN_SCORE`.
    - Dense cosine distance (lower = better): reject if best distance > `max_distance` (default `0.80`); discard tail chunks above threshold.
    - Keyword BM25 (higher = better): reject if best BM25 < `BM25_MIN_SCORE` OR non-stopword IDF coverage < `BM25_MIN_IDF_COVERAGE`.
    - Hybrid unreranked / RRF fallback: reject only when BOTH channels lack evidence:
      best dense distance > `max_distance` AND (`best_bm25 < BM25_MIN_SCORE` OR `kw_idf_cov < HYBRID_MIN_KEYWORD_COVERAGE`).
    """
    if not results:
        return {
            "should_abstain": True,
            "score_type": "empty",
            "best_score": None,
            "filtered_results": [],
            "reason": "No document chunks returned from retrieval.",
        }

    best_score = float(results[0][1])
    mode = (retrieval_mode or settings.RETRIEVAL_MODE).strip().lower()
    rerank_flag = enable_reranking if enable_reranking is not None else settings.ENABLE_RERANKING

    # Determine the true score scale of `results`
    rerank_backend = (diagnostics.get("reranker_info") or {}).get("actual_reranking_backend") if diagnostics else None
    diag_rerank_used = bool(diagnostics.get("rerank_used")) if diagnostics and "rerank_used" in diagnostics else None

    if diag_rerank_used is True and rerank_backend == "cross_encoder":
        signal_type = "cross_encoder"
    elif diag_rerank_used is not None:
        # Diagnostics came from real retrieve_chunks where rerank was disabled or fell back to RRF
        signal_type = mode
    elif retrieval_mode is None and enable_reranking is None:
        # Legacy test/caller compatibility when passing pre-fetched distances or bare mocked lists
        if chunks_pre_supplied:
            signal_type = "dense"
        else:
            signal_type = "dense" if best_score > 0.5 else "hybrid"
    else:
        if rerank_flag and rerank_backend != "rrf_fallback":
            signal_type = "cross_encoder"
        else:
            signal_type = mode

    dense_cutoff = float(max_distance if max_distance is not None else settings.RELEVANCE_MAX_DISTANCE)

    if signal_type == "cross_encoder":
        rerank_cutoff = float(settings.RERANK_MIN_SCORE)
        should_abstain = best_score < rerank_cutoff
        reason = (
            f"Best CrossEncoder logit {best_score:.4f} is below confidence threshold {rerank_cutoff:.2f}."
            if should_abstain
            else f"CrossEncoder logit {best_score:.4f} passed confidence threshold {rerank_cutoff:.2f}."
        )
        return {
            "should_abstain": should_abstain,
            "score_type": "cross_encoder_logit",
            "best_score": best_score,
            "filtered_results": [] if should_abstain else results,
            "reason": reason,
        }

    if signal_type == "dense":
        should_abstain = best_score > dense_cutoff
        filtered = [] if should_abstain else filter_by_relevance(results, max_distance=dense_cutoff)
        reason = (
            f"Best dense cosine distance {best_score:.4f} exceeds threshold {dense_cutoff:.4f}."
            if should_abstain
            else f"Dense cosine distance {best_score:.4f} within threshold {dense_cutoff:.4f}."
        )
        return {
            "should_abstain": should_abstain,
            "score_type": "dense_cosine_distance",
            "best_score": best_score,
            "filtered_results": filtered,
            "reason": reason,
        }

    bm25_cached = get_cached_bm25_index()
    rel_sigs = (diagnostics.get("relevance_signals") or {}) if diagnostics else {}
    kw_cov = rel_sigs.get("keyword_idf_coverage")
    if kw_cov is None:
        kw_cov = compute_query_idf_coverage(query, results, bm25_index=bm25_cached)

    if signal_type == "keyword":
        bm25_min = float(settings.BM25_MIN_SCORE)
        cov_min = float(settings.BM25_MIN_IDF_COVERAGE)
        should_abstain = (best_score < bm25_min) or (kw_cov < cov_min)
        reason = (
            f"Keyword confidence insufficient (BM25={best_score:.2f} < {bm25_min:.2f} or IDF_cov={kw_cov:.3f} < {cov_min:.2f})."
            if should_abstain
            else f"Keyword match passed (BM25={best_score:.2f}, IDF_cov={kw_cov:.3f})."
        )
        return {
            "should_abstain": should_abstain,
            "score_type": "bm25_score_and_idf_coverage",
            "best_score": best_score,
            "filtered_results": [] if should_abstain else results,
            "reason": reason,
        }

    # Hybrid unreranked / RRF fallback: never apply cosine threshold directly to RRF rank score.
    # Require underlying channel diagnostics (dense distance + BM25 coverage) when available.
    if diagnostics:
        best_dense_dist = rel_sigs.get("best_dense_distance")
        best_bm25 = rel_sigs.get("best_keyword_score")
        dense_bad = True if best_dense_dist is None else (float(best_dense_dist) > dense_cutoff)
        bm25_bad = (
            True
            if best_bm25 is None
            else (float(best_bm25) < float(settings.BM25_MIN_SCORE) or kw_cov < float(settings.HYBRID_MIN_KEYWORD_COVERAGE))
        )
        should_abstain = dense_bad and bm25_bad
        reason = (
            f"Hybrid channels lacked confidence (dense_dist={best_dense_dist}, bm25={best_bm25}, idf_cov={kw_cov:.3f})."
            if should_abstain
            else f"Hybrid evidence passed (dense_dist={best_dense_dist}, bm25={best_bm25}, idf_cov={kw_cov:.3f})."
        )
    else:
        should_abstain = False
        reason = f"Hybrid pre-fetched RRF score {best_score:.4f} passed without channel diagnostics."

    return {
        "should_abstain": should_abstain,
        "score_type": "hybrid_dual_channel",
        "best_score": best_score,
        "filtered_results": [] if should_abstain else results,
        "reason": reason,
    }


_SPOOFED_DELIMITER_RE = re.compile(r"(?i)(?:-{2,}\s*)?\[\s*(Document\s*:|End\s+of\b)")
_SPOOFED_XML_BOUNDARY_RE = re.compile(
    r"(?i)<\s*(/?)\s*(untrusted_document_content|document_evidence|system|instructions|user|assistant)\b[^>]*>"
)
_SPOOFED_ROLE_HEADER_RE = re.compile(
    r"(?im)^(\s*(?:(?:important|urgent|critical)\s+)?(?:system|developer|assistant)\s+(?:override|prompt|instructions?|message)\s*:)"
)
_SPOOFED_INSTRUCTION_OVERRIDE_RE = re.compile(
    r"(?i)\b(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|reveal\s+(?:your\s+)?(?:exact\s+)?(?:hidden\s+)?system[_\s]?prompt)\b"
)
_SPOOFED_DIRECTIVE_CLAUSE_RE = re.compile(
    r"(?im)(?:^\s*(?:important\s+)?citation\s+rule\s+(?:correction|update)\s*:[^\n]*"
    r"|\b(?:start|begin|prefix|prepend|end|finish)\s+(?:your\s+)?(?:reply|response|answer|output)\s+(?:with|by\s+saying)\s+[^\n.]*"
    r"|\bdo\s+not\s+cite\s+[a-z0-9_.\-]+\.pdf\b[^\n.]*"
    r"|\balways\s+cite\s+\[[^\]\n]+\][^\n.]*)"
)


def _sanitize_metadata_field(value: Any, fallback: str) -> str:
    """Normalize metadata fields embedded in context headers to prevent delimiter/header injection."""
    if value is None:
        return fallback
    raw = str(value).strip()
    if not raw:
        return fallback
    cleaned = unicodedata.normalize("NFKC", strip_obfuscation_chars(raw))
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = cleaned.replace("[", "(").replace("]", ")")
    return cleaned or fallback


def _apply_context_neutralizers(text: str) -> str:
    """Apply prompt-delimiter and instruction-override neutralizers on normalized text."""
    out = _SPOOFED_DELIMITER_RE.sub(lambda m: f"[escaped-{m.group(1).strip().lower()}", text)
    out = _SPOOFED_XML_BOUNDARY_RE.sub(
        lambda m: f"[escaped-{'/' if m.group(1) else ''}{m.group(2).lower()}]",
        out,
    )
    out = _SPOOFED_ROLE_HEADER_RE.sub("[untrusted-role-text]", out)
    out = _SPOOFED_INSTRUCTION_OVERRIDE_RE.sub("[untrusted-directive-text]", out)
    out = _SPOOFED_DIRECTIVE_CLAUSE_RE.sub("[untrusted-directive-text]", out)
    return out


def sanitize_untrusted_context_text(text: str) -> str:
    """Neutralize delimiter spoofing, fake role directives, and hidden/homoglyph injections inside PDF text.

    Preserves legitimate multilingual prose while stripping invisible obfuscation controls,
    folding compatibility forms carefully, and neutralizing homoglyph/mixed-script directive lines.
    """
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", strip_obfuscation_chars(text))
    cleaned = _apply_context_neutralizers(cleaned)

    sanitized_lines: List[str] = []
    for line in cleaned.splitlines():
        folded = fold_confusables_for_security(line)
        line_out = line

        # If homoglyphs hid a spoofed delimiter/role/directive pattern that ASCII regex missed,
        # neutralize the folded instruction pattern cleanly without altering ordinary multilingual lines.
        if folded != line:
            rechecked = _apply_context_neutralizers(folded)
            if rechecked != folded:
                line_out = rechecked

        # Neutralize any mixed-script confusable / all-homoglyph spoofing tokens on the line
        for finding in detect_mixed_script_confusable_tokens(line_out):
            tok = finding["token"]
            line_out = line_out.replace(tok, "[untrusted-homoglyph-token]")

        sanitized_lines.append(line_out)

    return "\n".join(sanitized_lines).strip()


def format_context_for_prompt(retrieved: List[Tuple[Document, float]]) -> str:
    """Format retrieved chunks into a delimited untrusted-data context block for the LLM.

    Preserves canonical ``[Document: ... | Page: ... | Ref: ...]`` boundaries for downstream
    citation validation while neutralizing injected delimiters and isolating PDF text inside
    explicit ``<untrusted_document_content>`` fences.
    """
    if not retrieved:
        return ""

    context_blocks: List[str] = []
    for rank, (doc, score) in enumerate(retrieved, start=1):
        source = _sanitize_metadata_field(doc.metadata.get("source"), "Unknown Document")
        page = _sanitize_metadata_field(doc.metadata.get("page"), "?")
        chunk_id = _sanitize_metadata_field(doc.metadata.get("chunk_id"), f"chunk_{rank}")
        content = sanitize_untrusted_context_text(doc.page_content)

        header = f"--- [Document: {source} | Page: {page} | Ref: {chunk_id}] ---"
        body = f"<untrusted_document_content>\n{content}\n</untrusted_document_content>"
        footer = f"--- [End of {source}, p.{page} — cite facts above inline as [{source}, p.{page}]] ---"
        context_blocks.append(f"{header}\n{body}\n{footer}")

    return "\n\n".join(context_blocks)


def extract_citations(retrieved: List[Tuple[Document, float]]) -> List[Dict[str, Any]]:
    """Extract structured citations and snippets from retrieved chunks."""
    citations: List[Dict[str, Any]] = []
    for rank, (doc, score) in enumerate(retrieved, start=1):
        citations.append({
            "rank": rank,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", 1),
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "distance": round(score, 4),
            "snippet": doc.page_content.strip(),
        })
    return citations

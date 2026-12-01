"""Reciprocal Rank Fusion (RRF) and Cross-Encoder Reranking module.

Implements:
1. Reciprocal Rank Fusion (RRF) to merge dense and sparse/BM25 rankings without duplicate chunks.
2. Lightweight local Cross-Encoder reranking using CPU to preserve VRAM for Ollama LLM.
3. Robust fallback to hybrid/RRF candidates if the reranker model is unavailable.
"""

import hashlib
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.documents import Document

from app.config import settings
from app.utils import setup_logger

logger = setup_logger("Reranker")

_RERANKER_LOCK = threading.Lock()
_CACHED_RERANKER = None
_CACHED_RERANKER_NAME = None


def get_chunk_identity(doc: Document) -> str:
    """Return a unique deterministic identifier for a chunk for deduplication."""
    chunk_id = doc.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    source = doc.metadata.get("source", "doc")
    page = doc.metadata.get("page", 1)
    snippet_hash = hashlib.sha256(doc.page_content[:60].encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{source}_p{page}_{snippet_hash}"


def reciprocal_rank_fusion(
    dense_candidates: List[Tuple[Document, float]],
    keyword_candidates: List[Tuple[Document, float]],
    rrf_k: int = 60,
    top_n: Optional[int] = None,
    dense_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> Tuple[List[Tuple[Document, float]], List[Dict[str, Any]]]:
    """Merge dense and keyword search candidate rankings using weighted Reciprocal Rank Fusion.

    Formula:
        RRF_Score(d) = (dense_weight / (rrf_k + dense_rank)) + (keyword_weight / (rrf_k + keyword_rank))

    Deduplicates identical chunks while preserving original document metadata.
    Direct calls default to uniform weights (1.0, 1.0) for backward compatibility.

    Args:
        dense_candidates: List of (Document, distance_score) from vector store.
        keyword_candidates: List of (Document, bm25_score) from BM25 index.
        rrf_k: Smoothing constant (standard default: 60).
        top_n: Maximum number of merged results to return.
        dense_weight: Weight multiplier for dense rank contribution.
        keyword_weight: Weight multiplier for keyword rank contribution.

    Returns:
        Tuple of:
            - List of (Document, rrf_score) sorted in descending order of RRF score.
            - List of diagnostic dictionaries for each candidate.
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    diagnostics_map: Dict[str, Dict[str, Any]] = {}

    # 1. Process dense candidates
    for rank, (doc, dist_score) in enumerate(dense_candidates, start=1):
        cid = get_chunk_identity(doc)
        doc_map[cid] = doc
        rrf_contrib = float(dense_weight) / (rrf_k + rank)
        scores[cid] = scores.get(cid, 0.0) + rrf_contrib

        diagnostics_map[cid] = {
            "chunk_id": doc.metadata.get("chunk_id", cid),
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "dense_rank": rank,
            "dense_distance": round(dist_score, 4),
            "keyword_rank": None,
            "keyword_score": None,
            "dense_weight": dense_weight,
            "keyword_weight": keyword_weight,
            "rrf_score": 0.0,
        }

    # 2. Process keyword (BM25) candidates
    for rank, (doc, bm25_score) in enumerate(keyword_candidates, start=1):
        cid = get_chunk_identity(doc)
        if cid not in doc_map:
            doc_map[cid] = doc

        rrf_contrib = float(keyword_weight) / (rrf_k + rank)
        scores[cid] = scores.get(cid, 0.0) + rrf_contrib

        if cid not in diagnostics_map:
            diagnostics_map[cid] = {
                "chunk_id": doc.metadata.get("chunk_id", cid),
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "?"),
                "dense_rank": None,
                "dense_distance": None,
                "keyword_rank": rank,
                "keyword_score": round(bm25_score, 4),
                "dense_weight": dense_weight,
                "keyword_weight": keyword_weight,
                "rrf_score": 0.0,
            }
        else:
            diagnostics_map[cid]["keyword_rank"] = rank
            diagnostics_map[cid]["keyword_score"] = round(bm25_score, 4)

    # 3. Sort by combined RRF score descending
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    if top_n is not None:
        sorted_items = sorted_items[:top_n]

    fused_results: List[Tuple[Document, float]] = []
    diagnostics_list: List[Dict[str, Any]] = []

    for cid, rrf_score in sorted_items:
        diag = diagnostics_map[cid]
        diag["rrf_score"] = round(rrf_score, 6)
        diagnostics_list.append(diag)
        fused_results.append((doc_map[cid], rrf_score))

    logger.debug(
        "RRF merged %d dense + %d keyword candidates into %d unique chunks.",
        len(dense_candidates),
        len(keyword_candidates),
        len(fused_results),
    )
    return fused_results, diagnostics_list


_LAST_RERANKER_EXECUTION_INFO: Dict[str, Any] = {
    "actual_reranking_backend": "none",
    "model_identifier": None,
    "model_load_status": "not_attempted",
    "model_initialization_time_ms": 0.0,
    "reranking_inference_time_ms": 0.0,
    "candidate_count_before_rerank": 0,
    "final_result_count": 0,
    "order_changed": False,
    "fallback_reason": None,
}


def get_reranker_execution_info() -> Dict[str, Any]:
    """Retrieve detailed execution metadata from the most recent reranking operation."""
    global _LAST_RERANKER_EXECUTION_INFO
    return dict(_LAST_RERANKER_EXECUTION_INFO)


def get_reranker(model_name: Optional[str] = None, device: Optional[str] = None) -> Tuple[Optional[Any], float, Optional[str]]:
    """Lazily load and return the SentenceTransformers CrossEncoder instance.

    Returns:
        Tuple of (model_instance, init_time_ms, error_message_or_None)
    """
    global _CACHED_RERANKER, _CACHED_RERANKER_NAME

    target_model = model_name or settings.RERANKER_MODEL
    target_device = device or settings.RERANKER_DEVICE

    with _RERANKER_LOCK:
        if _CACHED_RERANKER is not None and _CACHED_RERANKER_NAME == target_model:
            return _CACHED_RERANKER, 0.0, None

        t0 = time.perf_counter()
        try:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading cross-encoder reranker model: '%s' on device '%s'...",
                target_model,
                target_device,
            )
            model = CrossEncoder(target_model, device=target_device)
            init_time_ms = (time.perf_counter() - t0) * 1000.0
            _CACHED_RERANKER = model
            _CACHED_RERANKER_NAME = target_model
            return _CACHED_RERANKER, init_time_ms, None
        except Exception as exc:
            init_time_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = str(exc)
            logger.warning(
                "Could not load cross-encoder reranker '%s': %s. Will fallback to RRF hybrid ranking.",
                target_model,
                err_msg,
            )
            return None, init_time_ms, err_msg


def rerank_chunks(
    query: str,
    candidates: List[Tuple[Document, float]],
    top_n: Optional[int] = None,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    model: Optional[Any] = None,
) -> Tuple[List[Tuple[Document, float]], List[Dict[str, Any]]]:
    """Rerank candidate chunks using a lightweight Cross-Encoder model.

    Falls back cleanly to the input candidates if the reranker model is unavailable.
    Records full execution diagnostics into _LAST_RERANKER_EXECUTION_INFO.

    Args:
        query: User question or search query.
        candidates: List of (Document, score) candidates (typically from RRF fusion).
        top_n: Number of top reranked chunks to return.
        model_name: Optional cross-encoder model name override.
        device: Device to run cross-encoder on ('cpu' or 'cuda').
        model: Optional cross-encoder instance for injection or testing.

    Returns:
        Tuple of:
            - List of (Document, rerank_score) sorted in descending order of relevance.
            - List of diagnostic dictionaries with rerank scores.
    """
    global _LAST_RERANKER_EXECUTION_INFO

    target_model = model_name or settings.RERANKER_MODEL
    k = top_n or settings.RERANKER_TOP_N

    if not candidates or not query:
        _LAST_RERANKER_EXECUTION_INFO = {
            "actual_reranking_backend": "none",
            "model_identifier": target_model,
            "model_load_status": "skipped",
            "model_initialization_time_ms": 0.0,
            "reranking_inference_time_ms": 0.0,
            "candidate_count_before_rerank": 0,
            "final_result_count": 0,
            "order_changed": False,
            "fallback_reason": "Empty candidates or query",
        }
        return [], []

    init_time_ms = 0.0
    load_err = None
    if model is not None:
        reranker = model
    else:
        reranker, init_time_ms, load_err = get_reranker(model_name=model_name, device=device)

    # 1. Fallback when model is not available
    if reranker is None:
        logger.info("Reranker unavailable: falling back directly to hybrid RRF candidates.")
        fallback = candidates[:k]
        fallback_diags = [
            {
                "chunk_id": doc.metadata.get("chunk_id", f"c_{i}"),
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "?"),
                "rerank_score": None,
                "status": "fallback_rrf",
                "backend": "rrf_fallback",
                "notes": ["Reranker model unavailable; fell back to input rankings."],
            }
            for i, (doc, _) in enumerate(fallback)
        ]
        _LAST_RERANKER_EXECUTION_INFO = {
            "actual_reranking_backend": "rrf_fallback",
            "model_identifier": target_model,
            "model_load_status": "failed",
            "model_initialization_time_ms": round(init_time_ms, 2),
            "reranking_inference_time_ms": 0.0,
            "candidate_count_before_rerank": len(candidates),
            "final_result_count": len(fallback),
            "order_changed": False,
            "fallback_reason": load_err or "Model unavailable",
        }
        return fallback, fallback_diags

    # 2. Cross-Encoder Inference
    t_inf_start = time.perf_counter()
    try:
        # Build query-chunk text pairs
        pairs = [[query, doc.page_content] for doc, _ in candidates]
        scores = reranker.predict(pairs)
        t_inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

        scored_candidates: List[Tuple[Document, float, Dict[str, Any]]] = []
        for (doc, _), score in zip(candidates, scores):
            score_val = float(score)
            scored_candidates.append((
                doc,
                score_val,
                {
                    "chunk_id": doc.metadata.get("chunk_id", ""),
                    "source": doc.metadata.get("source", "Unknown"),
                    "page": doc.metadata.get("page", "?"),
                    "rerank_score": round(score_val, 4),
                    "status": "reranked",
                    "backend": "cross_encoder",
                    "notes": [],
                },
            ))

        # Sort descending by cross-encoder score
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        top_candidates = scored_candidates[:k]

        final_chunks = [(doc, score) for doc, score, _ in top_candidates]
        diagnostics = [diag for _, _, diag in top_candidates]

        # Check if ranking order changed compared to input
        initial_order = [get_chunk_identity(d) for d, _ in candidates[:len(final_chunks)]]
        final_order = [get_chunk_identity(d) for d, _ in final_chunks]
        order_changed = initial_order != final_order

        _LAST_RERANKER_EXECUTION_INFO = {
            "actual_reranking_backend": "cross_encoder",
            "model_identifier": target_model,
            "model_load_status": "loaded",
            "model_initialization_time_ms": round(init_time_ms, 2),
            "reranking_inference_time_ms": round(t_inference_ms, 2),
            "candidate_count_before_rerank": len(candidates),
            "final_result_count": len(final_chunks),
            "order_changed": order_changed,
            "fallback_reason": None,
        }

        logger.info(
            "Reranked %d candidates down to %d top chunks (order_changed=%s, inf_ms=%.2f).",
            len(candidates),
            len(final_chunks),
            order_changed,
            t_inference_ms,
        )
        return final_chunks, diagnostics

    except Exception as exc:
        t_inference_ms = (time.perf_counter() - t_inf_start) * 1000.0
        logger.warning("Reranking failed with error: %s. Falling back to hybrid candidates.", exc)
        fallback = candidates[:k]
        fallback_diags = [
            {
                "chunk_id": doc.metadata.get("chunk_id", f"c_{i}"),
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "?"),
                "rerank_score": None,
                "status": "fallback_error",
                "backend": "rrf_fallback",
                "notes": [f"Reranking inference failed: {exc}"],
            }
            for i, (doc, _) in enumerate(fallback)
        ]
        _LAST_RERANKER_EXECUTION_INFO = {
            "actual_reranking_backend": "rrf_fallback",
            "model_identifier": target_model,
            "model_load_status": "failed",
            "model_initialization_time_ms": round(init_time_ms, 2),
            "reranking_inference_time_ms": round(t_inference_ms, 2),
            "candidate_count_before_rerank": len(candidates),
            "final_result_count": len(fallback),
            "order_changed": False,
            "fallback_reason": str(exc),
        }
        return fallback, fallback_diags

"""Information Retrieval (IR) and Generation Evaluation Metrics.

Implements standard IR benchmarks:
- Recall@K
- Precision@K
- Hit Rate@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)

Implements Generation benchmarks:
- Token F1 Score (Lexical overlap heuristic)
- Exact Match (Normalized)
- Citation Validity & Precision
- Grounding & Unsupported Claim Diagnostics
- Fallback Accuracy for Unanswerable Queries
"""

import math
import re
from typing import List, Set, Dict, Any, Optional, Tuple, Union


# ==============================================================================
# 1. Information Retrieval (IR) Metrics
# ==============================================================================

def deduplicate_preserve_order(items: List[str]) -> List[str]:
    """Deduplicate list while preserving original rank order of first appearance."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def recall_at_k(
    retrieved: List[str],
    relevant: Union[List[str], Set[str]],
    k: int,
) -> float:
    """Calculate Recall@K: proportion of distinct relevant items retrieved in top-k.

    Guarantees:
    - Never exceeds 1.0 even if duplicate chunks are passed in retrieved.
    - Handles queries with fewer than k retrieved results.
    - Returns 0.0 if k <= 0 or relevant set is empty.

    Args:
        retrieved: Ordered list of retrieved item identifiers.
        relevant: Set or list of known relevant item identifiers.
        k: Cutoff rank.

    Returns:
        Recall score in [0.0, 1.0].
    """
    if k <= 0:
        return 0.0

    rel_set = {r for r in relevant if r}
    if not rel_set:
        return 0.0

    deduped = deduplicate_preserve_order(retrieved)[:k]
    hits = len(set(deduped) & rel_set)
    return hits / len(rel_set)


def precision_at_k(
    retrieved: List[str],
    relevant: Union[List[str], Set[str]],
    k: int,
) -> float:
    """Calculate Precision@K: proportion of top-k retrieved slots occupied by distinct relevant items.

    Args:
        retrieved: Ordered list of retrieved item identifiers.
        relevant: Set or list of known relevant item identifiers.
        k: Cutoff rank.

    Returns:
        Precision score in [0.0, 1.0].
    """
    if k <= 0:
        return 0.0

    rel_set = {r for r in relevant if r}
    if not rel_set:
        return 0.0

    deduped = deduplicate_preserve_order(retrieved)[:k]
    hits = len(set(deduped) & rel_set)
    return hits / k


def hit_rate_at_k(
    retrieved: List[str],
    relevant: Union[List[str], Set[str]],
    k: int,
) -> float:
    """Calculate Hit Rate@K: 1.0 if at least one distinct relevant item is in top-k, else 0.0.

    Args:
        retrieved: Ordered list of retrieved item identifiers.
        relevant: Set or list of known relevant item identifiers.
        k: Cutoff rank.

    Returns:
        1.0 for a hit, 0.0 otherwise.
    """
    if k <= 0:
        return 0.0

    rel_set = {r for r in relevant if r}
    if not rel_set:
        return 0.0

    deduped = deduplicate_preserve_order(retrieved)[:k]
    for item in deduped:
        if item in rel_set:
            return 1.0
    return 0.0


def reciprocal_rank(
    retrieved: List[str],
    relevant: Union[List[str], Set[str]],
    max_k: Optional[int] = None,
) -> float:
    """Calculate Reciprocal Rank (RR): 1 / (rank of first relevant item).

    Args:
        retrieved: Ordered list of retrieved item identifiers.
        relevant: Set or list of known relevant item identifiers.
        max_k: Optional cutoff beyond which rank is ignored.

    Returns:
        Reciprocal rank score in [0.0, 1.0]. Returns 0.0 if no relevant items found.
    """
    rel_set = {r for r in relevant if r}
    if not rel_set:
        return 0.0

    deduped = deduplicate_preserve_order(retrieved)
    cutoff = max_k if max_k is not None else len(deduped)
    for rank_idx, item in enumerate(deduped[:cutoff], start=1):
        if item in rel_set:
            return 1.0 / rank_idx
    return 0.0


def ndcg_at_k(
    retrieved: List[str],
    relevant: Union[List[str], Set[str]],
    k: int,
) -> float:
    """Calculate Normalized Discounted Cumulative Gain (nDCG@K) under binary relevance.

    Formula:
        DCG@K = sum_{i=1}^k [ rel_i / log2(i + 1) ]
        IDCG@K = sum_{i=1}^{min(k, |relevant|)} [ 1 / log2(i + 1) ]
        nDCG@K = DCG@K / IDCG@K

    Args:
        retrieved: Ordered list of retrieved item identifiers.
        relevant: Set or list of known relevant item identifiers.
        k: Cutoff rank.

    Returns:
        nDCG score in [0.0, 1.0].
    """
    if k <= 0:
        return 0.0

    rel_set = {r for r in relevant if r}
    if not rel_set:
        return 0.0

    deduped = deduplicate_preserve_order(retrieved)[:k]

    # 1. Compute DCG@K
    dcg = 0.0
    for i, item in enumerate(deduped, start=1):
        if item in rel_set:
            dcg += 1.0 / math.log2(i + 1)

    # 2. Compute Ideal DCG@K (IDCG)
    ideal_hits = min(k, len(rel_set))
    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg


def evaluate_retrieval_ranking(
    retrieved_identifiers: List[str],
    relevant_identifiers: Union[List[str], Set[str]],
    k_list: Tuple[int, ...] = (1, 3, 5),
) -> Dict[str, float]:
    """Compute comprehensive IR metrics for a single query.

    Args:
        retrieved_identifiers: Ordered list of chunk or doc IDs retrieved by the system.
        relevant_identifiers: Set of ground-truth relevant chunk or doc IDs.
        k_list: Tuple of cutoff ranks (e.g., (1, 3, 5)).

    Returns:
        Dictionary of computed metrics (Recall@K, Precision@K, HitRate@K, nDCG@K, MRR).
    """
    results: Dict[str, float] = {
        "mrr": reciprocal_rank(retrieved_identifiers, relevant_identifiers),
    }
    for k in k_list:
        results[f"recall@{k}"] = recall_at_k(retrieved_identifiers, relevant_identifiers, k)
        results[f"precision@{k}"] = precision_at_k(retrieved_identifiers, relevant_identifiers, k)
        results[f"hit_rate@{k}"] = hit_rate_at_k(retrieved_identifiers, relevant_identifiers, k)
        results[f"ndcg@{k}"] = ndcg_at_k(retrieved_identifiers, relevant_identifiers, k)

    return results


# ==============================================================================
# 2. Generation & Correctness Metrics
# ==============================================================================

def normalize_text_for_eval(text: str) -> str:
    """Normalize text by lowercasing, removing punctuation and collapsing whitespace."""
    lower = text.lower()
    no_punct = re.sub(r"[^\w\s]", " ", lower)
    return " ".join(no_punct.split())


def token_overlap_f1(predicted: str, reference: str) -> Dict[str, float]:
    """Compute token-level Precision, Recall, and F1 between predicted and reference text.

    NOTE: This is an automated lexical overlap heuristic. High token overlap
    correlates with key-fact retention, but does NOT guarantee semantic truth.

    Args:
        predicted: Generated answer from LLM.
        reference: Ground-truth reference answer.

    Returns:
        Dict with 'precision', 'recall', and 'f1'.
    """
    pred_tokens = normalize_text_for_eval(predicted).split()
    ref_tokens = normalize_text_for_eval(reference).split()

    if not pred_tokens and not ref_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    ref_counts: Dict[str, int] = {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1

    shared_tokens = 0
    for t in pred_tokens:
        if ref_counts.get(t, 0) > 0:
            shared_tokens += 1
            ref_counts[t] -= 1

    precision = shared_tokens / len(pred_tokens) if pred_tokens else 0.0
    recall = shared_tokens / len(ref_tokens) if ref_tokens else 0.0

    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = (2.0 * precision * recall) / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def exact_match(predicted: str, reference: str) -> float:
    """Return 1.0 if normalized predicted text exactly equals reference text, else 0.0."""
    return 1.0 if normalize_text_for_eval(predicted) == normalize_text_for_eval(reference) else 0.0


def evaluate_citation_validity(
    citations: List[Dict[str, Any]],
    validation_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate citation correctness and precision against retrieved context.

    Args:
        citations: List of extracted citation dictionaries.
        validation_info: Grounding validation output from validate_citations().

    Returns:
        Dict of citation metrics (total, valid, invalid, precision, status).
    """
    total = len(citations)
    valid_citations = []
    invalid_citations = []
    status = "unvalidated"

    if validation_info:
        valid_citations = validation_info.get("valid_citations", [])
        invalid_citations = validation_info.get("invalid_citations", [])
        status = validation_info.get("status", "unknown")
        total_validated = len(valid_citations) + len(invalid_citations)
        precision = len(valid_citations) / total_validated if total_validated > 0 else 1.0
    else:
        precision = 1.0 if total > 0 else 1.0

    return {
        "total_citations": total,
        "valid_count": len(valid_citations),
        "invalid_count": len(invalid_citations),
        "citation_precision": round(precision, 4),
        "grounding_status": status,
    }


def is_valid_fallback_response(
    answer_text: str,
    fallback_message: str,
) -> bool:
    """Verify if the generated answer properly signals insufficient evidence.

    Does NOT misclassify a full grounded answer (containing inline `[file, p.X]` citations
    and substantive prose) that ends with a polite scope-closure note ("Note: I couldn't
    find information on other...") as an abstention.
    """
    clean_ans = normalize_text_for_eval(answer_text)
    clean_fb = normalize_text_for_eval(fallback_message)

    if clean_ans == clean_fb or clean_ans.startswith(clean_fb):
        return True

    has_inline_citations = bool(re.search(r"\[[^\]]+?\.[a-zA-Z0-9]+,\s*p\.?\s*\d+\]", answer_text))
    if has_inline_citations and len(clean_ans.split()) > len(clean_fb.split()) + 12:
        return False

    if clean_fb in clean_ans:
        return True
    fallback_cues = (
        "cannot find sufficient evidence",
        "insufficient evidence",
        "couldn t find any information",
        "could not find any information",
        "couldn t find information",
        "could not find information",
    )
    return any(cue in clean_ans for cue in fallback_cues)

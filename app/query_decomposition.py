"""Lightweight local query decomposition and multi-subquery evidence merging.

Detects multi-hop, multi-facet, and comparative queries using deterministic
heuristics, decomposes them into 2-3 self-contained search subqueries via the
local Ollama model, and merges/deduplicates retrieved chunks while tracking
per-facet evidence availability.
"""

import re
from typing import Any, Dict, List, Optional, Tuple, Union

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.config import settings, validate_ollama_url
from app.utils import setup_logger

logger = setup_logger("QueryDecomposition")

# Heuristic patterns that signal a multi-hop, multi-facet, or comparative query
_MULTI_FACET_CONJUNCTION_RE = re.compile(
    r"(?i)(?:,\s*and\s+(?:what|which|who|when|where|how|within)\b"
    r"|\?\s+(?:and\s+)?(?:what|which|who|when|where|how|within)\b"
    r"|;\s*(?:what|which|who|when|where|how|within)\b"
    r"|\band\s+(?:what|which|who|when|where|how\s+(?:many|much|long|often)|within\s+how\s+many)\b"
    r"|\bas\s+well\s+as\b)"
)
_COMPARISON_RE = re.compile(
    r"(?i)\b(?:compare|comparison|versus|vs\.?|difference\s+between|compared\s+to|across\s+(?:all|us|emea|apac|regions|plans|years))\b"
)
_MULTI_DOC_REF_RE = re.compile(r"(?i)\b(?:Ref\s+DOC-\d+-P\d+|Section\s+\d+(?:\.\d+)?)\b")
_BRIDGE_REFERENT_RE = re.compile(
    r"(?i)\bthat\s+(?:same\s+)?(?:controller|cluster|gateway(?:\s+group)?|policy|code|profile|vendor|program|office|campus|role)\b"
)

DECOMPOSE_SYSTEM_PROMPT = """You are a precise search query decomposer for a document retrieval system.
Given a complex, multi-part, or comparative user question, split it into 2 or 3 short, self-contained search subqueries so each required fact can be retrieved independently.

Rules:
1. Output 2 or 3 subqueries, one per line.
2. Each subquery MUST be self-contained (repeat the key entity, policy name, year, region, or Ref DOC code from the Question).
3. NEVER invent, guess, or substitute placeholder names (such as "Gateway Group A", "Group B", "System X"), organizations, document names, numbers, dates, or codes that do NOT appear verbatim in the Question.
4. For comparisons across regions/years/plans explicitly named in the Question (e.g., US, EMEA, APAC or 2024 vs 2026), emit one subquery per named region/year/plan.
5. For bridge questions where an intermediate entity is unknown (e.g., "Which X does Y use, and what Z does that X have?"), emit one subquery for Y->X and one subquery for the target attribute Z without inventing a name for X.
6. Do NOT answer the question. Do NOT number or bullet the lines. Do NOT add explanations.
7. If the question is already a single simple lookup, output it unchanged on a single line."""

DECOMPOSE_USER_PROMPT = """Question: {question}

Search Subqueries:"""


def needs_decomposition(query: str) -> bool:
    """Return True when the query exhibits multi-hop, multi-facet, or comparative structure."""
    if not query or len(query.strip()) < 15:
        return False
    q = query.strip()

    # Multiple question marks
    if q.count("?") >= 2:
        return True
    # Multiple document/section references (e.g., Ref DOC-40-P06 ... Ref DOC-45-P14)
    if len(_MULTI_DOC_REF_RE.findall(q)) >= 2:
        return True
    # Explicit comparison or multi-region/multi-year phrasing
    if _COMPARISON_RE.search(q):
        return True
    # Compound multi-question conjunctions
    if _MULTI_FACET_CONJUNCTION_RE.search(q):
        return True
    # Bridge referent inside a compound sentence
    if _BRIDGE_REFERENT_RE.search(q) and (" and " in q.lower() or ";" in q):
        return True
    return False


def get_decomposer_llm() -> ChatOllama:
    """Instantiate a ChatOllama client aligned with the active model and context window."""
    safe_base_url = validate_ollama_url(
        settings.OLLAMA_BASE_URL,
        allow_remote=settings.ALLOW_REMOTE_OLLAMA,
    )
    return ChatOllama(
        model=settings.LLM_MODEL,
        base_url=safe_base_url,
        temperature=0.0,
        num_ctx=settings.OLLAMA_NUM_CTX,
        num_predict=160,
        sync_client_kwargs={"timeout": settings.DECOMPOSITION_TIMEOUT_SECONDS},
    )


def parse_subqueries(raw_text: str, original_query: str, max_subqueries: int = 3) -> List[str]:
    """Parse and sanitize LLM-generated subqueries, falling back to [original_query]."""
    if not raw_text or not raw_text.strip():
        return [original_query]

    lines: List[str] = []
    seen = set()
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip leading numbering, bullets, or quotes
        line = re.sub(r"^(?:\d+[.)]\s*|[-*•]\s*)", "", line).strip()
        line = re.sub(r"^(?:subquery\s*\d*\s*:\s*|query\s*\d*\s*:\s*)", "", line, flags=re.IGNORECASE).strip()
        if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
            line = line[1:-1].strip()
        if len(line) < 6 or len(line) > 280:
            continue
        norm = line.lower()
        if norm not in seen:
            seen.add(norm)
            lines.append(line)
        if len(lines) >= max_subqueries:
            break

    return lines if lines else [original_query]


_QUESTION_LEAD_CAPS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "within", "under", "in", "for", "from", "compare", "comparison", "versus",
    "between", "across", "during", "after", "before", "if", "are", "is", "do",
    "does", "did", "can", "could", "should", "would", "will", "the", "an",
    "and", "or", "of", "to", "on", "at", "by", "with", "both", "all",
}


def validate_subqueries(
    original_query: str,
    subqueries: List[str],
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Validate decomposed subqueries against the original query to reject fabricated entities or numbers.

    Returns:
        (valid_subqueries, rejected_details)
    """
    orig_lower = original_query.lower()
    orig_nums = set(re.findall(r"\d+", original_query))
    orig_words = set(re.findall(r"[a-z0-9]+", orig_lower))
    orig_codes = {m.lower() for m in re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", original_query)}

    valid: List[str] = []
    rejected: List[Dict[str, str]] = []

    for sq in subqueries:
        sq_nums = set(re.findall(r"\d+", sq))
        extra_nums = sq_nums - orig_nums
        if extra_nums:
            rejected.append({"subquery": sq, "reason": f"Fabricated/altered number(s): {sorted(extra_nums)}"})
            continue

        # Reject fabricated hyphenated codes not in original query
        sq_codes = {m.lower() for m in re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", sq)}
        extra_codes = {c for c in sq_codes if c not in orig_codes and c not in orig_lower}
        if extra_codes:
            rejected.append({"subquery": sq, "reason": f"Fabricated identifier(s): {sorted(extra_codes)}"})
            continue

        # Reject fabricated capitalized entities, acronyms, or single-letter designators (e.g. 'Gateway Group A')
        cap_tokens = re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", sq)
        fabricated_caps = []
        for tok in cap_tokens:
            tl = tok.lower()
            if tl in _QUESTION_LEAD_CAPS:
                continue
            if tl not in orig_words:
                fabricated_caps.append(tok)
        if fabricated_caps:
            rejected.append({"subquery": sq, "reason": f"Fabricated capitalized entity/token(s): {fabricated_caps}"})
            continue

        # Reject quoted spans not present in original query
        quoted = re.findall(r'["\']([^"\']{2,80})["\']', sq)
        if any(q_span.lower() not in orig_lower for q_span in quoted):
            rejected.append({"subquery": sq, "reason": "Fabricated quoted placeholder"})
            continue

        valid.append(sq)

    return valid, rejected


def decompose_query(query: str, max_subqueries: Optional[int] = None) -> Dict[str, Any]:
    """Decompose a complex query into subqueries if enabled and warranted by complexity heuristics.

    Returns:
        Dict with keys:
        - 'original_query': str
        - 'decomposed': bool
        - 'subqueries': List[str]
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return {"original_query": query, "decomposed": False, "subqueries": [query]}

    if not settings.ENABLE_QUERY_DECOMPOSITION or not needs_decomposition(clean_q):
        return {"original_query": clean_q, "decomposed": False, "subqueries": [clean_q]}

    cap = max_subqueries if max_subqueries is not None else settings.DECOMPOSITION_MAX_SUBQUERIES
    prompt = ChatPromptTemplate.from_messages([
        ("system", DECOMPOSE_SYSTEM_PROMPT),
        ("human", DECOMPOSE_USER_PROMPT),
    ])
    chain = prompt | get_decomposer_llm()

    try:
        response = chain.invoke({"question": clean_q})
        raw_out = response.content if hasattr(response, "content") else str(response)
        raw_subqueries = parse_subqueries(raw_out, clean_q, max_subqueries=cap)
        valid_subqueries, rejected_subqueries = validate_subqueries(clean_q, raw_subqueries)
        if rejected_subqueries:
            logger.warning("Rejected %d hallucinated/invalid subquery(ies): %s", len(rejected_subqueries), rejected_subqueries)
        decomposed = len(valid_subqueries) >= 2
        if decomposed:
            logger.info("Decomposed query into %d validated subqueries: %s", len(valid_subqueries), valid_subqueries)
        return {
            "original_query": clean_q,
            "decomposed": decomposed,
            "subqueries": valid_subqueries if decomposed else [clean_q],
            "rejected_subqueries": rejected_subqueries,
        }
    except Exception as exc:
        logger.warning("Query decomposition failed or timed out: %s. Using original query.", exc)
        return {"original_query": clean_q, "decomposed": False, "subqueries": [clean_q], "rejected_subqueries": []}


def _chunk_dedup_key(doc: Document) -> Tuple[str, Any, str]:
    """Build a stable deduplication key preserving source and page metadata."""
    chunk_id = str(doc.metadata.get("chunk_id") or "").strip()
    if chunk_id:
        return ("id", chunk_id, "")
    return (
        str(doc.metadata.get("source") or "unknown"),
        doc.metadata.get("page", 1),
        doc.page_content[:120],
    )


def merge_subquery_results(
    per_subquery_results: List[List[Tuple[Document, float]]],
    final_top_k: int,
) -> List[Tuple[Document, float]]:
    """Merge and deduplicate chunks across subqueries using round-robin diversification.

    Ensures each subquery with relevant hits contributes its top evidence before
    secondary chunks from a single subquery fill remaining slots.
    """
    if not per_subquery_results:
        return []

    best_by_key: Dict[Tuple[str, Any, str], Tuple[Document, float]] = {}
    ordered_keys: List[Tuple[str, Any, str]] = []
    seen = set()

    max_len = max((len(lst) for lst in per_subquery_results), default=0)
    for rank in range(max_len):
        for sq_list in per_subquery_results:
            if rank >= len(sq_list):
                continue
            doc, score = sq_list[rank]
            key = _chunk_dedup_key(doc)
            if key not in seen:
                seen.add(key)
                ordered_keys.append(key)
                best_by_key[key] = (doc, float(score))
            else:
                # Keep the higher score if seen again
                prev_doc, prev_score = best_by_key[key]
                if float(score) > prev_score:
                    best_by_key[key] = (prev_doc, float(score))

    merged = [best_by_key[k] for k in ordered_keys[:final_top_k]]
    return merged

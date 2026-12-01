"""CLI interface for grounded RAG Q&A with token streaming, citation display, and document filtering.

Demonstrates Phase 4 retrieval + generation, relevance threshold gating,
document filtering, inline citations, and fallback behavior without needing the web UI.
"""

import argparse
import sys
from typing import Any, Dict, List, Optional, Union
from app.config import settings
from app.conversation import rewrite_query_for_retrieval
from app.generation import FALLBACK_MESSAGE, stream_answer
from app.retrieval import retrieve_chunks


def run_query(
    query: str,
    top_k: int,
    max_distance: float,
    doc_filter: Optional[Union[str, List[str]]] = None,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    retrieval_mode: Optional[str] = None,
    enable_reranking: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Execute a single query with streaming output, optional query rewriting, and detailed citation reporting."""
    active_mode = (retrieval_mode or settings.RETRIEVAL_MODE).strip().lower()
    active_rerank = enable_reranking if enable_reranking is not None else settings.ENABLE_RERANKING

    print("\n" + "=" * 70)
    print(f"QUESTION: \"{query}\"")
    if doc_filter:
        print(f"DOCUMENT FILTER: {doc_filter}")
    print("=" * 70)

    # 1. Conversational query rewriting if prior turns exist
    search_query = query
    if chat_history:
        search_query = rewrite_query_for_retrieval(query, chat_history=chat_history)
        if search_query.strip().lower() != query.strip().lower():
            print(f"Conversational Context Resolved: \"{query}\" -> \"{search_query}\"")

    # 2. Retrieve once using standalone search query and report accurate score semantics
    filter_label = f"filter={doc_filter}" if doc_filter else "unrestricted"
    print(
        f"Retrieving from index (mode={active_mode}, rerank={active_rerank}, "
        f"top-k={top_k}, cutoff={max_distance:.4f}, {filter_label})..."
    )
    retrieved_chunks = retrieve_chunks(
        search_query,
        top_k=top_k,
        doc_filter=doc_filter,
        retrieval_mode=active_mode,
        enable_reranking=active_rerank,
    )
    if not retrieved_chunks:
        print("Status: No chunks matched the query and document filter.")
    else:
        best_score = retrieved_chunks[0][1]
        if active_mode == "dense" and not active_rerank:
            if best_score > max_distance:
                print(f"Best chunk distance: {best_score:.4f} > {max_distance:.4f} [RELEVANCE GATE: EXCEEDED]")
                print("Action: Skipping Ollama LLM inference to prevent hallucination.\n")
            else:
                print(f"Best chunk distance: {best_score:.4f} <= {max_distance:.4f} [RELEVANCE GATE: PASSED]")
                print(f"Action: Streaming grounded answer from Ollama ({settings.LLM_MODEL})...\n")
        else:
            score_label = "Cross-Encoder logit" if active_rerank else ("BM25 score" if active_mode == "keyword" else "RRF score")
            print(f"Top {score_label}: {best_score:.4f} (candidates={len(retrieved_chunks)})")
            print(f"Action: Streaming grounded answer from Ollama ({settings.LLM_MODEL})...\n")

    print("ANSWER:")
    print("-" * 70)

    complete_info = None
    for event in stream_answer(
        search_query,
        chunks=retrieved_chunks,
        top_k=top_k,
        max_distance=max_distance,
        doc_filter=doc_filter,
        retrieval_mode=active_mode,
        enable_reranking=active_rerank,
    ):
        if event["type"] == "token":
            sys.stdout.write(event["content"])
            sys.stdout.flush()
        elif event["type"] == "complete":
            complete_info = event

    print("\n" + "-" * 70)

    # 3. Display Grounding Validation & Citations Block
    validation = complete_info.get("validation", {}) if complete_info else {}
    val_status = validation.get("status")
    validated_ans = complete_info.get("answer", "") if complete_info else ""
    raw_ans = complete_info.get("raw_streamed_answer", "") if complete_info else ""

    if not validation.get("is_grounded", True) and validated_ans != raw_ans and validated_ans:
        print(f"\n[CORRECTED ANSWER (Safe Fallback Applied)]:\n{validated_ans}\n")

    if val_status == "verified":
        print("\nGROUNDING: [VERIFIED] All citations and factual claims confirmed against retrieved document chunks.")
    elif val_status == "partially_supported":
        print("\nGROUNDING: [WARNING] Partial grounding detected. Some claims are not supported by the cited chunks:")
        for uc in validation.get("unsupported_claims", []):
            print(f"  - Claim: \"{uc['claim']}\" -> {uc['reason']}")
    elif val_status == "unsupported_claims":
        print("\nGROUNDING: [REJECTED] Factual assertions unsupported by cited chunk evidence. Reverted to safe fallback.")
        for uc in validation.get("unsupported_claims", []):
            print(f"  - Claim: \"{uc['claim']}\" -> {uc['reason']}")
    elif val_status == "mixed_citations":
        print("\nGROUNDING: [WARNING] Partial grounding detected. Some citations could not be verified:")
        for inv in validation.get("invalid_citations", []):
            print(f"  - {inv['raw']}: {inv['message']}")
    elif val_status == "invalid_citations":
        print("\nGROUNDING: [REJECTED] Hallucinated/unsupported citations detected. Reverted to safe fallback.")
        for inv in validation.get("invalid_citations", []):
            print(f"  - {inv['raw']}: {inv['message']}")
    elif val_status == "missing_citations":
        print("\nGROUNDING: [NOTICE] Response generated without inline citations.")

    if validation.get("limitations"):
        print(f"\nLIMITATIONS: {validation['limitations']}")

    citations = complete_info.get("citations", []) if complete_info else []
    if citations:
        print(f"\nCITATIONS & SOURCE SNIPPETS ({len(citations)} chunk(s) referenced):")
        for item in citations:
            print(f"\n  [{item['rank']}] File: {item['source']} (Page {item['page']}) | Distance: {item['distance']} | Ref: {item['chunk_id']}")
            snippet_lines = item['snippet'].splitlines()
            preview = "\n      ".join(snippet_lines[:4])
            if len(snippet_lines) > 4:
                preview += f"\n      ... (+{len(snippet_lines) - 4} more lines)"
            print(f"      Snippet:\n      {preview}")
    else:
        print("\nCITATIONS: None (No document context was deemed sufficiently relevant).")

    print("=" * 70 + "\n")
    return complete_info


def interactive_chat_loop(
    top_k: int,
    max_distance: float,
    doc_filter: Optional[Union[str, List[str]]] = None,
    retrieval_mode: Optional[str] = None,
    enable_reranking: Optional[bool] = None,
) -> None:
    """Run an interactive conversational multi-turn loop."""
    active_mode = (retrieval_mode or settings.RETRIEVAL_MODE).strip().lower()
    print("\n" + "=" * 70)
    print("  RAG CHATBOT: INTERACTIVE CLI Q&A (Conversational Multi-Turn)")
    print(f"  Model: {settings.LLM_MODEL} | Mode: {active_mode} | Cutoff: {max_distance:.2f}")
    if doc_filter:
        print(f"  Document Filter: {doc_filter}")
    print("  Type 'exit', 'quit', or 'q' to end session.")
    print("=" * 70)

    chat_history: List[Dict[str, str]] = []
    while True:
        try:
            query = input("\nAsk a question > ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            result = run_query(
                query,
                top_k=top_k,
                max_distance=max_distance,
                doc_filter=doc_filter,
                chat_history=chat_history,
                retrieval_mode=active_mode,
                enable_reranking=enable_reranking,
            )
            if result:
                answer = result.get("answer", "")
                chat_history.append({"role": "user", "content": query})
                chat_history.append({"role": "assistant", "content": answer})
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


def main() -> None:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Grounded RAG Q&A with citations, relevance gating, and document filtering."
    )
    parser.add_argument(
        "query",
        nargs="?",
        type=str,
        default=None,
        help="Question to ask (if omitted, launches interactive chat mode).",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=settings.RETRIEVAL_TOP_K,
        help=f"Number of chunks to retrieve (default: {settings.RETRIEVAL_TOP_K}).",
    )
    parser.add_argument(
        "--max-distance",
        "-m",
        type=float,
        default=settings.RELEVANCE_MAX_DISTANCE,
        help=f"Relevance cutoff distance (default: {settings.RELEVANCE_MAX_DISTANCE}).",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "keyword"],
        default=settings.RETRIEVAL_MODE,
        help=f"Retrieval mode (default: {settings.RETRIEVAL_MODE}).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        default=None,
        help="Enable CPU cross-encoder reranking over retrieved candidates.",
    )
    parser.add_argument(
        "--doc",
        "-d",
        action="append",
        dest="doc_filter",
        default=[],
        help="Filter search to specific document filename(s). Can be specified multiple times.",
    )

    args = parser.parse_args()
    doc_filter = args.doc_filter if args.doc_filter else None

    if args.query:
        run_query(
            args.query,
            top_k=args.top_k,
            max_distance=args.max_distance,
            doc_filter=doc_filter,
            retrieval_mode=args.mode,
            enable_reranking=args.rerank,
        )
    else:
        interactive_chat_loop(
            top_k=args.top_k,
            max_distance=args.max_distance,
            doc_filter=doc_filter,
            retrieval_mode=args.mode,
            enable_reranking=args.rerank,
        )


if __name__ == "__main__":
    main()

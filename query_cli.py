"""CLI tool to ingest PDFs, inspect ChromaDB storage, and query the vector store.

Allows testing the ingestion pipeline, reviewing chunk metadata, and testing
vector similarity retrieval without running the LLM or web UI.
"""

import argparse
from pathlib import Path
from app.config import settings
from app.ingestion import (
    delete_document,
    ingest_pdf,
    list_indexed_documents,
)
from app.retrieval import retrieve_chunks
from app.utils import setup_logger

logger = setup_logger("QueryCLI")


def display_results(query: str, results: list, retrieval_mode: str = "hybrid") -> None:
    """Pretty-print retrieved chunks with metadata, scores, and full untruncated text."""
    score_header = {
        "dense": f"Cosine Distance Score (lower = closer | cutoff: {settings.RELEVANCE_MAX_DISTANCE})",
        "keyword": "BM25 Keyword Score (higher = closer)",
        "hybrid": "Hybrid RRF Score (higher = closer)",
    }.get(retrieval_mode, "Retrieval Score")

    print("\n" + "=" * 70)
    print(f"QUERY: \"{query}\" (mode={retrieval_mode})")
    print(f"TOP-{len(results)} RETRIEVED CHUNKS:")
    print("=" * 70)

    if not results:
        print("No matching chunks found in the database.")
        print("=" * 70 + "\n")
        return

    for rank, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        chunk_id = doc.metadata.get("chunk_id", "N/A")
        content = doc.page_content.strip()

        print(f"\n[Result #{rank}]  Source: {source} | Page: {page} | Chunk ID: {chunk_id}")
        print(f"{score_header}: {score:.4f}")
        print(f"--- Full Chunk Content ({len(content)} characters, {len(content.splitlines())} lines) ---")
        # Print every line in full - never truncate
        for line in content.splitlines():
            print(f"  {line}")
        print("-" * 70)

    print("=" * 70 + "\n")


def interactive_query_loop(top_k: int, retrieval_mode: str = "hybrid") -> None:
    """Run an interactive REPL loop to test committed chunk retrieval."""
    print(f"\nEntering interactive retrieval mode (mode={retrieval_mode}; type 'exit' or 'q' to quit).\n")
    while True:
        try:
            query = input("Ask a question > ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit", "q"}:
                print("Exiting.")
                break

            results = retrieve_chunks(query, top_k=top_k, retrieval_mode=retrieval_mode)
            display_results(query, results, retrieval_mode=retrieval_mode)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break


def main() -> None:
    """Parse arguments and handle CLI commands."""
    parser = argparse.ArgumentParser(
        description="RAG Vector Store CLI: Ingest PDFs and query ChromaDB chunks."
    )
    parser.add_argument(
        "--ingest",
        "-i",
        type=str,
        help="Path to a PDF file to ingest into ChromaDB.",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force reindexing even if file hash is already indexed.",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        help="Query string to search in the vector store.",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=settings.RETRIEVAL_TOP_K,
        help=f"Number of chunks to retrieve (default: {settings.RETRIEVAL_TOP_K}).",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "keyword"],
        default=settings.RETRIEVAL_MODE,
        help=f"Retrieval mode (default: {settings.RETRIEVAL_MODE}).",
    )
    parser.add_argument(
        "--list",
        "-l",
        action="store_true",
        help="List all documents currently indexed in ChromaDB (no embedding model loaded).",
    )
    parser.add_argument(
        "--delete",
        "-d",
        type=str,
        help="Source filename of the document to remove from ChromaDB.",
    )
    parser.add_argument(
        "--delete-file",
        action="store_true",
        help="Also remove the physical file from data/ directory upon deletion.",
    )

    args = parser.parse_args()

    # 1. Handle document listing (lazy: no embeddings loaded)
    if args.list:
        docs = list_indexed_documents()
        print("\n" + "=" * 70)
        print("INDEXED DOCUMENTS IN CHROMADB")
        print("=" * 70)
        if not docs:
            print("No documents indexed yet.")
        else:
            for item in docs:
                print(f"Document : {item['source']}")
                print(f"Chunks   : {item['total_chunks']}")
                print(f"Pages    : {item['pages_indexed']} (Range: {item['page_range']})")
                print(f"SHA256   : {item['doc_hash'][:16]}...")
                print("-" * 70)
        print("=" * 70 + "\n")
        return

    # 2. Handle document deletion (lazy: no embeddings loaded)
    if args.delete:
        success = delete_document(args.delete, delete_file=args.delete_file)
        if success:
            print(f"Successfully processed deletion for '{args.delete}'.")
        else:
            print(f"Failed to delete '{args.delete}'.")
        return

    # 3. Handle document ingestion
    if args.ingest:
        target_path = Path(args.ingest)
        res = ingest_pdf(target_path, force_reindex=args.force)
        print("\n" + "=" * 70)
        print("INGESTION RESULT")
        print("=" * 70)
        print(f"Status        : {res['status']}")
        print(f"File          : {res['filename']}")
        print(f"Chunks Added  : {res.get('chunks_added', 0)}")
        if res['status'] == "skipped":
            print(f"Reason        : Already indexed. Use --force (-f) to overwrite.")
        else:
            print(f"Pages Parsed  : {res.get('pages_processed', 0)}")
            print(f"Hash          : {res.get('doc_hash', '')[:16]}...")
        print("=" * 70 + "\n")
        if not args.query:
            return

    # 4. Handle query (single or interactive via retrieve_chunks to enforce STAGING exclusion)
    if args.query:
        results = retrieve_chunks(args.query, top_k=args.top_k, retrieval_mode=args.mode)
        display_results(args.query, results, retrieval_mode=args.mode)
    elif not args.ingest and not args.list and not args.delete:
        interactive_query_loop(args.top_k, retrieval_mode=args.mode)


if __name__ == "__main__":
    main()

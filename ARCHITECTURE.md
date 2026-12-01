# System Architecture

This document describes the architecture, data flows, persistence guarantees, security layers, and module responsibilities of the Local Grounded RAG Assistant.

---

## 1. End-to-End Request & Grounding Pipeline

```mermaid
flowchart TD
    UI["Streamlit Web UI (app/main.py) / ask_cli.py"] --> RW{"Prior Chat Turns?"}
    RW -- "Yes & ENABLE_QUERY_REWRITING=true" --> QRM["rewrite_query_for_retrieval() (app/conversation.py)"]
    RW -- "No" --> QD{"ENABLE_QUERY_DECOMPOSITION=true & needs_decomposition()?"}
    QRM --> QD
    QD -- "Yes" --> DEC["decompose_query() + validate_subqueries() (app/query_decomposition.py)"]
    QD -- "No" --> RET["retrieve_chunks() (app/retrieval.py)"]
    DEC --> RET

    subgraph RetrievalEngine ["Committed-Only Retrieval"]
        RET --> DC["retrieve_dense_candidates() -> ChromaDB (BAAI/bge-small-en-v1.5 CPU)"]
        RET --> KW["retrieve_keyword_candidates() -> Okapi BM25Index (app/bm25.py)"]
        DC --> RRF["Weighted RRF (app/reranker.py)"]
        KW --> RRF
        RRF --> CE{"ENABLE_RERANKING=true?"}
        CE -- "Yes" --> CROSS["rerank_chunks() CPU CrossEncoder (or RRF fallback)"]
        CE -- "No" --> PRUNE["prune_context_chunks() (app/retrieval.py)"]
        CROSS --> PRUNE
    end

    PRUNE --> GATE{"evaluate_retrieval_relevance() (mode-aware gate)"}
    GATE -- "Out of Scope / Below Gate" --> SC["Short-Circuit Fallback (<35 ms)"]
    GATE -- "Relevant" --> FMT["format_context_for_prompt() + untrusted fences"]
    FMT --> LLM["ChatOllama (llama3.2:3b, num_ctx=4096, temp=0.0)"]
    LLM --> VAL["validate_citations() (app/citation_validator.py)"]
    VAL --> SAN["sanitize_markdown_output() (app/main.py)"]
    SAN --> OUT["Grounded Display + Citations + Diagnostics"]
```

---

## 2. Crash-Safe Document Ingestion & Version Recovery

To prevent partial indexing or lost documents if ingestion fails mid-upload or mid-embedding, [`app/ingestion.py`](app/ingestion.py) and [`app/version_registry.py`](app/version_registry.py) enforce a staged commit protocol guarded by per-document reentrant locks (`get_document_lock()`) and file-backed locking (`_get_storage_lock()`):

```mermaid
sequenceDiagram
    participant UI as Upload Handler (main.py / CLI)
    participant Lock as Document Lock + FS
    participant Reg as VersionCommitRegistry
    participant Chroma as ChromaDB (chroma_db/)

    UI->>Lock: Resolve confined path, reject symlink/reserved name, check size & %PDF-
    UI->>Lock: Single-FD O_NOFOLLOW read -> in-memory pypdf parse & page cap check
    Lock->>Chroma: Fast hash check (skip unchanged unless force_reindex=True)
    Lock->>Reg: start_staging(source, version_tag, hash, expected_chunks)
    Lock->>Chroma: Insert chunks with version_status="staging"
    alt Insertion or Verification Fails
        Lock->>Chroma: Rollback delete(new_storage_ids)
        Lock->>Reg: clear_staging(source)
        Lock-->>UI: Restore prior PDF backup; committed version stays active
    else Count & Metadata Verified
        Lock->>Chroma: Promote metadata version_status="committed"
        Lock->>Reg: COMMIT POINT -> commit_version(source, version_tag, hash, ids)
        Lock->>Chroma: Purge obsolete chunks from prior version
        Lock->>UI: invalidate_bm25_cache() & return indexed status
    end
```

### Automatic Reconciliation Scenarios (`reconcile_document_versions()`)
Called during `list_indexed_documents()` and on recovery checks:
- **Scenario 1 (Committed Entry Exists):** Any chunks whose `doc_version != active_version` (leftover staging or obsolete chunks) are purged automatically; active committed chunks stay untouched.
- **Scenario 2A (No Commit + Staging-Only Chunks):** Initial upload interrupted before commit; uncommitted staging chunks are purged and `needs_recovery` is flagged in `version_commits.json`.
- **Scenario 2B (No Commit + Mixed Prior & Staging Chunks):** Replacement upload crashed before commit; uncommitted staging chunks are purged and the intact prior version is promoted as committed.
- **Scenario 2C (No Commit + Legacy Non-Staging Chunks):** Retains the newest legacy version and cleans up stale duplicate versions.

---

## 3. Defense-in-Depth Security Boundaries

```mermaid
flowchart LR
    U["PDF Upload / Name Input"] --> F1["validate_safe_filename(): strip/reject separators, '..' , hidden, reserved Win32 names"]
    F1 --> F2["resolve_confined_path(): symlinks rejected, strict DATA_DIR parent match"]
    F2 --> F3["read_pdf_bytes_safely(): single FD O_NOFOLLOW + byte cap + '%PDF-' magic bytes"]
    F3 --> F4["extract_documents_from_pdf_bytes(): encrypted/empty rejected, MAX_PDF_PAGES cap, strip invisibles"]
    F4 --> C1["sanitize_untrusted_context_text(): strip/fold invisibles + mixed-script homoglyph directives"]
    C1 --> C2["<untrusted_document_content> passive data fencing + system/user prompt reminder"]
    C2 --> V1["validate_citations(): injection token/homoglyph detector + source/page/claim/swap/completeness check"]
    V1 --> M1["sanitize_markdown_output(): block ref links, unsafe URLs, raw HTML tags; preserve citations & code"]
```

---

## 4. Module Responsibility Map

### Core Application (`app/`)

| Module | Primary Responsibility | Key Functions / Classes |
| :--- | :--- | :--- |
| [`app/config.py`](app/config.py) | Typed `.env` configuration & network URL policy | `AppSettings`, `validate_ollama_url`, `settings` |
| [`app/utils.py`](app/utils.py) | Logging, SHA-256 hashing, text normalization, confusable inspection | `setup_logger`, `calculate_file_hash`, `clean_text`, `fold_confusables_for_security`, `detect_mixed_script_confusable_tokens` |
| [`app/version_registry.py`](app/version_registry.py) | Atomic crash-safe commit log persistence (`version_commits.json`) | `VersionCommitRegistry`, `VersionStatus`, `get_commit_registry` |
| [`app/ingestion.py`](app/ingestion.py) | Confined PDF validation, pypdf parsing, chunking, staged Chroma writes, reconciliation, deletion | `ingest_pdf`, `delete_document`, `list_indexed_documents`, `reconcile_document_versions`, `resolve_confined_path`, `validate_safe_filename` |
| [`app/bm25.py`](app/bm25.py) | Pure-Python Okapi BM25 lexical index excluding uncommitted `STAGING` chunks | `BM25Index`, `get_bm25_index`, `invalidate_bm25_cache`, `tokenize` |
| [`app/reranker.py`](app/reranker.py) | Reciprocal Rank Fusion & optional lazy CPU Cross-Encoder reranking with RRF fallback telemetry | `reciprocal_rank_fusion`, `rerank_chunks`, `get_reranker`, `get_reranker_execution_info` |
| [`app/retrieval.py`](app/retrieval.py) | Unified Dense/Keyword/Hybrid pipeline, context sanitization, tail pruning, prompt block builder, diagnostics | `retrieve_chunks`, `retrieve_chunks_with_decomposition`, `prune_context_chunks`, `evaluate_retrieval_relevance`, `format_context_for_prompt` |
| [`app/query_decomposition.py`](app/query_decomposition.py) | Complexity detection, entity/number-validated subquery decomposition, round-robin evidence merging | `needs_decomposition`, `decompose_query`, `validate_subqueries`, `merge_subquery_results` |
| [`app/conversation.py`](app/conversation.py) | Sliding-window conversational query reformulation with timeout & safe fallback | `rewrite_query_for_retrieval`, `format_chat_history`, `clean_rewritten_query`, `get_rewriter_llm` |
| [`app/generation.py`](app/generation.py) | Mode-aware distance gating, prompt construction, `ChatOllama` invoke/stream, validator hookup | `generate_answer`, `stream_answer`, `_is_distance_score`, `FALLBACK_MESSAGE` |
| [`app/citation_validator.py`](app/citation_validator.py) | Citation parser, source/page check, claim grounding, entity/value swap detector, facet completeness, compromise detection | `validate_citations`, `parse_inline_citations`, `verify_claim_grounding`, `LIMITATION_NOTICE` |
| [`app/main.py`](app/main.py) | Streamlit web UI, confined upload staging/restore, Markdown sanitizer, sidebar controls | `save_and_ingest_uploaded_file`, `sanitize_markdown_output`, `check_ollama_health`, `render_sidebar`, `render_chat_interface` |

### Root CLIs & Utilities

| Script | Purpose |
| :--- | :--- |
| [`ask_cli.py`](ask_cli.py) | Interactive or single-shot grounded streaming Q&A CLI (`hybrid`/`dense`/`keyword`, `--doc`, `--rerank`) |
| [`query_cli.py`](query_cli.py) | Document ingestion, committed-chunk search inspection, listing, and deletion CLI |
| [`check_env.py`](check_env.py) | Pre-flight verification (Python version, imports, ChromaDB, HF cache, Ollama model check) |
| [`create_sample_pdf.py`](create_sample_pdf.py) | Generates clean 2-page `sample_company_policy.pdf` and `sample_benefits_guide.pdf` in `DATA_DIR` |

### Evaluation Suite (`evaluation/`)

| File / Path | Purpose |
| :--- | :--- |
| [`evaluation/dataset.py`](evaluation/dataset.py) | `EvaluationCase`, `QueryCategory` dataclasses & dataset JSON loader/validator |
| [`evaluation/metrics.py`](evaluation/metrics.py) | IR metrics (`Recall@K`, `Precision@K`, `HitRate@K`, `nDCG@K`, `MRR`), lexical F1, citation precision |
| [`evaluation/runner.py`](evaluation/runner.py) / [`evaluation/run.py`](evaluation/run.py) | Multi-strategy retrieval + generation benchmark harness |
| [`evaluation/live_eval.py`](evaluation/live_eval.py) | Live end-to-end validation harness against Ollama (`llama3.2:3b`) & ChromaDB (`benchmark_v3.json`, `--compare-topk`) |
| [`evaluation/report.py`](evaluation/report.py) | JSON + Markdown benchmark report writer |
| [`evaluation/datasets/`](evaluation/datasets/) | Immutable benchmarks (`benchmark_v1.json`, `benchmark_v2.json`, `benchmark_v3.json`) |

---

## 5. Retrieval Score Semantics & Mode-Aware Distance Gating

Retrieval channels emit scores on incompatible numeric scales:
- **Dense (`dense`):** Chroma cosine distance (`0.0` = identical, larger = less similar). Only this scale is directly compared against `RELEVANCE_MAX_DISTANCE` (`0.9` default) via `_is_distance_score()` in [`app/generation.py`](app/generation.py) to trigger pre-LLM short-circuiting (`~28.8 ms`) and chunk filtering (`filter_by_relevance()`).
- **Keyword (`keyword`):** Okapi BM25 scores (`> 0`, unbounded upward, larger = stronger lexical match). Excluded from cosine distance short-circuiting so high-scoring matches (`e.g. 3.87 > 0.9`) are preserved cleanly.
- **Hybrid (`hybrid`):** RRF fusion scores (`<= 2 / (RRF_K + 1) ≈ 0.0328` at `RRF_K=60`, larger = higher fused rank). Not compared against cosine distance cutoffs.
- **Reranked (`ENABLE_RERANKING=true`):** Cross-Encoder logits (`~-11` to `+10`, larger = stronger match). Excluded from cosine distance gating so high-relevance positive logits (`e.g. +4.25 > 0.9`) are not mistakenly discarded.

---

## 6. ChromaDB Metadata Schema

Every chunk persisted in collection `rag_documents` (`./chroma_db/chroma.sqlite3`) stores:
- `source`: Confined single basename (e.g., `sample_company_policy.pdf`) — absolute host OS paths are explicitly excluded (`SEC-07`).
- `page`: 1-based PDF page integer.
- `total_pages`: Page count of parent PDF.
- `chunk_id`: Deterministic ID per page (`{source}_p{page}_c{chunk_idx}`).
- `doc_hash`: Full SHA-256 hex digest of verified PDF bytes.
- `file_size`: Verified byte length.
- `indexed_at`: UTC ISO-8601 timestamp.
- `doc_version`: `{hash[:8]}_{epoch_ms}` staging/commit version tag.
- `version_status`: `"staging"` or `"committed"`.
- `expected_chunks` & `chunk_index`: Completeness verification metadata.

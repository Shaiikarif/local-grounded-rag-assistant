"""Unit tests for Phase 4: Advanced Document Management, Filtering, and Storage Reliability."""

from datetime import datetime, timezone
from pathlib import Path
from create_sample_pdf import build_pdf_bytes
import pytest
from langchain_core.documents import Document

from app.citation_validator import validate_citations
from app.generation import FALLBACK_MESSAGE, generate_answer
from app.ingestion import (
    delete_document,
    format_file_size,
    ingest_pdf,
    list_indexed_documents,
    load_pdf,
    reconcile_document_versions,
)
from app.retrieval import retrieve_chunks


class AdvancedMockVectorStore:
    """Mock Chroma vector store supporting metadata filtering ($in, $eq), deletion, scoring, and failure hooks."""

    def __init__(self):
        self.records = {}  # id -> {"doc": Document, "metadata": dict}
        self.fail_on_add = False
        self.fail_on_delete = False
        self.fail_after_n_chunks = None
        self.fail_on_verify = False

    def get(self, ids=None, where=None, limit=None, include=None):
        if self.fail_on_verify and ids is not None:
            raise RuntimeError("Verification error: failed to query ChromaDB collection")
        matched_ids = []
        matched_metas = []
        for cid, item in self.records.items():
            if ids is not None and cid not in ids:
                continue
            meta = item["metadata"]
            match = True
            if where:
                for k, v in where.items():
                    if isinstance(v, dict) and "$in" in v:
                        if meta.get(k) not in v["$in"]:
                            match = False
                            break
                    elif meta.get(k) != v:
                        match = False
                        break
            if match:
                matched_ids.append(cid)
                matched_metas.append(meta)
                if limit and len(matched_ids) >= limit:
                    break
        return {"ids": matched_ids, "metadatas": matched_metas}

    def delete(self, ids=None, where=None):
        if self.fail_on_delete:
            raise RuntimeError("ChromaDB delete error: permission denied or database locked")
        if ids:
            for cid in ids:
                self.records.pop(cid, None)
        elif where:
            rec = self.get(where=where)
            for cid in rec["ids"]:
                self.records.pop(cid, None)

    def add_documents(self, documents, ids):
        if self.fail_on_add:
            raise RuntimeError("Embedding or ChromaDB insertion error: Out of memory or model crash")
        for idx, (doc, cid) in enumerate(zip(documents, ids)):
            if self.fail_after_n_chunks is not None and idx >= self.fail_after_n_chunks:
                raise RuntimeError(f"ChromaDB partial write failure after {idx} chunks")
            self.records[cid] = {"doc": doc, "metadata": dict(doc.metadata)}

    def similarity_search_with_score(self, query, k=4, filter=None):
        candidates = []
        for cid, item in self.records.items():
            meta = item["metadata"]
            if filter:
                match = True
                for fk, fv in filter.items():
                    if isinstance(fv, dict) and "$in" in fv:
                        if meta.get(fk) not in fv["$in"]:
                            match = False
                            break
                    elif meta.get(fk) != fv:
                        match = False
                        break
                if not match:
                    continue
            candidates.append((item["doc"], 0.35))
            if len(candidates) >= k:
                break
        return candidates


def test_format_file_size():
    """Verify human-readable file size conversion."""
    assert format_file_size(None) == "N/A"
    assert format_file_size(-1) == "N/A"
    assert format_file_size(500) == "500 B"
    assert format_file_size(1024) == "1.0 KB"
    assert format_file_size(1536) == "1.5 KB"
    assert format_file_size(1048576) == "1.00 MB"


def test_list_indexed_documents_metadata(tmp_path: Path, monkeypatch):
    """Verify list_indexed_documents extracts size, timestamps, hashes, and disk status."""
    mock_vs = AdvancedMockVectorStore()
    now_iso = datetime.now(timezone.utc).isoformat()

    doc1 = Document(
        page_content="Policy details page 1",
        metadata={
            "source": "hr_policy.pdf",
            "page": 1,
            "total_pages": 2,
            "doc_hash": "hash_hr_123456",
            "file_size": 2048,
            "indexed_at": now_iso,
        },
    )
    doc2 = Document(
        page_content="Policy details page 2",
        metadata={
            "source": "hr_policy.pdf",
            "page": 2,
            "total_pages": 2,
            "doc_hash": "hash_hr_123456",
            "file_size": 2048,
            "indexed_at": now_iso,
        },
    )
    mock_vs.add_documents([doc1, doc2], ["hr_p1_c0", "hr_p2_c0"])

    # Mock AppSettings.get_data_path to return tmp_path safely without violating Pydantic __setattr__
    monkeypatch.setattr("app.config.AppSettings.get_data_path", lambda self: tmp_path)

    # File not on disk yet -> status: missing_on_disk
    docs = list_indexed_documents(vector_store=mock_vs)
    assert len(docs) == 1
    d = docs[0]
    assert d["source"] == "hr_policy.pdf"
    assert d["total_chunks"] == 2
    assert d["pages_indexed"] == 2
    assert d["page_range"] == "1 - 2"
    assert d["doc_hash"] == "hash_hr_123456"
    assert d["file_size"] == 2048
    assert d["file_size_formatted"] == "2.0 KB"
    assert d["indexed_at"] == now_iso
    assert d["file_exists_on_disk"] is False
    assert d["status"] == "missing_on_disk"

    # Create dummy file on disk -> status: ready
    disk_file = tmp_path / "hr_policy.pdf"
    disk_file.write_bytes(b"dummy pdf bytes")
    docs_updated = list_indexed_documents(vector_store=mock_vs)
    assert docs_updated[0]["file_exists_on_disk"] is True
    assert docs_updated[0]["status"] == "ready"


def test_duplicate_upload_prevention(tmp_path: Path):
    """Verify that attempting to re-upload an identical PDF is skipped without duplicating chunks."""
    mock_vs = AdvancedMockVectorStore()

    pdf_path = tmp_path / "handbook.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Employee handbook policy section."], fontsize=12.0))

    # Initial ingestion
    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res1["status"] == "indexed"
    initial_chunks = len(mock_vs.records)
    assert initial_chunks > 0

    # Duplicate ingestion attempt (same file, same hash, force_reindex=False)
    res2 = ingest_pdf(pdf_path, force_reindex=False, vector_store=mock_vs)
    assert res2["status"] == "skipped"
    assert res2["reason"] == "already_indexed"
    assert res2["chunks_added"] == 0
    # Store size must remain identical
    assert len(mock_vs.records) == initial_chunks


def test_modified_document_synchronization(tmp_path: Path):
    """Verify modifying a PDF updates chunks, purges outdated chunks, and leaves other documents intact."""
    mock_vs = AdvancedMockVectorStore()

    # Ingest Doc A (unrelated)
    path_a = tmp_path / "doc_a.pdf"
    path_a.write_bytes(build_pdf_bytes(["Unrelated document A contents."]))
    ingest_pdf(path_a, vector_store=mock_vs)
    a_chunk_ids = {cid for cid in mock_vs.records if "doc_a.pdf" in cid}

    # Ingest Doc B v1
    path_b = tmp_path / "doc_b.pdf"
    path_b.write_bytes(build_pdf_bytes(["Version 1 initial contents."]))
    res_b1 = ingest_pdf(path_b, vector_store=mock_vs)
    assert res_b1["status"] == "indexed"

    # Modify Doc B (v2)
    path_b.write_bytes(build_pdf_bytes(["Version 2 completely revised and expanded text."]))
    res_b2 = ingest_pdf(path_b, vector_store=mock_vs)
    assert res_b2["status"] == "indexed"
    assert res_b2["is_update"] is True
    assert res_b2["doc_hash"] != res_b1["doc_hash"]

    # Verify Doc A chunks were untouched
    current_a_ids = {cid for cid in mock_vs.records if "doc_a.pdf" in cid}
    assert current_a_ids == a_chunk_ids

    # Verify Doc B chunks now have new hash
    b_records = [item for cid, item in mock_vs.records.items() if "doc_b.pdf" in cid]
    assert len(b_records) > 0
    assert all(r["metadata"]["doc_hash"] == res_b2["doc_hash"] for r in b_records)


def test_selective_document_deletion(tmp_path: Path):
    """Verify deleting a specific document purges only its chunks and leaves other documents untouched."""
    mock_vs = AdvancedMockVectorStore()

    mock_vs.records["alpha_p1_c0"] = {"metadata": {"source": "alpha.pdf", "page": 1}}
    mock_vs.records["beta_p1_c0"] = {"metadata": {"source": "beta.pdf", "page": 1}}
    mock_vs.records["beta_p1_c1"] = {"metadata": {"source": "beta.pdf", "page": 1}}
    mock_vs.records["gamma_p1_c0"] = {"metadata": {"source": "gamma.pdf", "page": 1}}

    success = delete_document("beta.pdf", delete_file=False, vector_store=mock_vs)
    assert success is True
    assert "beta_p1_c0" not in mock_vs.records
    assert "beta_p1_c1" not in mock_vs.records
    assert "alpha_p1_c0" in mock_vs.records
    assert "gamma_p1_c0" in mock_vs.records


def test_document_specific_retrieval():
    """Verify document-level filtering restricts retrieval to the chosen document."""
    mock_vs = AdvancedMockVectorStore()

    doc_a = Document(page_content="Content from Alpha", metadata={"source": "alpha.pdf", "page": 1})
    doc_b = Document(page_content="Content from Beta", metadata={"source": "beta.pdf", "page": 1})
    mock_vs.add_documents([doc_a, doc_b], ["alpha_1", "beta_1"])

    # Query with filter on alpha.pdf
    results_alpha = retrieve_chunks("query", doc_filter="alpha.pdf", vector_store=mock_vs)
    assert len(results_alpha) == 1
    assert results_alpha[0][0].metadata["source"] == "alpha.pdf"

    # Query with filter on beta.pdf
    results_beta = retrieve_chunks("query", doc_filter=["beta.pdf"], vector_store=mock_vs)
    assert len(results_beta) == 1
    assert results_beta[0][0].metadata["source"] == "beta.pdf"


def test_multiple_document_retrieval():
    """Verify multi-document filtering retrieves chunks matching any document in the filter list."""
    mock_vs = AdvancedMockVectorStore()

    doc_a = Document(page_content="Content A", metadata={"source": "doc_a.pdf", "page": 1})
    doc_b = Document(page_content="Content B", metadata={"source": "doc_b.pdf", "page": 1})
    doc_c = Document(page_content="Content C", metadata={"source": "doc_c.pdf", "page": 1})
    mock_vs.add_documents([doc_a, doc_b, doc_c], ["a1", "b1", "c1"])

    # Filter to doc_a and doc_b, excluding doc_c
    results = retrieve_chunks("query", top_k=5, doc_filter=["doc_a.pdf", "doc_b.pdf"], vector_store=mock_vs)
    sources = {doc.metadata["source"] for doc, _ in results}
    assert "doc_a.pdf" in sources
    assert "doc_b.pdf" in sources
    assert "doc_c.pdf" not in sources


def test_unrestricted_retrieval_when_filter_none():
    """Verify unrestricted retrieval across all indexed documents when doc_filter is None or empty."""
    mock_vs = AdvancedMockVectorStore()

    doc1 = Document(page_content="Doc 1", metadata={"source": "file1.pdf", "page": 1})
    doc2 = Document(page_content="Doc 2", metadata={"source": "file2.pdf", "page": 1})
    mock_vs.add_documents([doc1, doc2], ["id1", "id2"])

    # Filter is None
    res_none = retrieve_chunks("query", top_k=5, doc_filter=None, vector_store=mock_vs)
    assert len(res_none) == 2

    # Filter is empty list
    res_empty = retrieve_chunks("query", top_k=5, doc_filter=[], vector_store=mock_vs)
    assert len(res_empty) == 2


def test_missing_source_files_handling(tmp_path: Path, monkeypatch):
    """Verify handling when database contains records for a PDF that has been deleted on disk."""
    mock_vs = AdvancedMockVectorStore()
    doc = Document(page_content="Orphaned chunk", metadata={"source": "vanished.pdf", "page": 1})
    mock_vs.add_documents([doc], ["vanished_p1_c0"])

    monkeypatch.setattr("app.config.AppSettings.get_data_path", lambda self: tmp_path)

    # File missing from disk -> audits cleanly
    docs = list_indexed_documents(vector_store=mock_vs)
    assert len(docs) == 1
    assert docs[0]["source"] == "vanished.pdf"
    assert docs[0]["status"] == "missing_on_disk"

    # Delete with delete_file=True does not crash even though file doesn't exist on disk
    success = delete_document("vanished.pdf", delete_file=True, vector_store=mock_vs)
    assert success is True
    assert len(mock_vs.records) == 0


def test_interrupted_ingestion_recovery(tmp_path: Path):
    """Verify that if a replacement PDF fails parsing, existing chunks remain intact in database."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest stable valid PDF
    valid_pdf = tmp_path / "stable.pdf"
    valid_pdf.write_bytes(build_pdf_bytes(["Stable verified policy content."]))

    res = ingest_pdf(valid_pdf, vector_store=mock_vs)
    assert res["status"] == "indexed"
    initial_chunks = dict(mock_vs.records)

    # 2. Overwrite file with corrupt non-PDF content
    valid_pdf.write_bytes(b"CORRUPTED INVALID DATA NOT A PDF")

    # Ingestion should fail with ValueError or Exception
    with pytest.raises(Exception):
        ingest_pdf(valid_pdf, force_reindex=True, vector_store=mock_vs)

    # 3. Verify original database chunks were NOT deleted or corrupted
    assert mock_vs.records == initial_chunks


def test_citations_refer_only_to_filtered_documents():
    """Verify citation validator rejects citations to documents excluded by active filter."""
    doc_a = Document(
        page_content="Authorized tools are Llama 3.2 3B and Qwen 2.5 7B.",
        metadata={"source": "allowed_policy.pdf", "page": 1, "chunk_id": "c1"},
    )
    # Context provided is only from allowed_policy.pdf (due to filtering)
    filtered_context = [(doc_a, 0.35)]

    # Answer attempts to cite excluded_doc.pdf
    answer = "Llama tools are allowed [allowed_policy.pdf, p.1], but check [excluded_doc.pdf, p.1]."
    result = validate_citations(answer, filtered_context)

    # Grounding must flag excluded_doc.pdf as invalid because it was not in retrieved context
    assert result["is_grounded"] is False
    assert result["status"] == "mixed_citations"
    assert any(c["source"] == "excluded_doc.pdf" for c in result["invalid_citations"])


def test_embedding_failure_preserves_existing_document(tmp_path: Path):
    """Verify that if embedding generation fails during re-indexing, the existing document is preserved intact."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest stable v1 PDF
    pdf_path = tmp_path / "it_policy.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Version 1 IT Security and Laptop Policy details."]))

    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res1["status"] == "indexed"
    v1_records = dict(mock_vs.records)
    assert len(v1_records) > 0

    # 2. Modify PDF on disk to produce v2
    pdf_path.write_bytes(build_pdf_bytes(["Version 2 completely revised IT Security Policy."]))

    # 3. Simulate embedding model failure (e.g. CUDA OOM, model crash, network error)
    mock_vs.fail_on_add = True

    # 4. Attempt re-indexing -> must raise RuntimeError and NOT destroy v1
    with pytest.raises(RuntimeError, match="Staged re-indexing failed during embedding/insertion"):
        ingest_pdf(pdf_path, vector_store=mock_vs)

    # 5. Assert v1 records are 100% intact
    assert mock_vs.records == v1_records
    for cid, item in mock_vs.records.items():
        assert "it_policy.pdf" in cid
        assert item["metadata"]["doc_hash"] == res1["doc_hash"]


def test_chromadb_insertion_failure_preserves_existing_document(tmp_path: Path):
    """Verify that if ChromaDB disk insertion fails, previous chunks are preserved."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest v1
    pdf_path = tmp_path / "finance.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Finance Policy 2024 Initial Budgets."]))

    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res1["status"] == "indexed"
    v1_records = dict(mock_vs.records)

    # 2. Modify to v2
    pdf_path.write_bytes(build_pdf_bytes(["Finance Policy 2025 Revised Budgets."]))

    # 3. Simulate database lock / write error in add_documents
    mock_vs.fail_on_add = True

    with pytest.raises(RuntimeError):
        ingest_pdf(pdf_path, vector_store=mock_vs)

    # 4. Old version is preserved
    assert mock_vs.records == v1_records


def test_partial_insertion_failure_rollback(tmp_path: Path):
    """Verify that if ChromaDB crashes midway through writing chunks, partial chunks are rolled back."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest v1 with 2 pages
    pdf_path = tmp_path / "handbook_multi.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Page 1 Content on Onboarding.", "Page 2 Content on Benefits."]))

    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res1["status"] == "indexed"
    v1_records = dict(mock_vs.records)
    v1_ids = set(mock_vs.records.keys())

    # 2. Modify to v2 with 3 pages
    pdf_path.write_bytes(build_pdf_bytes(["Page 1 Revised Onboarding.", "Page 2 Revised Benefits.", "Page 3 New Remote Work Section."]))

    # 3. Simulate failure after writing 1 chunk (midway crash)
    mock_vs.fail_after_n_chunks = 1

    # Ingestion fails
    with pytest.raises(RuntimeError, match="Staged re-indexing failed"):
        ingest_pdf(pdf_path, vector_store=mock_vs)

    # 4. Verify rollback: no partial new chunks were left in the database
    current_ids = set(mock_vs.records.keys())
    assert current_ids == v1_ids
    assert mock_vs.records == v1_records


def test_verification_failure_rollback(tmp_path: Path):
    """Verify that if verification queries fail, staged chunks are rolled back and v1 is preserved."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest v1
    pdf_path = tmp_path / "verify_test.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Original content for verification test."]))

    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    v1_records = dict(mock_vs.records)

    # 2. Modify to v2
    pdf_path.write_bytes(build_pdf_bytes(["Updated content for verification test."]))

    # 3. Trigger verification failure
    mock_vs.fail_on_verify = True

    with pytest.raises(RuntimeError, match="Staged re-indexing failed during verification"):
        ingest_pdf(pdf_path, vector_store=mock_vs)

    mock_vs.fail_on_verify = False
    # Verify rollback
    assert mock_vs.records == v1_records


def test_cleanup_failure_leaves_new_document_functional(tmp_path: Path):
    """Verify that if old chunk cleanup fails, the new document remains active and reconcile can heal it."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest v1
    pdf_path = tmp_path / "cleanup_test.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Version 1 content for cleanup failure test."]))

    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res1["status"] == "indexed"
    v1_hash = res1["doc_hash"]

    # 2. Modify to v2
    pdf_path.write_bytes(build_pdf_bytes(["Version 2 revised content for cleanup failure test."]))

    # 3. Simulate failure during obsolete chunk deletion
    mock_vs.fail_on_delete = True

    # Re-indexing succeeds with warning logged (non-fatal)
    res2 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res2["status"] == "indexed"
    assert res2["is_update"] is True

    # Notice both versions exist because deletion was blocked
    stored_hashes = {item["metadata"]["doc_hash"] for item in mock_vs.records.values()}
    assert v1_hash in stored_hashes
    assert res2["doc_hash"] in stored_hashes

    # 4. Now unblock deletion and run reconcile_document_versions to heal
    mock_vs.fail_on_delete = False
    purged_count = reconcile_document_versions("cleanup_test.pdf", vector_store=mock_vs)
    assert purged_count > 0

    # 5. After reconciliation, only v2 chunks remain
    remaining_hashes = {item["metadata"]["doc_hash"] for item in mock_vs.records.values()}
    assert remaining_hashes == {res2["doc_hash"]}


def test_successful_staged_replacement(tmp_path: Path):
    """Verify the full happy path: v1 is cleanly replaced by v2, verified, and v1 purged."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest v1
    pdf_path = tmp_path / "policy_clean.pdf"
    pdf_path.write_bytes(build_pdf_bytes(["Initial standard policy version 1."]))

    res1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res1["status"] == "indexed"
    assert res1["staged_replacement"] is False
    v1_hash = res1["doc_hash"]

    # 2. Modify to v2
    pdf_path.write_bytes(build_pdf_bytes(["Expanded standard policy version 2 with remote rules."]))

    # 3. Re-index
    res2 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res2["status"] == "indexed"
    assert res2["is_update"] is True
    assert res2["staged_replacement"] is True
    assert res2["doc_hash"] != v1_hash

    # 4. Verify only v2 chunks exist
    assert all(item["metadata"]["doc_hash"] == res2["doc_hash"] for item in mock_vs.records.values())

    # 5. Verify retrieval returns v2 content
    results = retrieve_chunks("remote rules", top_k=2, vector_store=mock_vs)
    assert len(results) > 0
    assert "version 2" in results[0][0].page_content.lower()


def test_recovery_while_unrelated_documents_remain_intact(tmp_path: Path):
    """Verify that a failure on Document B never damages unrelated Document A."""
    mock_vs = AdvancedMockVectorStore()

    # 1. Ingest Document A (unrelated)
    path_a = tmp_path / "doc_alpha.pdf"
    path_a.write_bytes(build_pdf_bytes(["Critical company compliance rule doc alpha."]))
    res_a = ingest_pdf(path_a, vector_store=mock_vs)
    assert res_a["status"] == "indexed"

    a_records = {cid: item for cid, item in mock_vs.records.items() if "doc_alpha.pdf" in cid}
    assert len(a_records) > 0

    # 2. Ingest Document B v1
    path_b = tmp_path / "doc_beta.pdf"
    path_b.write_bytes(build_pdf_bytes(["Document beta version 1."]))
    res_b1 = ingest_pdf(path_b, vector_store=mock_vs)
    assert res_b1["status"] == "indexed"

    b_v1_records = {cid: item for cid, item in mock_vs.records.items() if "doc_beta.pdf" in cid}

    # 3. Modify Document B to v2
    path_b.write_bytes(build_pdf_bytes(["Document beta version 2 updated."]))

    # 4. Trigger insertion failure on re-indexing Document B
    mock_vs.fail_on_add = True
    with pytest.raises(RuntimeError):
        ingest_pdf(path_b, vector_store=mock_vs)

    # 5. Verify: Document A chunks are 100% untouched
    current_a_records = {cid: item for cid, item in mock_vs.records.items() if "doc_alpha.pdf" in cid}
    assert current_a_records == a_records

    # 6. Verify: Document B v1 chunks are also preserved
    current_b_records = {cid: item for cid, item in mock_vs.records.items() if "doc_beta.pdf" in cid}
    assert current_b_records == b_v1_records


def test_reconcile_document_versions_all_documents(tmp_path: Path):
    """Verify reconcile_document_versions scans and heals multiple documents with orphaned versions."""
    mock_vs = AdvancedMockVectorStore()

    doc1_v1 = Document(page_content="Doc 1 v1", metadata={"source": "d1.pdf", "doc_version": "v1", "indexed_at": "2024-01-01T00:00:00"})
    doc1_v2 = Document(page_content="Doc 1 v2", metadata={"source": "d1.pdf", "doc_version": "v2", "indexed_at": "2024-01-02T00:00:00"})

    doc2_v1 = Document(page_content="Doc 2 v1", metadata={"source": "d2.pdf", "doc_version": "v1", "indexed_at": "2024-01-01T00:00:00"})
    doc2_v2 = Document(page_content="Doc 2 v2", metadata={"source": "d2.pdf", "doc_version": "v2", "indexed_at": "2024-01-02T00:00:00"})

    mock_vs.add_documents([doc1_v1, doc1_v2, doc2_v1, doc2_v2], ["d1_1", "d1_2", "d2_1", "d2_2"])

    assert len(mock_vs.records) == 4

    purged = reconcile_document_versions(vector_store=mock_vs)
    assert purged == 2

    # Only v2 documents remain
    remaining_ids = set(mock_vs.records.keys())
    assert remaining_ids == {"d1_2", "d2_2"}

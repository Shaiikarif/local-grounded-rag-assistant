"""Failure-injection and crash-recovery unit tests for Phase 4.2.

Explicitly tests crash scenarios across every lifecycle phase:
1. Crash after staging starts.
2. Crash after partial chunks are inserted.
3. Crash after all chunks are inserted but before verification.
4. Crash after verification but before commit.
5. Crash after commit but before old-version cleanup.
6. Restart and reconciliation after each scenario.
7. Idempotency of reconciliation (called multiple times).
8. Preservation and retrievability of previously committed versions.
9. Initial upload crash reporting 'needs_recovery' instead of guessing.

NOTE ON TESTING METHODOLOGY:
These tests use simulated crash states in vector store records and commit registries
to precisely replicate the exact persisted state of a process terminated (SIGKILL/power off)
at each specific line of code.
"""

from datetime import datetime, timezone
from pathlib import Path
import pytest
from langchain_core.documents import Document

from create_sample_pdf import build_pdf_bytes

from app.ingestion import (
    ingest_pdf,
    list_indexed_documents,
    reconcile_document_versions,
)
from app.retrieval import retrieve_chunks
from app.version_registry import VersionStatus, get_commit_registry
from tests.test_document_management import AdvancedMockVectorStore


def create_test_pdf(file_path: Path, content_per_page: list[str]) -> Path:
    """Helper to create a multi-page test PDF with distinct text."""
    file_path.write_bytes(build_pdf_bytes(content_per_page, fontsize=11.0))
    return file_path


def test_crash_after_staging_starts_preserves_committed_version(tmp_path: Path):
    """Crash Scenario 1: Process crashes after staging is registered but before chunks are inserted."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # 1. Establish initial committed version (v1)
    pdf_path = tmp_path / "policy.pdf"
    create_test_pdf(pdf_path, ["Policy v1 Standard Office Hours."])
    res_v1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    assert res_v1["status"] == "indexed"

    v1_records = dict(mock_vs.records)
    v1_commit = registry.get_committed_version("policy.pdf")
    assert v1_commit is not None
    assert v1_commit["status"] == VersionStatus.COMMITTED

    # 2. Simulate crash after staging starts for v2 (before any chunk inserted)
    v2_version = "v2_crash_stage_1"
    registry.start_staging(
        source="policy.pdf",
        doc_version=v2_version,
        doc_hash="new_hash_v2",
        expected_chunks=2,
    )
    assert registry.get_staging_version("policy.pdf") is not None

    # 3. Simulate process restart & reconciliation
    purged = reconcile_document_versions("policy.pdf", vector_store=mock_vs)
    assert purged == 0

    # 4. Verify v1 remains active, committed, and retrievable
    active = registry.get_committed_version("policy.pdf")
    assert active["doc_version"] == v1_commit["doc_version"]
    assert registry.get_staging_version("policy.pdf") is None
    assert mock_vs.records == v1_records

    # 5. Verify retrieval returns v1 content
    results = retrieve_chunks("Office Hours", top_k=2, vector_store=mock_vs)
    assert len(results) > 0
    assert "v1" in results[0][0].page_content


def test_crash_after_partial_chunks_inserted_preserves_committed_version(tmp_path: Path):
    """Crash Scenario 2: Process crashes after only 1 of 3 chunks is inserted into ChromaDB."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # 1. Ingest committed v1
    pdf_path = tmp_path / "manual.pdf"
    create_test_pdf(pdf_path, ["Manual Page 1 v1.", "Manual Page 2 v1."])
    res_v1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    v1_ids = set(mock_vs.records.keys())

    # 2. Simulate partial insertion of v2 chunks followed by crash
    # Insert 1 partial staging chunk into DB
    staged_doc = Document(
        page_content="Manual Page 1 v2 incomplete.",
        metadata={
            "source": "manual.pdf",
            "page": 1,
            "chunk_id": "manual.pdf_p1_c0",
            "doc_version": "v2_partial",
            "doc_hash": "hash_v2",
            "version_status": VersionStatus.STAGING,
            "expected_chunks": 3,
        },
    )
    mock_vs.records["manual.pdf_p1_c0_v_partial"] = {"doc": staged_doc, "metadata": staged_doc.metadata}
    registry.start_staging("manual.pdf", "v2_partial", "hash_v2", expected_chunks=3)

    # At crash point, DB contains v1 chunks + 1 partial v2 chunk
    assert "manual.pdf_p1_c0_v_partial" in mock_vs.records

    # 3. Simulate restart & reconciliation
    purged = reconcile_document_versions("manual.pdf", vector_store=mock_vs)
    assert purged == 1

    # 4. Verify partial staging chunk was removed and v1 is preserved
    assert "manual.pdf_p1_c0_v_partial" not in mock_vs.records
    assert set(mock_vs.records.keys()) == v1_ids
    assert registry.get_committed_version("manual.pdf")["doc_version"] == res_v1["doc_version"]


def test_crash_after_all_chunks_inserted_before_verification(tmp_path: Path):
    """Crash Scenario 3: All chunks are inserted, but crash occurs before verification executes."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # 1. Ingest committed v1
    pdf_path = tmp_path / "guide.pdf"
    create_test_pdf(pdf_path, ["Guide v1 verified instructions."])
    res_v1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    v1_ids = set(mock_vs.records.keys())

    # 2. Simulate all v2 chunks written to DB, but crash occurs before verification/commit
    v2_doc = Document(
        page_content="Guide v2 unverified instructions.",
        metadata={
            "source": "guide.pdf",
            "page": 1,
            "chunk_id": "guide.pdf_p1_c0",
            "doc_version": "v2_unverified",
            "doc_hash": "hash_v2",
            "version_status": VersionStatus.STAGING,
            "expected_chunks": 1,
        },
    )
    mock_vs.records["guide.pdf_p1_c0_v_unverified"] = {"doc": v2_doc, "metadata": v2_doc.metadata}
    registry.start_staging("guide.pdf", "v2_unverified", "hash_v2", 1)

    # 3. Restart & reconcile: unverified version must NEVER be promoted to active
    purged = reconcile_document_versions("guide.pdf", vector_store=mock_vs)
    assert purged == 1

    # 4. v1 preserved, unverified v2 purged
    assert "guide.pdf_p1_c0_v_unverified" not in mock_vs.records
    assert set(mock_vs.records.keys()) == v1_ids
    assert registry.get_committed_version("guide.pdf")["doc_version"] == res_v1["doc_version"]


def test_crash_after_verification_before_commit(tmp_path: Path):
    """Crash Scenario 4: Chunks verified, but crash occurs before atomic commit record is written."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # 1. Ingest committed v1
    pdf_path = tmp_path / "specs.pdf"
    create_test_pdf(pdf_path, ["Hardware Specs v1."])
    res_v1 = ingest_pdf(pdf_path, vector_store=mock_vs)
    v1_ids = set(mock_vs.records.keys())

    # 2. Staged chunks verified in DB, but process killed before registry.commit_version()
    v2_doc = Document(
        page_content="Hardware Specs v2 verified but uncommitted.",
        metadata={
            "source": "specs.pdf",
            "page": 1,
            "chunk_id": "specs.pdf_p1_c0",
            "doc_version": "v2_pre_commit",
            "doc_hash": "hash_v2",
            "version_status": VersionStatus.STAGING,
            "expected_chunks": 1,
        },
    )
    mock_vs.records["specs.pdf_p1_c0_v_pre_commit"] = {"doc": v2_doc, "metadata": v2_doc.metadata}
    registry.start_staging("specs.pdf", "v2_pre_commit", "hash_v2", 1)

    # 3. Restart & reconcile: must not guess; last committed version (v1) must prevail
    purged = reconcile_document_versions("specs.pdf", vector_store=mock_vs)
    assert purged == 1

    assert "specs.pdf_p1_c0_v_pre_commit" not in mock_vs.records
    assert set(mock_vs.records.keys()) == v1_ids
    assert registry.get_committed_version("specs.pdf")["doc_version"] == res_v1["doc_version"]


def test_crash_after_commit_before_old_version_cleanup(tmp_path: Path):
    """Crash Scenario 5: v2 committed in registry, but crash occurs before old v1 chunks are deleted."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # 1. Ingest v1
    v1_doc = Document(
        page_content="Terms v1 old terms.",
        metadata={"source": "terms.pdf", "page": 1, "chunk_id": "terms.pdf_p1_c0", "doc_version": "v1"},
    )
    mock_vs.records["terms_v1"] = {"doc": v1_doc, "metadata": v1_doc.metadata}

    # 2. v2 is verified and COMMITTED in registry
    v2_doc = Document(
        page_content="Terms v2 new committed terms.",
        metadata={"source": "terms.pdf", "page": 1, "chunk_id": "terms.pdf_p1_c0", "doc_version": "v2_committed", "version_status": VersionStatus.COMMITTED},
    )
    mock_vs.records["terms_v2"] = {"doc": v2_doc, "metadata": v2_doc.metadata}

    registry.commit_version(
        source="terms.pdf",
        doc_version="v2_committed",
        doc_hash="hash_v2",
        chunk_count=1,
        storage_ids=["terms_v2"],
    )

    # DB currently has both v1 and v2 because process crashed before cleanup
    assert len(mock_vs.records) == 2

    # 3. Restart & reconcile: must recognize v2 is committed, preserve v2, and purge obsolete v1
    purged = reconcile_document_versions("terms.pdf", vector_store=mock_vs)
    assert purged == 1

    # Only v2 remains
    assert "terms_v1" not in mock_vs.records
    assert "terms_v2" in mock_vs.records
    assert len(mock_vs.records) == 1

    # 4. Retrieval returns v2 content
    results = retrieve_chunks("committed terms", top_k=2, vector_store=mock_vs)
    assert len(results) == 1
    assert "v2" in results[0][0].page_content


def test_reconciliation_idempotency_multiple_calls(tmp_path: Path):
    """Verify reconcile_document_versions can be called repeatedly without side effects."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # Setup document with 1 committed chunk and 2 lingering staging chunks
    c_doc = Document(page_content="Stable", metadata={"source": "idem.pdf", "page": 1, "doc_version": "v_stable"})
    s_doc1 = Document(page_content="Staging 1", metadata={"source": "idem.pdf", "page": 1, "doc_version": "v_staging"})
    s_doc2 = Document(page_content="Staging 2", metadata={"source": "idem.pdf", "page": 2, "doc_version": "v_staging"})

    mock_vs.records["c1"] = {"doc": c_doc, "metadata": c_doc.metadata}
    mock_vs.records["s1"] = {"doc": s_doc1, "metadata": s_doc1.metadata}
    mock_vs.records["s2"] = {"doc": s_doc2, "metadata": s_doc2.metadata}

    registry.commit_version("idem.pdf", "v_stable", "hash_stable", 1, storage_ids=["c1"])

    # Call 1: Purges 2 staging chunks
    p1 = reconcile_document_versions("idem.pdf", vector_store=mock_vs)
    assert p1 == 2
    assert len(mock_vs.records) == 1

    # Call 2: 0 chunks purged, store unchanged
    p2 = reconcile_document_versions("idem.pdf", vector_store=mock_vs)
    assert p2 == 0
    assert len(mock_vs.records) == 1

    # Call 3: 0 chunks purged, store unchanged
    p3 = reconcile_document_versions("idem.pdf", vector_store=mock_vs)
    assert p3 == 0
    assert len(mock_vs.records) == 1


def test_initial_upload_crash_reports_needs_recovery(tmp_path: Path, monkeypatch):
    """Verify that if a first-time upload crashes during staging, it reports 'needs_recovery' instead of guessing."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)
    monkeypatch.setattr("app.config.AppSettings.get_data_path", lambda self: tmp_path)

    # Initial upload of a new PDF crashes midway: 1 staging chunk in DB, NO prior committed version
    pdf_path = tmp_path / "fresh_doc.pdf"
    pdf_path.write_bytes(b"dummy pdf bytes on disk")

    staged_doc = Document(
        page_content="Incomplete initial upload.",
        metadata={
            "source": "fresh_doc.pdf",
            "page": 1,
            "chunk_id": "fresh_doc.pdf_p1_c0",
            "doc_version": "v_staged_first",
            "doc_hash": "hash_fresh",
            "version_status": VersionStatus.STAGING,
            "expected_chunks": 4,
        },
    )
    mock_vs.records["staged_c0"] = {"doc": staged_doc, "metadata": staged_doc.metadata}
    registry.start_staging("fresh_doc.pdf", "v_staged_first", "hash_fresh", 4)

    # Run audit / listing
    docs = list_indexed_documents(vector_store=mock_vs)

    # Chunks purged, document flagged as needs_recovery
    assert len(mock_vs.records) == 0
    assert len(docs) == 1
    d = docs[0]
    assert d["source"] == "fresh_doc.pdf"
    assert d["status"] == VersionStatus.NEEDS_RECOVERY
    assert d["total_chunks"] == 0
    assert "re-indexing required" in d.get("error", "").lower()


def test_unrelated_documents_preserved_across_crashes(tmp_path: Path):
    """Verify crashes and reconciliation on Document B never affect Document A."""
    mock_vs = AdvancedMockVectorStore()
    registry = get_commit_registry(mock_vs)

    # Document A committed
    pdf_a = tmp_path / "doc_a.pdf"
    create_test_pdf(pdf_a, ["Unrelated Document A content."])
    res_a = ingest_pdf(pdf_a, vector_store=mock_vs)
    a_records = {cid: item for cid, item in mock_vs.records.items() if "doc_a.pdf" in cid}

    # Document B crashes during staging
    staged_b = Document(
        page_content="Document B crashed staging.",
        metadata={"source": "doc_b.pdf", "page": 1, "doc_version": "b_stage", "version_status": VersionStatus.STAGING},
    )
    mock_vs.records["b_staged"] = {"doc": staged_b, "metadata": staged_b.metadata}
    registry.start_staging("doc_b.pdf", "b_stage", "hash_b", 1)

    # Reconcile all documents
    reconcile_document_versions(vector_store=mock_vs)

    # Document A is completely preserved
    current_a_records = {cid: item for cid, item in mock_vs.records.items() if "doc_a.pdf" in cid}
    assert current_a_records == a_records

    # Document A retrievable
    res = retrieve_chunks("Document A", top_k=2, vector_store=mock_vs)
    assert len(res) > 0
    assert "Document A" in res[0][0].page_content

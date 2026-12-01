"""Unit tests for PDF loading, text sanitization, chunking, and document synchronization."""

from pathlib import Path
import pytest
from langchain_core.documents import Document
from app.ingestion import chunk_documents, delete_document, ingest_pdf, load_pdf
from app.utils import calculate_file_hash, clean_text


def test_clean_text_normalization():
    """Verify that multiple newlines and spacing quirks are cleaned properly."""
    raw = "  Line 1\r\n\r\n\r\n\r\nLine 2   with   spaces\xa0and tabs\t\t\n\n\nLine 3  "
    cleaned = clean_text(raw)
    assert "Line 1" in cleaned
    assert "Line 2 with spaces and tabs" in cleaned
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned


def test_chunk_documents_per_page_independent_ids():
    """Verify chunking maintains source metadata and assigns deterministic per-page chunk IDs (p1_c0, p2_c0)."""
    docs = [
        Document(
            page_content="Artificial Intelligence and Machine Learning. " * 50,
            metadata={"source": "test.pdf", "page": 1, "doc_hash": "abc123hash"},
        ),
        Document(
            page_content="Information Retrieval and ChromaDB vectors. " * 50,
            metadata={"source": "test.pdf", "page": 2, "doc_hash": "abc123hash"},
        ),
    ]

    chunks = chunk_documents(docs)
    assert len(chunks) >= 2

    # Verify page 1 chunk IDs start with _p1_c0
    p1_chunks = [c for c in chunks if c.metadata["page"] == 1]
    p2_chunks = [c for c in chunks if c.metadata["page"] == 2]

    assert len(p1_chunks) > 0
    assert len(p2_chunks) > 0
    assert p1_chunks[0].metadata["chunk_id"] == "test.pdf_p1_c0"
    assert p2_chunks[0].metadata["chunk_id"] == "test.pdf_p2_c0"

    # Verify deterministic generation
    chunks_second_run = chunk_documents(docs)
    assert [c.metadata["chunk_id"] for c in chunks] == [c.metadata["chunk_id"] for c in chunks_second_run]


def test_load_sample_pdf(tmp_path: Path):
    """Verify that a valid PDF created cleanly loads with 1-based page numbers."""
    from create_sample_pdf import create_sample_pdf

    test_pdf = tmp_path / "sample.pdf"
    create_sample_pdf(test_pdf)

    loaded_docs = load_pdf(test_pdf)
    assert len(loaded_docs) == 2
    assert loaded_docs[0].metadata["page"] == 1
    assert loaded_docs[1].metadata["page"] == 2
    assert loaded_docs[0].metadata["source"] == "sample.pdf"
    assert "Authorized AI Tools" in loaded_docs[0].page_content
    assert "Remote Work Schedule" in loaded_docs[1].page_content


def test_empty_pdf_raises_value_error(tmp_path: Path):
    """Verify that a blank PDF without text raises ValueError."""
    from create_sample_pdf import build_pdf_bytes

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(build_pdf_bytes([""]))

    with pytest.raises(ValueError, match="contains no readable text"):
        load_pdf(empty_pdf)


class MockVectorStore:
    """Mock Chroma vector store for testing synchronization without calling live models."""

    def __init__(self):
        self.records = {}  # id -> {"doc": Document, "metadata": dict}

    def get(self, ids=None, where=None, limit=None, include=None):
        matched_ids = []
        matched_metas = []
        for cid, item in self.records.items():
            if ids is not None and cid not in ids:
                continue
            match = True
            if where:
                for k, v in where.items():
                    if item["metadata"].get(k) != v:
                        match = False
                        break
            if match:
                matched_ids.append(cid)
                matched_metas.append(item["metadata"])
                if limit and len(matched_ids) >= limit:
                    break
        return {"ids": matched_ids, "metadatas": matched_metas}

    def delete(self, ids):
        for cid in ids:
            self.records.pop(cid, None)

    def add_documents(self, documents, ids):
        for doc, cid in zip(documents, ids):
            self.records[cid] = {"doc": doc, "metadata": doc.metadata}


def test_document_update_synchronization(tmp_path: Path):
    """Verify modifying a PDF removes outdated chunks and re-indexes without affecting unrelated docs."""
    from create_sample_pdf import build_pdf_bytes

    mock_vs = MockVectorStore()

    # 1. Create and ingest Document A (unrelated)
    doc_a_path = tmp_path / "doc_a.pdf"
    doc_a_path.write_bytes(build_pdf_bytes(["Document A original content about science."], fontsize=11.0))

    res_a = ingest_pdf(doc_a_path, vector_store=mock_vs)
    assert res_a["status"] == "indexed"
    assert len(mock_vs.records) > 0
    initial_a_ids = set(mock_vs.records.keys())

    # 2. Create and ingest Document B (v1)
    doc_b_path = tmp_path / "doc_b.pdf"
    doc_b_path.write_bytes(build_pdf_bytes(["Document B version 1 initial text."], fontsize=11.0))

    res_b1 = ingest_pdf(doc_b_path, vector_store=mock_vs)
    assert res_b1["status"] == "indexed"
    b1_ids = [cid for cid in mock_vs.records if "doc_b.pdf" in cid]
    assert len(b1_ids) > 0

    # 3. Test exact deduplication on Document B (re-ingesting unmodified doc_b should skip)
    res_b_dupe = ingest_pdf(doc_b_path, vector_store=mock_vs)
    assert res_b_dupe["status"] == "skipped"
    assert res_b_dupe["reason"] == "already_indexed"

    # 4. Modify Document B (v2) with new text
    doc_b_path.write_bytes(build_pdf_bytes(["Document B version 2 completely updated text."], fontsize=11.0))

    res_b2 = ingest_pdf(doc_b_path, vector_store=mock_vs)
    assert res_b2["status"] == "indexed"
    assert res_b2["is_update"] is True

    # 5. Verify Document A chunks were completely preserved
    current_a_ids = {cid for cid in mock_vs.records if "doc_a.pdf" in cid}
    assert current_a_ids == initial_a_ids

    # 6. Verify Document B has the new hash in metadata and old chunks were purged
    for cid in mock_vs.records:
        if "doc_b.pdf" in cid:
            assert mock_vs.records[cid]["metadata"]["doc_hash"] == res_b2["doc_hash"]


def test_delete_document_preserves_unrelated(tmp_path: Path):
    """Verify deleting document removes only target records and respects delete_file flag."""
    mock_vs = MockVectorStore()

    # Add doc1 and doc2 chunks
    mock_vs.records["doc1_p1_c0"] = {"metadata": {"source": "doc1.pdf", "page": 1}}
    mock_vs.records["doc1_p1_c1"] = {"metadata": {"source": "doc1.pdf", "page": 1}}
    mock_vs.records["doc2_p1_c0"] = {"metadata": {"source": "doc2.pdf", "page": 1}}

    # Delete doc1 without touching disk
    success = delete_document("doc1.pdf", delete_file=False, vector_store=mock_vs)
    assert success is True
    assert "doc1_p1_c0" not in mock_vs.records
    assert "doc1_p1_c1" not in mock_vs.records
    assert "doc2_p1_c0" in mock_vs.records  # Unrelated doc untouched

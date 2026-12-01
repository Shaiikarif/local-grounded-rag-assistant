"""Unit tests for Streamlit UI workflow logic and helper functions."""

from pathlib import Path
import pytest
import requests
from app.main import (
    check_ollama_health,
    format_citation_badge,
    save_and_ingest_uploaded_file,
)


def test_check_ollama_health_online(monkeypatch):
    """Verify health check correctly parses models when Ollama is running."""
    class MockResponse:
        status_code = 200
        def json(self):
            return {"models": [{"name": "llama3.2:3b"}, {"name": "qwen2.5:7b"}]}

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: MockResponse())

    ok, msg, models = check_ollama_health("http://localhost:11434")
    assert ok is True
    assert msg == "Online"
    assert "llama3.2:3b" in models
    assert len(models) == 2


def test_check_ollama_health_offline(monkeypatch):
    """Verify health check handles connection errors gracefully without crashing."""
    def mock_get_error(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr(requests, "get", mock_get_error)

    ok, msg, models = check_ollama_health("http://localhost:11434")
    assert ok is False
    assert "Offline" in msg
    assert models == []


def test_check_ollama_health_http_error(monkeypatch):
    """Verify health check handles non-200 HTTP responses."""
    class MockResponse:
        status_code = 502

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: MockResponse())

    ok, msg, models = check_ollama_health("http://localhost:11434")
    assert ok is False
    assert msg == "HTTP 502"
    assert models == []


def test_format_citation_badge():
    """Verify citation badge format."""
    badge = format_citation_badge("sample_policy.pdf", page=2, score=0.45678)
    assert "sample_policy.pdf" in badge
    assert "p. 2" in badge
    assert "0.4568" in badge


class MockUploadedFile:
    """Mock for Streamlit UploadedFile object."""
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content

    def getbuffer(self):
        return self._content


def test_save_and_ingest_uploaded_file(tmp_path: Path, monkeypatch):
    """Verify uploaded file is saved to target path and ingested."""
    mock_file = MockUploadedFile("test_upload.pdf", b"%PDF-1.4 Mock PDF Content")

    # Mock ingest_pdf to verify it receives the saved file path
    called_with = []
    def mock_ingest(path, force_reindex=False):
        called_with.append(path)
        return {"status": "indexed", "filename": path.name, "chunks_added": 3}

    monkeypatch.setattr("app.main.ingest_pdf", mock_ingest)

    res = save_and_ingest_uploaded_file(mock_file, target_dir=tmp_path)

    assert res["status"] == "indexed"
    assert len(called_with) == 1
    assert called_with[0] == tmp_path / "test_upload.pdf"
    assert (tmp_path / "test_upload.pdf").exists()


def test_save_and_ingest_handles_validation_error(tmp_path: Path, monkeypatch):
    """Verify empty/scanned PDF ValueError is caught and reported gracefully."""
    mock_file = MockUploadedFile("blank.pdf", b"%PDF-1.4 Blank")

    def mock_ingest_error(path, force_reindex=False):
        raise ValueError("Document contains no readable text.")

    monkeypatch.setattr("app.main.ingest_pdf", mock_ingest_error)

    res = save_and_ingest_uploaded_file(mock_file, target_dir=tmp_path)
    assert res["status"] == "error"
    assert "no readable text" in res["error"]


def test_main_retrieval_and_stream_contract(monkeypatch):
    """Verify retrieve_chunks(candidate_pool=...) and stream_answer(...) signature used by app/main.py."""
    from langchain_core.documents import Document
    from app import retrieval
    from app.generation import stream_answer

    doc = Document(
        page_content="Local models must be logged in the company engineering registry.",
        metadata={"source": "policy.pdf", "page": 1, "chunk_id": "policy.pdf_p1_c0"},
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_dense_candidates",
        lambda *a, **kw: [(doc, 0.25)],
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_keyword_candidates",
        lambda *a, **kw: [(doc, 2.0)],
    )

    chunks, diags = retrieval.retrieve_chunks(
        "Where must models be logged?",
        top_k=3,
        candidate_pool=8,
        retrieval_mode="hybrid",
        enable_reranking=False,
        return_diagnostics=True,
    )
    assert len(chunks) == 1
    assert diags["candidate_counts"]["final"] == 1

    class MockChunk:
        def __init__(self, text):
            self.content = text

    class MockStreamChain:
        def stream(self, *args, **kwargs):
            yield MockChunk("Local models must be logged in the company engineering registry [policy.pdf, p.1].")

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockStreamChain())

    events = list(stream_answer("Where must models be logged?", chunks=chunks, top_k=3))
    complete = [e for e in events if e["type"] == "complete"][0]
    assert complete["validation"]["status"] == "verified"

"""Unit tests for retrieval relevance filtering, context formatting, and fallback behavior."""

from langchain_core.documents import Document
from app.generation import FALLBACK_MESSAGE, generate_answer, stream_answer
from app.retrieval import extract_citations, filter_by_relevance, format_context_for_prompt


def test_filter_by_relevance():
    """Verify that chunks with distance above max_distance threshold are discarded."""
    doc1 = Document(page_content="Relevant content", metadata={"source": "a.pdf", "page": 1})
    doc2 = Document(page_content="Marginal content", metadata={"source": "b.pdf", "page": 2})
    doc3 = Document(page_content="Irrelevant noise", metadata={"source": "c.pdf", "page": 3})

    # Scores: 0.35 (close), 0.75 (close), 1.25 (distant)
    results = [(doc1, 0.35), (doc2, 0.75), (doc3, 1.25)]

    filtered = filter_by_relevance(results, max_distance=0.9)
    assert len(filtered) == 2
    assert filtered[0][0].page_content == "Relevant content"
    assert filtered[1][0].page_content == "Marginal content"

    # Strict threshold
    strict = filter_by_relevance(results, max_distance=0.5)
    assert len(strict) == 1
    assert strict[0][0].page_content == "Relevant content"


def test_format_context_and_citations():
    """Verify context formatting includes document name, 1-based page number, and chunk reference."""
    doc = Document(
        page_content="Local LLMs run via Ollama.",
        metadata={"source": "ai_policy.pdf", "page": 1, "chunk_id": "ai_policy.pdf_p1_c0"},
    )
    results = [(doc, 0.42)]

    context = format_context_for_prompt(results)
    assert "--- [Document: ai_policy.pdf | Page: 1 | Ref: ai_policy.pdf_p1_c0] ---" in context
    assert "Local LLMs run via Ollama." in context

    citations = extract_citations(results)
    assert len(citations) == 1
    assert citations[0]["source"] == "ai_policy.pdf"
    assert citations[0]["page"] == 1
    assert citations[0]["distance"] == 0.42
    assert citations[0]["snippet"] == "Local LLMs run via Ollama."


def test_fallback_when_distance_exceeds_threshold(monkeypatch):
    """Verify that when retrieved chunks exceed distance threshold, LLM call is bypassed."""
    doc = Document(
        page_content="Completely unrelated topic about gardening.",
        metadata={"source": "garden.pdf", "page": 1, "chunk_id": "garden_p1_c0"},
    )
    # Mock retrieve_chunks to return high-distance results
    def mock_retrieve(query, top_k=None, doc_filter=None, **kwargs):
        return [(doc, 1.35)]

    monkeypatch.setattr("app.generation.retrieve_chunks", mock_retrieve)

    result = generate_answer("What is the quarterly revenue?", max_distance=0.9)
    assert result["short_circuited"] is True
    assert result["answer"] == FALLBACK_MESSAGE
    assert result["citations"] == []
    assert result["best_distance"] == 1.35


def test_double_retrieval_prevention(monkeypatch):
    """Verify passing pre-retrieved chunks avoids calling retrieve_chunks a second time."""
    doc = Document(
        page_content="Hardware specifications for RTX 3050.",
        metadata={"source": "hw.pdf", "page": 1, "chunk_id": "hw.pdf_p1_c0"},
    )
    pre_retrieved = [(doc, 0.45)]

    def mock_retrieve_should_not_be_called(*args, **kwargs):
        raise AssertionError("retrieve_chunks was called unexpectedly! Double-retrieval detected.")

    monkeypatch.setattr("app.generation.retrieve_chunks", mock_retrieve_should_not_be_called)

    # Test generate_answer with pre_retrieved chunks
    # Mock LLM to avoid needing running Ollama server during unit test
    class MockLLMResponse:
        content = "The hardware spec is RTX 3050 [hw.pdf, p.1]."

    class MockChain:
        def invoke(self, *args, **kwargs):
            return MockLLMResponse()

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockChain())

    res = generate_answer("What GPU?", chunks=pre_retrieved, max_distance=0.9)
    assert res["short_circuited"] is False
    assert "RTX 3050" in res["answer"]
    assert len(res["citations"]) == 1


def test_relevance_threshold_boundary_conditions():
    """Verify relevance gating accurately discriminates at custom threshold boundaries."""
    doc = Document(
        page_content="Some borderline content.",
        metadata={"source": "doc.pdf", "page": 1, "chunk_id": "doc.pdf_p1_c0"},
    )
    chunks = [(doc, 0.75)]

    # 1. At max_distance=0.70, score 0.75 should EXCEED and short-circuit
    res_rejected = generate_answer("Query", chunks=chunks, max_distance=0.70)
    assert res_rejected["short_circuited"] is True
    assert res_rejected["answer"] == FALLBACK_MESSAGE

    # 2. At max_distance=0.80, score 0.75 is ACCEPTED and passes gate
    # Mock chain returning content grounded in the chunk
    class MockChain:
        def invoke(self, *args, **kwargs):
            class R:
                content = "Borderline content details [doc.pdf, p.1]"
            return R()

    import app.generation
    orig_get_llm = app.generation.get_llm
    try:
        app.generation.get_llm = lambda: None
        from langchain_core.prompts import ChatPromptTemplate
        orig_or = ChatPromptTemplate.__or__
        ChatPromptTemplate.__or__ = lambda self, other: MockChain()

        res_accepted = generate_answer("Query", chunks=chunks, max_distance=0.80)
        assert res_accepted["short_circuited"] is False
        assert "Borderline content" in res_accepted["answer"]
    finally:
        app.generation.get_llm = orig_get_llm
        ChatPromptTemplate.__or__ = orig_or


def test_keyword_and_reranked_scores_not_misclassified_as_distance(monkeypatch):
    """High BM25 scores and CrossEncoder logits (> 0.9) must never trigger dense distance short-circuit."""
    doc = Document(
        page_content="Workstation includes NVIDIA RTX 3050 GPU with 4GB VRAM.",
        metadata={"source": "policy.pdf", "page": 1, "chunk_id": "policy.pdf_p1_c0"},
    )

    class MockLLMResponse:
        content = "The workstation includes an NVIDIA RTX 3050 GPU [policy.pdf, p.1]."

    class MockChain:
        def invoke(self, *args, **kwargs):
            return MockLLMResponse()

        def stream(self, *args, **kwargs):
            yield MockLLMResponse()

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockChain())

    # 1. Pre-retrieved BM25 score (higher = better) must NOT trigger distance gate in generate_answer or stream_answer
    res_kw = generate_answer(
        "What GPU?",
        chunks=[(doc, 4.25)],
        max_distance=0.9,
        retrieval_mode="keyword",
        enable_reranking=False,
    )
    assert res_kw["short_circuited"] is False
    assert "RTX 3050" in res_kw["answer"]

    events_kw = list(
        stream_answer(
            "What GPU?",
            chunks=[(doc, 4.25)],
            max_distance=0.9,
            retrieval_mode="keyword",
            enable_reranking=False,
        )
    )
    complete_kw = [e for e in events_kw if e.get("type") == "complete"][0]
    assert complete_kw["short_circuited"] is False
    assert "RTX 3050" in complete_kw["answer"]

    # 2. CrossEncoder logit (e.g. 4.25 > 0.9) in hybrid reranked mode must NOT trigger distance gate
    res_rr = generate_answer(
        "What GPU?",
        chunks=[(doc, 4.25)],
        max_distance=0.9,
        retrieval_mode="hybrid",
        enable_reranking=True,
    )
    assert res_rr["short_circuited"] is False
    assert "RTX 3050" in res_rr["answer"]


def test_ask_cli_passes_rewritten_query_and_mode_to_stream_answer(monkeypatch):
    """ask_cli.run_query must stream using the rewritten standalone query and explicit retrieval mode."""
    import ask_cli

    doc = Document(
        page_content="Incident Commander Sarah Chen is reachable at ext. 4402.",
        metadata={"source": "policy.pdf", "page": 2, "chunk_id": "policy.pdf_p2_c0"},
    )
    captured = {}

    monkeypatch.setattr(ask_cli, "rewrite_query_for_retrieval", lambda q, chat_history=None: "What is Sarah Chen's extension?")
    monkeypatch.setattr(
        ask_cli,
        "retrieve_chunks",
        lambda q, top_k=3, doc_filter=None, retrieval_mode=None, enable_reranking=None: [(doc, 0.032)],
    )

    def fake_stream(query, **kwargs):
        captured["query"] = query
        captured["kwargs"] = kwargs
        yield {"type": "token", "content": "Sarah Chen's extension is ext. 4402 [policy.pdf, p.2]."}
        yield {
            "type": "complete",
            "answer": "Sarah Chen's extension is ext. 4402 [policy.pdf, p.2].",
            "raw_streamed_answer": "Sarah Chen's extension is ext. 4402 [policy.pdf, p.2].",
            "citations": [{"rank": 1, "source": "policy.pdf", "page": 2, "distance": 0.032, "chunk_id": "policy.pdf_p2_c0", "snippet": doc.page_content}],
            "validation": {"status": "verified", "is_grounded": True},
        }

    monkeypatch.setattr(ask_cli, "stream_answer", fake_stream)
    res = ask_cli.run_query(
        "What is her extension?",
        top_k=3,
        max_distance=0.9,
        chat_history=[{"role": "user", "content": "Who is Incident Commander?"}, {"role": "assistant", "content": "Sarah Chen."}],
        retrieval_mode="hybrid",
        enable_reranking=False,
    )
    assert captured["query"] == "What is Sarah Chen's extension?"
    assert captured["kwargs"]["retrieval_mode"] == "hybrid"
    assert captured["kwargs"]["enable_reranking"] is False
    assert res["validation"]["status"] == "verified"


def test_query_cli_routes_queries_through_retrieve_chunks(monkeypatch, capsys):
    """query_cli must use retrieve_chunks (filtering uncommitted staging chunks) instead of raw vector store."""
    import sys
    import query_cli

    doc = Document(
        page_content="Committed policy text.",
        metadata={"source": "policy.pdf", "page": 1, "chunk_id": "policy.pdf_p1_c0", "version_status": "committed"},
    )
    called = {}

    def fake_retrieve(query, top_k=3, retrieval_mode="hybrid"):
        called["query"] = query
        called["top_k"] = top_k
        called["mode"] = retrieval_mode
        return [(doc, 0.031)]

    monkeypatch.setattr(query_cli, "retrieve_chunks", fake_retrieve)
    monkeypatch.setattr(sys, "argv", ["query_cli.py", "--query", "policy text", "--mode", "hybrid", "--top-k", "2"])
    query_cli.main()
    out = capsys.readouterr().out
    assert called == {"query": "policy text", "top_k": 2, "mode": "hybrid"}
    assert "Committed policy text." in out
    assert "Hybrid RRF Score" in out


def test_mode_aware_evaluate_retrieval_relevance():
    """Verify mode-aware pre-LLM abstention gates for dense, keyword, hybrid, and reranked scores."""
    from app.retrieval import evaluate_retrieval_relevance

    strong_doc = Document(
        page_content="Engineering teams receive a $2,150 home office stipend effective 2026-04-15.",
        metadata={"source": "hr_remote.pdf", "page": 4, "chunk_id": "c1"},
    )
    weak_doc = Document(
        page_content="The cafeteria serves seasonal fruit and sparkling water on Tuesdays.",
        metadata={"source": "cafe.pdf", "page": 1, "chunk_id": "c2"},
    )

    # 1. Dense mode: 0.78 passes, 0.85 > 0.80 abstains
    res_d_ok = evaluate_retrieval_relevance(
        "stipend", [(strong_doc, 0.78)], retrieval_mode="dense", enable_reranking=False, max_distance=0.80
    )
    assert res_d_ok["should_abstain"] is False
    res_d_bad = evaluate_retrieval_relevance(
        "stipend", [(weak_doc, 0.85)], retrieval_mode="dense", enable_reranking=False, max_distance=0.80
    )
    assert res_d_bad["should_abstain"] is True
    assert "distance" in res_d_bad["reason"].lower()

    # 2. Keyword mode: weak BM25 (< 1.5) or zero lexical match abstains; valid hit passes
    res_k_low = evaluate_retrieval_relevance(
        "quantum blockchain", [(weak_doc, 0.8)], retrieval_mode="keyword", enable_reranking=False
    )
    assert res_k_low["should_abstain"] is True
    res_k_good = evaluate_retrieval_relevance(
        "home office stipend", [(strong_doc, 6.2)], retrieval_mode="keyword", enable_reranking=False
    )
    assert res_k_good["should_abstain"] is False

    # 3. Hybrid + CrossEncoder: logit < -3.0 abstains, logit >= -3.0 passes
    res_r_low = evaluate_retrieval_relevance(
        "quantum blockchain",
        [(weak_doc, -4.5)],
        retrieval_mode="hybrid",
        diagnostics={"rerank_used": True, "reranker_info": {"actual_reranking_backend": "cross_encoder"}},
    )
    assert res_r_low["should_abstain"] is True
    assert "logit" in res_r_low["reason"].lower()

    res_r_good = evaluate_retrieval_relevance(
        "home office stipend",
        [(strong_doc, 1.2)],
        retrieval_mode="hybrid",
        diagnostics={"rerank_used": True, "reranker_info": {"actual_reranking_backend": "cross_encoder"}},
    )
    assert res_r_good["should_abstain"] is False

    # 4. Unreranked hybrid / fallback: dual-channel weak signal abstains while valid lexical hit passes
    res_h_low = evaluate_retrieval_relevance(
        "quantum blockchain protocol",
        [(weak_doc, 0.015)],
        retrieval_mode="hybrid",
        diagnostics={
            "rerank_used": False,
            "reranker_info": {"actual_reranking_backend": "disabled"},
            "relevance_signals": {"best_dense_distance": 0.92, "best_keyword_score": 0.2, "keyword_idf_coverage": 0.05},
        },
    )
    assert res_h_low["should_abstain"] is True
    res_h_good = evaluate_retrieval_relevance(
        "home office stipend",
        [(strong_doc, 0.032)],
        retrieval_mode="hybrid",
        diagnostics={
            "rerank_used": False,
            "reranker_info": {"actual_reranking_backend": "rrf_fallback"},
            "relevance_signals": {"best_dense_distance": 0.86, "best_keyword_score": 6.2, "keyword_idf_coverage": 0.80},
        },
    )
    assert res_h_good["should_abstain"] is False

"""Unit tests for conversational query rewriting, history management, and groundedness."""

from typing import Any, Dict, List
import pytest
from langchain_core.documents import Document

from app.config import settings
from app.conversation import (
    clean_rewritten_query,
    format_chat_history,
    rewrite_query_for_retrieval,
)
from app.generation import generate_answer


def test_empty_history_returns_original_query_immediately(monkeypatch):
    """Verify that empty or None history returns the original query immediately with zero LLM calls."""
    def mock_llm_fail(*args, **kwargs):
        raise AssertionError("LLM should not be called when history is empty!")

    monkeypatch.setattr("app.conversation.get_rewriter_llm", mock_llm_fail)

    # Empty list
    res1 = rewrite_query_for_retrieval("What is the hardware stipend?", chat_history=[])
    assert res1 == "What is the hardware stipend?"

    # None
    res2 = rewrite_query_for_retrieval("What is the hardware stipend?", chat_history=None)
    assert res2 == "What is the hardware stipend?"


def test_history_with_no_prior_user_returns_original_query(monkeypatch):
    """Verify that history containing only system/assistant messages does not trigger rewriting."""
    def mock_llm_fail(*args, **kwargs):
        raise AssertionError("LLM should not be called when no prior user question exists!")

    monkeypatch.setattr("app.conversation.get_rewriter_llm", mock_llm_fail)

    history = [{"role": "assistant", "content": "Hello! How can I help you?"}]
    res = rewrite_query_for_retrieval("What is the stipend?", chat_history=history)
    assert res == "What is the stipend?"


def test_format_chat_history_sliding_window():
    """Verify format_chat_history formats dialogue and applies sliding window bounds."""
    messages = [
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "Answer 1"},
        {"role": "user", "content": "Question 2"},
        {"role": "assistant", "content": "Answer 2"},
        {"role": "user", "content": "Question 3"},
        {"role": "assistant", "content": "Answer 3"},
    ]

    # Max turns = 2 (should retain last 4 messages = Question 2, Answer 2, Question 3, Answer 3)
    formatted = format_chat_history(messages, max_turns=2)
    assert "Question 1" not in formatted
    assert "Answer 1" not in formatted
    assert "User: Question 2" in formatted
    assert "Assistant: Answer 2" in formatted
    assert "User: Question 3" in formatted
    assert "Assistant: Answer 3" in formatted


def test_follow_up_pronoun_resolution_mocked(monkeypatch):
    """Verify follow-up questions with pronouns ('she', 'her') are rewritten to standalone queries."""
    history = [
        {"role": "user", "content": "Who is the incident commander for security?"},
        {"role": "assistant", "content": "Sarah Chen is the primary security lead and incident commander."},
    ]

    class MockResponse:
        content = "What is Sarah Chen's emergency phone extension?"

    class MockChain:
        def invoke(self, *args, **kwargs):
            return MockResponse()

    monkeypatch.setattr("app.conversation.get_rewriter_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockChain())

    rewritten = rewrite_query_for_retrieval("What is her emergency phone extension?", chat_history=history)
    assert rewritten == "What is Sarah Chen's emergency phone extension?"


def test_clean_rewritten_query_cleaning():
    """Verify prefixes, quotation marks, and bad outputs are cleaned or safely fallen back."""
    # Strip quotes
    assert clean_rewritten_query('"Sarah Chen emergency extension"', "fallback") == "Sarah Chen emergency extension"
    assert clean_rewritten_query("'Sarah Chen emergency extension'", "fallback") == "Sarah Chen emergency extension"

    # Strip prefixes
    assert clean_rewritten_query("Rewritten query: Sarah Chen role", "fallback") == "Sarah Chen role"
    assert clean_rewritten_query("Standalone Search Query: Acme AI Policy", "fallback") == "Acme AI Policy"
    assert clean_rewritten_query("Search Query: Core hours", "fallback") == "Core hours"

    # Safe fallback on empty or too short
    assert clean_rewritten_query("", "original query") == "original query"
    assert clean_rewritten_query("   ", "original query") == "original query"
    assert clean_rewritten_query("a", "original query") == "original query"

    # Safe fallback on excessively long hallucinated text
    long_hallucination = "Word " * 150
    assert clean_rewritten_query(long_hallucination, "original query") == "original query"


def test_ollama_unavailable_query_rewriting_fallback(monkeypatch):
    """Verify that if Ollama is unreachable during rewriting, it falls back to original query gracefully."""
    history = [
        {"role": "user", "content": "Tell me about the leave policy."},
        {"role": "assistant", "content": "Employees have 15 days PTO."},
    ]

    class FailingChain:
        def invoke(self, *args, **kwargs):
            raise ConnectionError("Failed to connect to Ollama at http://localhost:11434")

    monkeypatch.setattr("app.conversation.get_rewriter_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: FailingChain())

    # Should not raise exception, must return original query
    res = rewrite_query_for_retrieval("How many days can I carry over?", chat_history=history)
    assert res == "How many days can I carry over?"


def test_disabled_query_rewriting(monkeypatch):
    """Verify that setting ENABLE_QUERY_REWRITING=False skips rewriting entirely."""
    monkeypatch.setattr(settings, "ENABLE_QUERY_REWRITING", False)

    def mock_llm_fail(*args, **kwargs):
        raise AssertionError("LLM should not be called when rewriting is disabled!")

    monkeypatch.setattr("app.conversation.get_rewriter_llm", mock_llm_fail)

    history = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]
    res = rewrite_query_for_retrieval("What about that?", chat_history=history)
    assert res == "What about that?"


def test_assistant_answers_not_treated_as_source_evidence(monkeypatch):
    """Verify that generation LLM receives ONLY retrieved document chunks as context, never prior conversation turns."""
    # Create mock retrieved chunk from verified document
    doc = Document(
        page_content="Verified document content: Core collaboration window is 10am to 3pm EST.",
        metadata={"source": "policy.pdf", "page": 2, "chunk_id": "policy.pdf_p2_c0"},
    )
    retrieved_chunks = [(doc, 0.35)]

    captured_context = []

    class MockLLMResponse:
        content = "The core collaboration window is 10am to 3pm EST [policy.pdf, p.2]."

    class MockChain:
        def invoke(self, inputs, *args, **kwargs):
            captured_context.append(inputs.get("context", ""))
            return MockLLMResponse()

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockChain())

    # Call generate_answer with retrieved chunks
    generate_answer(
        query="What are the hours?",
        chunks=retrieved_chunks,
        max_distance=0.9,
    )

    assert len(captured_context) == 1
    # Document text MUST be present
    assert "Verified document content: Core collaboration window" in captured_context[0]
    assert "[Document: policy.pdf | Page: 2" in captured_context[0]

    # Verify no ungrounded chat dialogue was injected into document context
    assert "User:" not in captured_context[0]
    assert "Assistant:" not in captured_context[0]

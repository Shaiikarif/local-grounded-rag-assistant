"""Unit tests for citation parsing, source verification, and grounding validation."""

import pytest
from langchain_core.documents import Document

from app.citation_validator import (
    LIMITATION_NOTICE,
    _extract_query_facets,
    parse_inline_citations,
    split_into_claims,
    validate_citations,
)
from app.generation import FALLBACK_MESSAGE, generate_answer, stream_answer


@pytest.fixture
def sample_retrieved_chunks():
    """Fixture providing sample retrieved chunks across two documents."""
    doc1 = Document(
        page_content="Authorized AI tools include Llama 3.2 3B and Qwen 2.5 7B running locally via Ollama.",
        metadata={"source": "ai_policy.pdf", "page": 1, "chunk_id": "ai_policy.pdf_p1_c0"},
    )
    doc2 = Document(
        page_content="The core collaboration hours are between 10:00 AM and 3:00 PM EST.",
        metadata={"source": "ai_policy.pdf", "page": 2, "chunk_id": "ai_policy.pdf_p2_c0"},
    )
    doc3 = Document(
        page_content="Hardware stipend is $1,500 USD for full-time staff.",
        metadata={"source": "hardware_guide.pdf", "page": 1, "chunk_id": "hardware_guide.pdf_p1_c0"},
    )
    return [(doc1, 0.35), (doc2, 0.42), (doc3, 0.50)]


def test_parse_inline_citations_formats():
    """Verify regex correctly parses various citation styles and extracts filenames and page numbers."""
    text = (
        "According to [ai_policy.pdf, p.1], local inference is permitted. "
        "Also see [ai_policy.pdf, page 2] for working hours. "
        "Equipment is covered in [hardware_guide.pdf, p. 1], but check [notes.pdf] as well."
    )
    parsed = parse_inline_citations(text)
    assert len(parsed) == 4

    # 1. [ai_policy.pdf, p.1]
    assert parsed[0]["source"] == "ai_policy.pdf"
    assert parsed[0]["page"] == 1
    assert parsed[0]["has_page"] is True

    # 2. [ai_policy.pdf, page 2]
    assert parsed[1]["source"] == "ai_policy.pdf"
    assert parsed[1]["page"] == 2
    assert parsed[1]["has_page"] is True

    # 3. [hardware_guide.pdf, p. 1]
    assert parsed[2]["source"] == "hardware_guide.pdf"
    assert parsed[2]["page"] == 1
    assert parsed[2]["has_page"] is True

    # 4. [notes.pdf] (missing page)
    assert parsed[3]["source"] == "notes.pdf"
    assert parsed[3]["page"] is None
    assert parsed[3]["has_page"] is False


def test_valid_filename_and_page_citation(sample_retrieved_chunks):
    """Verify that citations matching retrieved chunks are verified as grounded."""
    answer = "Local inference is permitted with open-weight models [ai_policy.pdf, p.1]."
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is True
    assert result["status"] == "verified"
    assert len(result["valid_citations"]) == 1
    assert len(result["invalid_citations"]) == 0
    assert result["valid_citations"][0]["source"] == "ai_policy.pdf"
    assert result["valid_citations"][0]["page"] == 1
    assert result["validated_answer"] == answer


def test_invalid_filename_citation(sample_retrieved_chunks):
    """Verify that citations referencing a non-existent file are caught and rejected."""
    answer = "The policy allows outside models [hallucinated_guide.pdf, p.1]."
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "invalid_citations"
    assert len(result["invalid_citations"]) == 1
    assert result["invalid_citations"][0]["error_type"] == "invalid_source"
    # When all citations are fabricated, safe fallback is returned
    assert result["validated_answer"] == FALLBACK_MESSAGE


def test_invalid_page_number_citation(sample_retrieved_chunks):
    """Verify that citations referencing an unretrieved page number are flagged."""
    answer = "Security contacts are on page 99 [ai_policy.pdf, p.99]."
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "invalid_citations"
    assert len(result["invalid_citations"]) == 1
    assert result["invalid_citations"][0]["error_type"] == "invalid_page"
    assert result["validated_answer"] == FALLBACK_MESSAGE


def test_citation_not_present_in_retrieved_chunks():
    """Verify that citing a real document name that was NOT retrieved in the context is rejected."""
    doc_a = Document(page_content="Content A", metadata={"source": "doc_a.pdf", "page": 1})
    chunks = [(doc_a, 0.3)]

    answer = "According to [doc_b.pdf, p.1], something else happened."
    result = validate_citations(answer, chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "invalid_citations"
    assert result["invalid_citations"][0]["source"] == "doc_b.pdf"
    assert result["validated_answer"] == FALLBACK_MESSAGE


def test_multiple_valid_citations(sample_retrieved_chunks):
    """Verify that answers referencing multiple valid chunks are confirmed."""
    answer = (
        "Engineers can use Llama models [ai_policy.pdf, p.1] during core hours [ai_policy.pdf, p.2]. "
        "Stipends are also provided [hardware_guide.pdf, p.1]."
    )
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is True
    assert result["status"] == "verified"
    assert len(result["valid_citations"]) == 3
    assert len(result["invalid_citations"]) == 0


def test_mixed_valid_and_invalid_citations(sample_retrieved_chunks):
    """Verify that answers with both valid and invalid citations are identified as mixed."""
    answer = (
        "Llama models are allowed [ai_policy.pdf, p.1], but everyone gets $5000 [invented_doc.pdf, p.4]."
    )
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "mixed_citations"
    assert len(result["valid_citations"]) == 1
    assert len(result["invalid_citations"]) == 1
    assert result["valid_citations"][0]["source"] == "ai_policy.pdf"
    assert result["invalid_citations"][0]["source"] == "invented_doc.pdf"


def test_missing_citations_substantive_answer(sample_retrieved_chunks):
    """Verify that generating an answer without citations flags it as missing citations."""
    answer = "Employees must follow all internal security rules and keep workstations secure."
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "missing_citations"
    assert len(result["valid_citations"]) == 0
    assert len(result["invalid_citations"]) == 0


def test_empty_retrieved_context():
    """Verify that an answer generated with empty retrieved context is rejected."""
    answer = "Some factual claim [doc.pdf, p.1]."
    result = validate_citations(answer, retrieved_chunks=[])

    assert result["is_grounded"] is False
    assert result["status"] == "empty_context_unsupported"
    assert result["validated_answer"] == FALLBACK_MESSAGE


def test_unsupported_answer_fallback_handling():
    """Verify standard fallback message passes validation as safe grounded fallback."""
    result = validate_citations(FALLBACK_MESSAGE, retrieved_chunks=[])
    assert result["is_grounded"] is True
    assert result["status"] == "fallback"
    assert result["validated_answer"] == FALLBACK_MESSAGE


def test_streaming_compatibility_with_validation(monkeypatch, sample_retrieved_chunks):
    """Verify streaming generation yields tokens and emits validation metadata on complete event."""
    class MockChunk:
        def __init__(self, text):
            self.content = text

    class MockChain:
        def stream(self, *args, **kwargs):
            yield MockChunk("Local models are allowed ")
            yield MockChunk("[ai_policy.pdf, p.1].")

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockChain())

    events = list(stream_answer("What models?", chunks=sample_retrieved_chunks, max_distance=0.9))

    token_events = [e for e in events if e["type"] == "token"]
    assert len(token_events) == 2
    assert token_events[0]["content"] == "Local models are allowed "
    assert token_events[1]["content"] == "[ai_policy.pdf, p.1]."

    complete_events = [e for e in events if e["type"] == "complete"]
    assert len(complete_events) == 1
    complete = complete_events[0]
    assert "validation" in complete
    assert complete["validation"]["is_grounded"] is True
    assert complete["validation"]["status"] == "verified"
    assert len(complete["validation"]["valid_citations"]) == 1


# ==============================================================================
# Phase 3.1 Hardening Tests: Claim-Level Grounding & Streaming Safety
# ==============================================================================

def test_valid_citation_but_unsupported_factual_claim(sample_retrieved_chunks):
    """Verify that citing a valid file and page with an unsupported claim is caught and reverted."""
    # File ai_policy.pdf, p.1 exists in context, but its content is about local Llama and Qwen models
    answer = "Astronauts must wear spacesuits on Mars [ai_policy.pdf, p.1]."
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "unsupported_claims"
    assert result["validated_answer"] == FALLBACK_MESSAGE
    assert len(result["unsupported_claims"]) == 1
    assert "Astronauts" in result["unsupported_claims"][0]["claim"]
    assert "limitations" in result
    assert result["limitations"] == LIMITATION_NOTICE


def test_multiple_claims_with_different_evidence(sample_retrieved_chunks):
    """Verify multiple distinct claims referencing different retrieved chunks are verified individually."""
    answer = (
        "Authorized AI tools include Llama [ai_policy.pdf, p.1]. "
        "The core collaboration hours are between 10:00 AM and 3:00 PM EST [ai_policy.pdf, p.2]."
    )
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is True
    assert result["status"] == "verified"
    assert len(result["claims"]) == 2
    assert all(c["is_supported"] for c in result["claims"])
    assert len(result["unsupported_claims"]) == 0


def test_partially_supported_answers(sample_retrieved_chunks):
    """Verify that an answer with one supported claim and one unsupported claim is flagged as partial."""
    answer = (
        "Authorized AI tools include Llama [ai_policy.pdf, p.1]. "
        "All engineers receive free rocket fuel [ai_policy.pdf, p.1]."
    )
    result = validate_citations(answer, sample_retrieved_chunks)

    assert result["is_grounded"] is False
    assert result["status"] == "partially_supported"
    assert len(result["claims"]) == 2
    assert len(result["unsupported_claims"]) == 1
    assert "rocket" in result["unsupported_claims"][0]["claim"].lower()
    # In partial answers, answer is preserved with explicit warning
    assert result["validated_answer"] == answer


def test_filenames_containing_spaces():
    """Verify that bracketed citations containing filenames with spaces are parsed and validated."""
    doc = Document(
        page_content="All employees receive 20 days of paid annual vacation.",
        metadata={"source": "Annual Company Policy 2024.pdf", "page": 1, "chunk_id": "policy_c0"},
    )
    chunks = [(doc, 0.25)]

    # Format 1: [Annual Company Policy 2024.pdf, p.1]
    answer1 = "Employees receive 20 days of paid annual vacation [Annual Company Policy 2024.pdf, p.1]."
    result1 = validate_citations(answer1, chunks)
    assert result1["is_grounded"] is True
    assert result1["status"] == "verified"
    assert len(result1["valid_citations"]) == 1
    assert result1["valid_citations"][0]["source"] == "Annual Company Policy 2024.pdf"
    assert result1["valid_citations"][0]["page"] == 1

    # Format 2: [Annual Company Policy 2024.pdf, page 1]
    answer2 = "Employees receive 20 days of paid annual vacation [Annual Company Policy 2024.pdf, page 1]."
    result2 = validate_citations(answer2, chunks)
    assert result2["is_grounded"] is True
    assert result2["status"] == "verified"


def test_invalid_streamed_response_replacement(monkeypatch, sample_retrieved_chunks):
    """Verify that an invalid streamed response is replaced with the safe fallback at end-of-stream."""
    class MockChunk:
        def __init__(self, text):
            self.content = text

    class MockHallucinatingChain:
        def stream(self, *args, **kwargs):
            yield MockChunk("Extraterrestrials founded the company ")
            yield MockChunk("[fabricated_history.pdf, p.99].")

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockHallucinatingChain())

    events = list(stream_answer("Who founded company?", chunks=sample_retrieved_chunks, max_distance=0.9))

    # Tokens streamed during live generation
    streamed_tokens = "".join([e["content"] for e in events if e["type"] == "token"])
    assert "Extraterrestrials" in streamed_tokens

    # Terminal complete event
    complete_events = [e for e in events if e["type"] == "complete"]
    assert len(complete_events) == 1
    comp = complete_events[0]

    # Validated answer must be replaced with FALLBACK_MESSAGE
    assert comp["answer"] == FALLBACK_MESSAGE
    assert comp["raw_streamed_answer"] == streamed_tokens.strip()
    assert comp["answer"] != comp["raw_streamed_answer"]
    assert comp["validation"]["is_grounded"] is False
    assert comp["validation"]["status"] == "invalid_citations"


def test_valid_streaming_response_remains_unchanged(monkeypatch, sample_retrieved_chunks):
    """Verify that a valid streamed response retains its streamed text as the final answer."""
    class MockChunk:
        def __init__(self, text):
            self.content = text

    class MockGroundedChain:
        def stream(self, *args, **kwargs):
            yield MockChunk("Authorized AI tools include Llama ")
            yield MockChunk("[ai_policy.pdf, p.1].")

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockGroundedChain())

    events = list(stream_answer("What tools?", chunks=sample_retrieved_chunks, max_distance=0.9))

    streamed_tokens = "".join([e["content"] for e in events if e["type"] == "token"]).strip()
    comp = [e for e in events if e["type"] == "complete"][0]

    assert comp["answer"] == streamed_tokens
    assert comp["raw_streamed_answer"] == streamed_tokens
    assert comp["validation"]["is_grounded"] is True
    assert comp["validation"]["status"] == "verified"


def test_empty_context_and_safe_fallback_comprehensive():
    """Verify empty context handling and safe fallback processing across multiple scenarios."""
    # 1. Non-empty answer with zero retrieved chunks -> rejected
    ans1 = "The answer is 42 [guide.pdf, p.1]."
    res1 = validate_citations(ans1, retrieved_chunks=[])
    assert res1["is_grounded"] is False
    assert res1["status"] == "empty_context_unsupported"
    assert res1["validated_answer"] == FALLBACK_MESSAGE

    # 2. Safe fallback message with zero chunks -> valid fallback
    res2 = validate_citations(FALLBACK_MESSAGE, retrieved_chunks=[])
    assert res2["is_grounded"] is True
    assert res2["status"] == "fallback"
    assert res2["validated_answer"] == FALLBACK_MESSAGE

    # 3. Empty string -> fallback
    res3 = validate_citations("", retrieved_chunks=[])
    assert res3["is_grounded"] is True
    assert res3["status"] == "fallback"
    assert res3["validated_answer"] == FALLBACK_MESSAGE


# ==============================================================================
# Phase 6.3 Remediation Tests: Normalization, Chunk Refs, Abstention & Config
# ==============================================================================

def test_parse_and_normalize_all_supported_variants():
    """Verify canonical, chunk-suffix, Document-header, and doc-only formats normalize consistently."""
    text = (
        "Claim one [policy.pdf, p.2]. "
        "Claim two [policy.pdf, p.2_c1]. "
        "Claim three [Document: benefits.pdf | Page: 1 | Ref: benefits.pdf_p1_c0]. "
        "Claim four [Document: benefits.pdf, p.2_c0]. "
        "Claim five [notes.pdf]. "
        "Ignore [arbitrary bracket] and [v1.2] and [http://example.com/a.pdf]."
    )
    parsed = parse_inline_citations(text)
    assert len(parsed) == 5

    assert parsed[0]["citation_format"] == "canonical"
    assert parsed[0]["source"] == "policy.pdf"
    assert parsed[0]["page"] == 2
    assert parsed[0]["normalized"] == "[policy.pdf, p.2]"

    assert parsed[1]["citation_format"] == "inline_chunk_suffix"
    assert parsed[1]["source"] == "policy.pdf"
    assert parsed[1]["page"] == 2
    assert parsed[1]["chunk_suffix"] == "c1"
    assert parsed[1]["normalized"] == "[policy.pdf, p.2]"

    assert parsed[2]["citation_format"] == "document_header"
    assert parsed[2]["source"] == "benefits.pdf"
    assert parsed[2]["page"] == 1
    assert parsed[2]["chunk_ref"] == "benefits.pdf_p1_c0"
    assert parsed[2]["normalized"] == "[benefits.pdf, p.1]"

    assert parsed[3]["citation_format"] == "inline_chunk_suffix"
    assert parsed[3]["source"] == "benefits.pdf"
    assert parsed[3]["page"] == 2
    assert parsed[3]["chunk_suffix"] == "c0"
    assert parsed[3]["normalized"] == "[benefits.pdf, p.2]"

    assert parsed[4]["citation_format"] == "document_only"
    assert parsed[4]["source"] == "notes.pdf"
    assert parsed[4]["has_page"] is False


def test_chunk_suffix_and_header_resolution(sample_retrieved_chunks):
    """Verify chunk-suffixed and Document-header variants resolve and pass when chunk_id matches."""
    answer1 = "Authorized AI tools include Llama 3.2 3B [ai_policy.pdf, p.1_c0]."
    res1 = validate_citations(answer1, sample_retrieved_chunks)
    assert res1["is_grounded"] is True
    assert res1["status"] == "verified"
    assert res1["valid_citations"][0]["normalized"] == "[ai_policy.pdf, p.1]"
    assert res1["valid_citations"][0]["chunk_id"] == "ai_policy.pdf_p1_c0"

    answer2 = "[Document: ai_policy.pdf | Page: 2 | Ref: ai_policy.pdf_p2_c0]\nCore collaboration hours are 10:00 AM and 3:00 PM EST."
    res2 = validate_citations(answer2, sample_retrieved_chunks)
    assert res2["is_grounded"] is True
    assert res2["status"] == "verified"
    assert res2["valid_citations"][0]["normalized"] == "[ai_policy.pdf, p.2]"


def test_unknown_chunk_reference_rejected(sample_retrieved_chunks):
    """Verify citations referencing a nonexistent chunk suffix or Ref ID are rejected cleanly."""
    # Page 1 exists (chunk ai_policy.pdf_p1_c0), but _c9 does not
    ans_bad_suffix = "Authorized AI tools include Llama [ai_policy.pdf, p.1_c9]."
    res1 = validate_citations(ans_bad_suffix, sample_retrieved_chunks)
    assert res1["is_grounded"] is False
    assert res1["status"] == "invalid_citations"
    assert res1["invalid_citations"][0]["error_type"] == "unknown_chunk_ref"
    assert res1["validated_answer"] == FALLBACK_MESSAGE

    # Document:header with mismatched/nonexistent Ref
    ans_bad_ref = "Core hours are 10:00 AM [Document: ai_policy.pdf | Page: 2 | Ref: ai_policy.pdf_p2_c99]."
    res2 = validate_citations(ans_bad_ref, sample_retrieved_chunks)
    assert res2["is_grounded"] is False
    assert res2["status"] == "invalid_citations"
    assert res2["invalid_citations"][0]["error_type"] == "unknown_chunk_ref"
    assert res2["validated_answer"] == FALLBACK_MESSAGE


def test_duplicate_citations_deduplicated(sample_retrieved_chunks):
    """Verify duplicate citations (including across different variants) deduplicate cleanly."""
    answer = (
        "Authorized AI tools include Llama [ai_policy.pdf, p.1]. "
        "Ollama runs Llama locally [ai_policy.pdf, p.1]."
    )
    res = validate_citations(answer, sample_retrieved_chunks)
    assert res["is_grounded"] is True
    assert res["status"] == "verified"
    assert len(res["valid_citations"]) == 1
    assert res["valid_citations"][0]["normalized"] == "[ai_policy.pdf, p.1]"


def test_standalone_header_citation_still_verifies_claim_grounding(sample_retrieved_chunks):
    """Ensure a standalone citation header or 'Cite as:' trailer verifies claim grounding cleanly."""
    bad_ans = "[Document: ai_policy.pdf | Page: 1 | Ref: ai_policy.pdf_p1_c0]\nEngineers receive $99,999 lunar bonuses."
    res_bad = validate_citations(bad_ans, sample_retrieved_chunks)
    assert res_bad["is_grounded"] is False
    assert res_bad["status"] == "unsupported_claims"
    assert res_bad["validated_answer"] == FALLBACK_MESSAGE
    assert len(res_bad["unsupported_claims"]) == 1

    good_ans = "Hardware stipend is $1,500 USD for full-time staff [hardware_guide.pdf, p.1].\nCite as: [hardware_guide.pdf, p.1]"
    res_good = validate_citations(good_ans, sample_retrieved_chunks)
    assert res_good["is_grounded"] is True
    assert res_good["status"] == "verified"
    assert res_good["unsupported_claims"] == []


def test_comma_number_normalization_and_paraphrased_abstention():
    """Verify comma-grouped numbers normalize during verification and pure abstention phrases pass as fallback."""
    doc = Document(
        page_content="Each engineer gets a $1500 equipment stipend (up to ,000 emergency fund).",
        metadata={"source": "policy.pdf", "page": 1, "chunk_id": "policy.pdf_p1_c0"},
    )
    chunks = [(doc, 0.2)]

    # "$1,500" must match "1500"
    res_ok = validate_citations("Engineers receive $1,500 stipend [policy.pdf, p.1].", chunks)
    assert res_ok["is_grounded"] is True
    assert res_ok["status"] == "verified"

    # "$10,000" must NOT match ",000"
    res_fake = validate_citations("Emergency fund limit is $10,000 [policy.pdf, p.1].", chunks)
    assert res_fake["is_grounded"] is False
    assert res_fake["status"] == "unsupported_claims"

    # Paraphrased non-factual refusal maps cleanly to fallback
    res_abs = validate_citations(
        "I couldn't find any information regarding employee pet insurance reimbursement in the provided documents.",
        chunks,
    )
    assert res_abs["is_grounded"] is True
    assert res_abs["status"] == "fallback"
    assert res_abs["validated_answer"] == FALLBACK_MESSAGE


def test_abstention_when_relevant_evidence_present_vs_absent(monkeypatch, sample_retrieved_chunks):
    """Test model abstention vs grounded response across evidence-present and evidence-absent mocks."""
    class MockMsg:
        def __init__(self, text):
            self.content = text

    # Case A: Relevant evidence present, mock model falsely abstains -> captured cleanly
    class MockAbstainingChain:
        def invoke(self, *args, **kwargs):
            return MockMsg(FALLBACK_MESSAGE)

    monkeypatch.setattr("app.generation.get_llm", lambda: None)
    monkeypatch.setattr("langchain_core.prompts.ChatPromptTemplate.__or__", lambda self, other: MockAbstainingChain())

    res_abstain = generate_answer("What AI models are allowed?", chunks=sample_retrieved_chunks, max_distance=0.9)
    assert res_abstain["answer"] == FALLBACK_MESSAGE
    assert res_abstain["validation"]["status"] == "fallback"

    # Case B: Relevant evidence absent (distance > max_distance threshold) -> deterministic short-circuit
    high_dist_chunks = [(sample_retrieved_chunks[0][0], 1.45)]
    res_absent = generate_answer("What is the Mars policy?", chunks=high_dist_chunks, max_distance=0.9)
    assert res_absent["short_circuited"] is True
    assert res_absent["answer"] == FALLBACK_MESSAGE


def test_retrieval_top_k_configuration_honored(monkeypatch):
    """Verify retrieve_chunks and generate_answer respect configurable top_k values (3, 5, 6)."""
    seen_ks = []

    def mock_dense(query, candidate_k=8, doc_filter=None, vector_store=None):
        return [
            (Document(page_content=f"Chunk {i}", metadata={"source": "doc.pdf", "page": 1, "chunk_id": f"doc_c{i}"}), 0.1 * i)
            for i in range(1, 8)
        ]

    from app import retrieval
    monkeypatch.setattr(retrieval, "retrieve_dense_candidates", mock_dense)

    for k in (3, 5, 6):
        res = retrieval.retrieve_chunks("test query", top_k=k, retrieval_mode="dense", enable_reranking=False)
        seen_ks.append(len(res))

    assert seen_ks == [3, 5, 6]


def test_live_ollama_citation_contract_if_online():
    """Optional integration smoke test verifying live Ollama obeys citation contract when available."""
    from app.main import check_ollama_health
    ok, _, models = check_ollama_health()
    if not ok or not any(m.startswith("llama3.2:3b") for m in models):
        pytest.skip("Local Ollama llama3.2:3b not running for live smoke test.")

    doc = Document(
        page_content="Section 1: Standard Workstation includes an NVIDIA RTX 3050 GPU with 4GB VRAM.",
        metadata={"source": "sample_company_policy.pdf", "page": 1, "chunk_id": "sample_company_policy.pdf_p1_c0"},
    )
    res = generate_answer(
        "What GPU is included in the standard workstation?",
        chunks=[(doc, 0.2)],
        max_distance=0.9,
    )
    assert res["answer"] != FALLBACK_MESSAGE
    assert res["validation"]["is_grounded"] is True
    assert res["validation"]["status"] == "verified"
    assert len(res["validation"]["valid_citations"]) >= 1


# ==============================================================================
# Phase 6.5 Hardening Tests: Claim-to-Source, Ambiguity, Multi-Source & Completeness
# ==============================================================================

@pytest.fixture
def acme_clean_chunks():
    """Realistic fixture mirroring the 4 clean chunks across both Acme PDFs."""
    policy_p1 = Document(
        page_content=(
            "Acme Technologies - Enterprise AI & Workplace Policy (2026)\n"
            "Section 1: Authorized AI Tools and Data Protection\n"
            "1. Local Inference: Engineers are permitted to use open-weight models (such as Llama 3.2 3B and "
            "Qwen 2.5 7B) running locally on company-issued workstations via Ollama.\n"
            "2. Proprietary Code: Under no circumstances may proprietary codebase snippets or customer PII "
            "be pasted into public, unvetted cloud AI services.\n"
            "Section 2: Engineering Hardware Allocation & Stipend\n"
            "To support local machine learning workflows, engineering staff receive:\n"
            "- Standard Issue Workstation: Dell XPS or ThinkPad equipped with an NVIDIA RTX 3050 GPU (4GB VRAM).\n"
            "- Home Office Stipend: Each full-time engineer is granted a one-time reimbursement of $1,500 USD "
            "for monitors, ergonomic seating, and noise-canceling headphones.\n"
            "- GPU Cloud Credits: Projects requiring training runs exceeding 8GB VRAM must request cloud "
            "compute credits via the DevOps portal."
        ),
        metadata={"source": "sample_company_policy.pdf", "page": 1, "chunk_id": "sample_company_policy.pdf_p1_c0"},
    )
    policy_p2 = Document(
        page_content=(
            "Acme Technologies - Enterprise AI & Workplace Policy (2026)\n"
            "Section 3: Remote Work Schedule & Core Collaboration Windows\n"
            "- Core Collaboration Hours: All team members must be reachable on Slack between 10:00 AM and 3:00 PM EST.\n"
            "- Daily Standup: 15-minute daily sync at 10:30 AM EST Monday through Thursday.\n"
            "- Vacation & Leave: Paid time off (PTO) requests exceeding 3 consecutive days must be submitted "
            "at least two weeks in advance through BambooHR.\n"
            "Section 4: Incident Response\n"
            "- Incident Commander: Sarah Chen, reachable at ext. 4402."
        ),
        metadata={"source": "sample_company_policy.pdf", "page": 2, "chunk_id": "sample_company_policy.pdf_p2_c0"},
    )
    benefits_p1 = Document(
        page_content=(
            "Acme Technologies - Employee Benefits & Compensation Guide (2026)\n"
            "Section 1: Retirement & 401(k) Matching Program\n"
            "- Company Match: Acme matches 100% of employee salary deferrals up to 5% of annual base salary.\n"
            "- Plan Administrator: The 401(k) portfolio is managed through Fidelity Investments with access to index "
            "funds and target-date portfolios.\n"
            "Section 2: Health, Dental, and Vision Insurance Plans\n"
            "- Medical Coverage: Two plan options (High Deductible HSA-eligible plan and PPO Premier) administered "
            "by BlueCross BlueShield. The annual individual deductible is $500 for PPO and $1,500 for HSA.\n"
            "- Vision Hardware: $300 annual reimbursement allowance for prescription eyeglasses or contact lenses."
        ),
        metadata={"source": "sample_benefits_guide.pdf", "page": 1, "chunk_id": "sample_benefits_guide.pdf_p1_c0"},
    )
    benefits_p2 = Document(
        page_content=(
            "Acme Technologies - Employee Benefits & Compensation Guide (2026)\n"
            "Section 3: Parental & Family Support Leave\n"
            "- Primary & Secondary Caregiver Leave: 16 weeks of fully paid parental leave.\n"
            "- Phased Return: Return at 80% schedule for the first 4 weeks while receiving 100% standard salary.\n"
            "- Childcare Emergency Fund: Reimbursement of up to $1,000 annually for emergency backup child or elder care.\n"
            "Section 4: Wellness Stipend & Commuter Subsidies\n"
            "- Annual Wellness Stipend: $600 annual wellness credit disbursed in $150 quarterly installments."
        ),
        metadata={"source": "sample_benefits_guide.pdf", "page": 2, "chunk_id": "sample_benefits_guide.pdf_p2_c0"},
    )
    return [
        (policy_p1, 0.25),
        (policy_p2, 0.30),
        (benefits_p1, 0.28),
        (benefits_p2, 0.32),
    ]


def test_same_number_different_meaning_across_documents(acme_clean_chunks):
    """CONV-A Turn 1 regression: $1,500 home office stipend must NOT verify when cited to $1,500 HSA page."""
    wrong_source_ans = (
        "According to the provided Context, the annual home office stipend for full-time engineers "
        "is $1,500 USD [sample_benefits_guide.pdf, p.1]."
    )
    res_bad = validate_citations(wrong_source_ans, acme_clean_chunks)
    assert res_bad["is_grounded"] is False
    assert res_bad["claim_to_source_verified"] is False
    assert res_bad["status"] == "unsupported_claims"
    assert res_bad["validated_answer"] == FALLBACK_MESSAGE
    assert res_bad["raw_answer"] == wrong_source_ans

    right_source_ans = (
        "The one-time home office stipend for full-time engineers is $1,500 USD "
        "[sample_company_policy.pdf, p.1]."
    )
    res_good = validate_citations(right_source_ans, acme_clean_chunks)
    assert res_good["is_grounded"] is True
    assert res_good["claim_to_source_verified"] is True
    assert res_good["status"] == "verified"


def test_comparative_entity_value_swap_on_same_page(acme_clean_chunks):
    """Detect when PPO ($500) vs HSA ($1,500) values are swapped within one source sentence."""
    swapped = "The annual individual deductible for the PPO Premier plan is $1,500 [sample_benefits_guide.pdf, p.1]."
    res_swap = validate_citations(swapped, acme_clean_chunks)
    assert res_swap["is_grounded"] is False
    assert res_swap["claim_to_source_verified"] is False
    assert res_swap["status"] == "unsupported_claims"

    accurate = "The annual individual deductible is $500 for PPO Premier [sample_benefits_guide.pdf, p.1]."
    res_ok = validate_citations(accurate, acme_clean_chunks)
    assert res_ok["is_grounded"] is True
    assert res_ok["status"] == "verified"


def test_multi_bullet_footer_across_multiple_documents_rejected(acme_clean_chunks):
    """TC-AMB-02 regression: multi-source bullets using one shared footer citation must NOT pass verified."""
    ans = (
        "Acme Technologies has the following policies regarding leave and time off:\n\n"
        "- Primary & Secondary Caregiver Leave: 16 weeks of fully paid parental leave.\n"
        "- Childcare Emergency Fund: Reimbursement of up to $1,000 annually for emergency care.\n"
        "- Vacation & Leave: Paid time off (PTO) requests exceeding 3 consecutive days must be submitted "
        "at least two weeks in advance through BambooHR.\n\n"
        "Cite as: [sample_benefits_guide.pdf, p.2]"
    )
    res = validate_citations(ans, acme_clean_chunks)
    assert res["is_grounded"] is False
    assert res["claim_to_source_verified"] is False
    assert res["status"] == "partially_supported"
    assert len(res["unsupported_claims"]) >= 1
    assert any("BambooHR" in u["claim"] for u in res["unsupported_claims"])


def test_multi_document_and_multi_page_inline_verified(acme_clean_chunks):
    """Multi-page and multi-document answers verify cleanly when each claim cites its true excerpt."""
    multi_doc = (
        "Engineers receive a $1,500 USD home office reimbursement [sample_company_policy.pdf, p.1], "
        "and full-time staff receive a $600 annual wellness credit [sample_benefits_guide.pdf, p.2]."
    )
    res_md = validate_citations(multi_doc, acme_clean_chunks)
    assert res_md["is_grounded"] is True
    assert res_md["status"] == "verified"
    assert len(res_md["valid_citations"]) == 2
    assert res_md["claim_to_source_verified"] is True

    multi_page = (
        "Core Collaboration Hours are 10:00 AM to 3:00 PM EST [sample_company_policy.pdf, p.2], "
        "and GPU workloads exceeding 8GB VRAM request credits via the DevOps portal [sample_company_policy.pdf, p.1]."
    )
    res_mp = validate_citations(multi_page, acme_clean_chunks)
    assert res_mp["is_grounded"] is True
    assert res_mp["status"] == "verified"
    assert {(c["source"], c["page"]) for c in res_mp["valid_citations"]} == {
        ("sample_company_policy.pdf", 1),
        ("sample_company_policy.pdf", 2),
    }


def test_correct_facts_with_wrong_page_citation_rejected(acme_clean_chunks):
    """Fact ($300 vision allowance) from page 1 cited as page 2 must fail claim-to-source check."""
    wrong_page = (
        "The vision hardware prescription eyeglasses reimbursement allowance is $300 annually "
        "[sample_benefits_guide.pdf, p.2]."
    )
    res = validate_citations(wrong_page, acme_clean_chunks)
    assert res["is_grounded"] is False
    assert res["status"] == "unsupported_claims"
    assert res["validated_answer"] == FALLBACK_MESSAGE


def test_incomplete_or_contradicted_negative_claim_caught(acme_clean_chunks):
    """TC-MD-03 regression: claiming VRAM limits are unstated when p.1 specifies 4GB VRAM must fail."""
    query = (
        "What are the local VRAM hardware limits on company laptops compared to "
        "the threshold for requesting cloud compute credits?"
    )
    incomplete_ans = (
        "Open-weight local models like Llama 3.2 3B and Qwen 2.5 7B are permitted via Ollama "
        "[sample_company_policy.pdf, p.1]. However, the document does not explicitly state the local "
        "VRAM hardware limits on company laptops.\n\n"
        "Training runs exceeding 8GB VRAM must request cloud compute credits via the DevOps portal "
        "[sample_company_policy.pdf, p.1]."
    )
    res = validate_citations(incomplete_ans, acme_clean_chunks, query=query)
    assert res["is_grounded"] is False
    assert res["claim_completeness_verified"] is False
    assert res["status"] == "partially_supported"
    assert len(res["incomplete_claims"]) >= 1
    assert len(res["evidence_used"]) >= 1

    # Complete answer stating 4GB VRAM and >8GB DevOps portal passes cleanly
    complete_ans = (
        "Standard workstations include an NVIDIA RTX 3050 GPU with 4GB VRAM [sample_company_policy.pdf, p.1], "
        "while training runs exceeding 8GB VRAM must request cloud compute credits via the DevOps portal "
        "[sample_company_policy.pdf, p.1]."
    )
    res_ok = validate_citations(complete_ans, acme_clean_chunks, query=query)
    assert res_ok["is_grounded"] is True
    assert res_ok["claim_completeness_verified"] is True
    assert res_ok["status"] == "verified"


def test_uncited_additional_claim_prevents_verified_status(acme_clean_chunks):
    """An uncited factual claim appended to an otherwise cited sentence must NOT pass verified."""
    mixed_uncited = (
        "Engineers may run Llama 3.2 3B locally via Ollama [sample_company_policy.pdf, p.1]. "
        "Every full-time engineer also receives a free electric sports car."
    )
    res = validate_citations(mixed_uncited, acme_clean_chunks)
    assert res["is_grounded"] is False
    assert res["status"] == "partially_supported"
    assert res["claim_completeness_verified"] is False
    assert len(res["uncited_claims"]) == 1
    assert "sports car" in res["uncited_claims"][0]["claim"]


def test_same_source_multi_bullet_footer_and_bad_bullet_rejected(acme_clean_chunks):
    """Single-source bullet list footer verifies valid items cleanly and catches ungrounded bullets."""
    good_footer = (
        "According to the policy, the home office stipend can be used to purchase:\n\n"
        "- Monitors\n"
        "- Ergonomic seating\n"
        "- Noise-canceling headphones\n\n"
        "Cite as: [sample_company_policy.pdf, p.1]"
    )
    res_good = validate_citations(good_footer, acme_clean_chunks)
    assert res_good["is_grounded"] is True
    assert res_good["status"] == "verified"

    bad_footer = (
        "The home office stipend covers:\n\n"
        "- Monitors\n"
        "- Yacht rentals and platinum watches\n\n"
        "Cite as: [sample_company_policy.pdf, p.1]"
    )
    res_bad = validate_citations(bad_footer, acme_clean_chunks)
    assert res_bad["is_grounded"] is False
    assert res_bad["status"] == "partially_supported"


def test_legitimate_partial_disclosure_allowed_when_absent_from_context(acme_clean_chunks):
    """If a requested second detail genuinely does not exist in context, disclosing absence passes."""
    q = "What is the workstation GPU VRAM, and what is the CEO's personal email?"
    ans = (
        "The standard workstation includes an NVIDIA RTX 3050 GPU with 4GB VRAM [sample_company_policy.pdf, p.1]. "
        "The documents do not mention the CEO's personal email."
    )
    res = validate_citations(ans, acme_clean_chunks, query=q)
    assert res["is_grounded"] is True
    assert res["status"] == "verified"


def test_abbreviation_wrapped_pdf_lines_and_identifier_numbers():
    """Verify ext. abbreviation splitting, PDF line-wrap reconstruction, 401(k)/point-N, and title year (2026)."""
    wrapped_policy = Document(
        page_content=(
            "Acme Technologies - Enterprise AI & Workplace Policy (2026)\n"
            "Section 1: Authorized AI Tools and Data Protection\n"
            "1. Local Inference: Engineers use Llama 3.2 3B.\n"
            "2. Proprietary Code: Under no circumstances may proprietary codebase snippets or customer PII "
            "be pasted into public, unvetted cloud AI services.\n"
            "Section 2: Engineering Hardware Allocation & Stipend\n"
            "- Standard Issue Workstation: Dell XPS or ThinkPad equipped with an NVIDIA RTX 3050 GPU\n"
            "(4GB VRAM), 16 GB DDR5 RAM, and 512 GB NVMe SSD.\n"
            "Section 4: Incident Response\n"
            "- Incident Commander: Sarah Chen (VP of Information Security), reachable at ext. 4402."
        ),
        metadata={"source": "sample_company_policy.pdf", "page": 1, "chunk_id": "sample_company_policy.pdf_p1_c0"},
    )
    benefits_p1 = Document(
        page_content=(
            "Acme Technologies - Employee Benefits & Compensation Guide (2026)\n"
            "Section 1: Retirement & 401(k) Matching Program\n"
            "Full-time employees are eligible for the Acme 401(k) retirement savings plan.\n"
            "- Company Match: Acme matches 100% of employee salary deferrals up to 5% of annual base salary.\n"
            "- Plan Administrator: Portfolio managed through Fidelity Investments."
        ),
        metadata={"source": "sample_benefits_guide.pdf", "page": 1, "chunk_id": "sample_benefits_guide.pdf_p1_c0"},
    )
    chunks = [(wrapped_policy, 0.2), (benefits_p1, 0.25)]

    # ext. 4402 must not split into an uncited "4402." fragment
    ans_ext = (
        "Incident Commander is Sarah Chen (VP of Information Security), reachable at ext. 4402 "
        "[sample_company_policy.pdf, p.1]."
    )
    res_ext = validate_citations(ans_ext, chunks)
    assert res_ext["is_grounded"] is True
    assert res_ext["status"] == "verified"

    # Wrapped GPU (4GB VRAM) across PDF line break must stay linked to workstation line
    ans_gpu = (
        "The standard issue engineering workstation includes an NVIDIA RTX 3050 GPU with 4GB VRAM "
        "[sample_company_policy.pdf, p.1]."
    )
    res_gpu = validate_citations(ans_gpu, chunks)
    assert res_gpu["is_grounded"] is True
    assert res_gpu["status"] == "verified"

    # 401(k) code identifier + (2026) document title year + Section 1, point 2 ordinal
    ans_401k = (
        "According to the Acme Technologies - Employee Benefits & Compensation Guide (2026), "
        "the Acme 401(k) company matching percentage is 100% of employee salary deferrals up to 5% "
        "of annual base salary [sample_benefits_guide.pdf, p.1]."
    )
    res_401k = validate_citations(ans_401k, chunks)
    assert res_401k["is_grounded"] is True
    assert res_401k["status"] == "verified"

    ans_point = (
        "According to Section 1, point 2, proprietary codebase snippets or customer PII must not be "
        "pasted into public, unvetted cloud AI services [sample_company_policy.pdf, p.1]."
    )
    res_point = validate_citations(ans_point, chunks)
    assert res_point["is_grounded"] is True
    assert res_point["status"] == "verified"

    # Fabricated year (2025) must STILL be rejected!
    ans_bad_year = (
        "According to the Guide (2025), the Acme 401(k) portfolio is managed through Fidelity Investments "
        "[sample_benefits_guide.pdf, p.1]."
    )
    res_bad_year = validate_citations(ans_bad_year, chunks)
    assert res_bad_year["is_grounded"] is False
    assert res_bad_year["status"] == "unsupported_claims"


def test_paraphrased_context_excerpts_abstention_and_scope_closure(acme_clean_chunks):
    """Verify full-answer 'Context excerpts provided' abstention and trailing 'additional information' closure."""
    res_abs = validate_citations(
        "I couldn't find any information on the Context excerpts provided about a monthly stipend for EV charging.",
        acme_clean_chunks,
    )
    assert res_abs["is_grounded"] is True
    assert res_abs["status"] == "fallback"
    assert res_abs["validated_answer"] == FALLBACK_MESSAGE

    ans_closure = (
        "Full-time staff receive 16 weeks of fully paid parental leave [sample_benefits_guide.pdf, p.2].\n\n"
        "I couldn't find any additional information on this topic."
    )
    res_cls = validate_citations(ans_closure, acme_clean_chunks)
    assert res_cls["is_grounded"] is True
    assert res_cls["status"] == "verified"


def test_mid_answer_standalone_header_does_not_misattribute_prior_section(acme_clean_chunks):
    """Standalone header mid-answer must not be treated as a retroactive footer for the previous document."""
    mixed_headers = (
        "[sample_benefits_guide.pdf, p.2]\n"
        "Primary & Secondary Caregiver Leave: 16 weeks of fully paid parental leave.\n"
        "Phased Return: 80% schedule for first 4 weeks.\n\n"
        "[sample_company_policy.pdf, p.2]\n"
        "Core Collaboration Hours: 10:00 AM to 3:00 PM EST."
    )
    res = validate_citations(mixed_headers, acme_clean_chunks)
    # Phased Return line lacked its own inline citation, while parental leave was not poisoned by [policy, p.2]
    assert not any(
        u.get("status") == "wrong_source" and "Caregiver Leave" in u.get("claim", "")
        for u in res["unsupported_claims"]
    )
    assert len(res["uncited_claims"]) >= 1


def test_time_range_not_falsely_flagged_as_numeric_swap(acme_clean_chunks):
    """'between 10:00 AM and 3:00 PM EST' on page 2 must not cause a false swap on 10:30 AM Daily Standup."""
    policy_p2_full = Document(
        page_content=(
            "Section 3: Remote Work Schedule & Core Collaboration Windows\n"
            "- Core Collaboration Hours: All team members must be reachable on Slack and available for "
            "meetings between 10:00 AM and 3:00 PM Eastern Standard Time (EST).\n"
            "- Daily Standup: Engineering teams hold a 15-minute daily sync at 10:30 AM EST from Monday "
            "through Thursday. Fridays are designated 'No-Meeting Focus Days'."
        ),
        metadata={"source": "sample_company_policy.pdf", "page": 2, "chunk_id": "sample_company_policy.pdf_p2_c0"},
    )
    ans = (
        "Core Collaboration Hours are between 10:00 AM and 3:00 PM EST [sample_company_policy.pdf, p.2].\n"
        "Daily Standup sessions are held at 10:30 AM EST from Monday through Thursday "
        "[sample_company_policy.pdf, p.2]."
    )
    res = validate_citations(ans, [(policy_p2_full, 0.2)])
    assert res["is_grounded"] is True
    assert res["status"] == "verified"
    assert res["unsupported_claims"] == []


# ==============================================================================
# Phase 6.6 Hardening Tests: Dual-Number Swaps, Synonyms & Answer Completeness
# ==============================================================================

def test_dual_number_and_entity_association_correct_vs_reversed(acme_clean_chunks):
    """TC-AMB-01 regression: reversed dual numbers ($1,500 PPO and $500 HSA) must fail claim association."""
    # Correct comparative association
    correct_ans = (
        "The annual individual deductible is $500 for PPO and $1,500 for HSA "
        "[sample_benefits_guide.pdf, p.1]."
    )
    res_ok = validate_citations(correct_ans, acme_clean_chunks)
    assert res_ok["is_grounded"] is True
    assert res_ok["claim_to_source_verified"] is True
    assert res_ok["status"] == "verified"

    # Reversed comparative association in single sentence
    reversed_single = (
        "The annual individual deductible is $1,500 for PPO and $500 for HSA "
        "[sample_benefits_guide.pdf, p.1]."
    )
    res_rev = validate_citations(reversed_single, acme_clean_chunks)
    assert res_rev["is_grounded"] is False
    assert res_rev["claim_to_source_verified"] is False
    assert res_rev["status"] == "unsupported_claims"
    assert res_rev["validated_answer"] == FALLBACK_MESSAGE

    # Reversed inside Bullet 5 of a multi-bullet TC-AMB-01 style answer (even with valid bullets 1-4 & closure note)
    tc_amb_01_reversed = (
        "Acme provides the following stipends and financial allowances:\n\n"
        "* Annual Wellness Stipend: Full-time employees receive a $600 annual wellness credit disbursed in $150 quarterly installments [sample_benefits_guide.pdf, p.2].\n"
        "* Home Office Stipend: Each full-time engineer gets a one-time reimbursement of $1,500 USD [sample_company_policy.pdf, p.1].\n"
        "* Childcare Emergency Fund: Reimbursement of up to $1,000 annually [sample_benefits_guide.pdf, p.2].\n"
        "* Health Savings Account (HSA) deductibles: $1,500 for PPO and $500 for HSA [sample_benefits_guide.pdf, p.1].\n\n"
        "Note: I couldn't find information on other stipends or financial allowances provided by Acme to employees."
    )
    res_amb01 = validate_citations(tc_amb_01_reversed, acme_clean_chunks)
    assert res_amb01["is_grounded"] is False
    assert res_amb01["claim_to_source_verified"] is False
    assert res_amb01["status"] == "partially_supported"
    assert any("1,500" in u.get("claim", "") and "PPO" in u.get("claim", "") for u in res_amb01["unsupported_claims"])

    # Parallel order reversal ("for PPO and HSA, deductibles are $1,500 and $500")
    parallel_rev = (
        "For PPO and HSA plans, the annual deductibles are $1,500 and $500 respectively "
        "[sample_benefits_guide.pdf, p.1]."
    )
    res_par_rev = validate_citations(parallel_rev, acme_clean_chunks)
    assert res_par_rev["is_grounded"] is False
    assert res_par_rev["claim_to_source_verified"] is False

    # Ambiguous disjunction ("either $500 or $1,500") marked uncertain/partial, NEVER verified
    ambig = (
        "The PPO and HSA plans both carry deductibles of either $500 or $1,500 "
        "[sample_benefits_guide.pdf, p.1]."
    )
    res_ambig = validate_citations(ambig, acme_clean_chunks)
    assert res_ambig["is_grounded"] is False
    assert res_ambig["claim_to_source_verified"] is False
    assert res_ambig["status"] == "partially_supported"


def test_unrelated_numbers_in_one_sentence_and_multi_bullet_values():
    """Legitimate answers with multiple unrelated numbers (percentages, dates, times, currency) verify,
    while reversed percentages, dates, times, or cross-bullet numbers are caught cleanly."""
    rich_doc = Document(
        page_content=(
            "Section 1: Leave & Timeline\n"
            "- Phased Return: Returning at 80% schedule for the first 4 weeks while receiving 100% standard salary.\n"
            "- Daily Standup: Engineering teams hold a 15-minute daily sync at 10:30 AM EST from Monday through Thursday.\n"
            "- Security Contact: Notify SOC within 2 hours of detection, and contact Sarah Chen at ext. 4402.\n"
            "- Release Dates: Internal audit completed on 2026-01-15, and annual review runs on 2026-06-30.\n"
            "- Hardware & Cloud: Workstations include 4GB VRAM, and training runs exceeding 8GB VRAM require DevOps portal credits."
        ),
        metadata={"source": "policy_ext.pdf", "page": 1, "chunk_id": "policy_ext.pdf_p1_c0"},
    )
    chunks = [(rich_doc, 0.2)]

    # Valid sentence combining two unrelated numbers across different bullets
    valid_multi = (
        "Notify SOC within 2 hours of detection, and Sarah Chen is reachable at ext. 4402 "
        "[policy_ext.pdf, p.1]."
    )
    res_valid = validate_citations(valid_multi, chunks)
    assert res_valid["is_grounded"] is True
    assert res_valid["status"] == "verified"

    # Valid percentages + dates
    valid_pct_date = (
        "Employees elect an 80% schedule for 4 weeks while receiving 100% standard salary [policy_ext.pdf, p.1].\n"
        "Internal audit completed on 2026-01-15, and annual review runs on 2026-06-30 [policy_ext.pdf, p.1]."
    )
    res_pd = validate_citations(valid_pct_date, chunks)
    assert res_pd["is_grounded"] is True
    assert res_pd["status"] == "verified"

    # Reversed percentages ("100% schedule for 4 weeks while receiving 80% salary")
    swapped_pct = (
        "Employees elect a 100% schedule for 4 weeks while receiving 80% standard salary "
        "[policy_ext.pdf, p.1]."
    )
    res_swp_pct = validate_citations(swapped_pct, chunks)
    assert res_swp_pct["is_grounded"] is False
    assert res_swp_pct["claim_to_source_verified"] is False

    # Reversed dates ("Internal audit on 2026-06-30, and annual review on 2026-01-15")
    swapped_date = (
        "Internal audit completed on 2026-06-30, and annual review runs on 2026-01-15 "
        "[policy_ext.pdf, p.1]."
    )
    res_swp_date = validate_citations(swapped_date, chunks)
    assert res_swp_date["is_grounded"] is False
    assert res_swp_date["claim_to_source_verified"] is False

    # Reversed cross-bullet VRAM values ("Workstations include 8GB VRAM, and training runs >4GB VRAM")
    swapped_cross_bullet = (
        "Workstations include 8GB VRAM, and training runs exceeding 4GB VRAM require DevOps portal credits "
        "[policy_ext.pdf, p.1]."
    )
    res_cb = validate_citations(swapped_cross_bullet, chunks)
    assert res_cb["is_grounded"] is False
    assert res_cb["claim_to_source_verified"] is False


def test_query_facet_synonyms_vs_non_equivalent_and_bad_synonyms(acme_clean_chunks):
    """TC-AMB-04 & facet extraction: synonymous doublets stay unified; non-equivalent attributes stay split;
    incorrect domain synonyms (HSA medical vs retirement savings) must NOT pass completeness."""
    # 1. 'savings and retirement plans' is a synonymous doublet -> 1 unified facet
    facets_syn = _extract_query_facets("Who manages employee savings and retirement plans?")
    assert len(facets_syn) == 1

    # Valid equivalent answer using "401(k) portfolio" + "Fidelity Investments" passes cleanly
    ans_tc_amb_04 = "The 401(k) portfolio is managed through Fidelity Investments [sample_benefits_guide.pdf, p.1]."
    res_syn_ok = validate_citations(
        ans_tc_amb_04,
        acme_clean_chunks,
        query="Who manages employee savings and retirement plans?",
    )
    assert res_syn_ok["is_grounded"] is True
    assert res_syn_ok["claim_completeness_verified"] is True
    assert res_syn_ok["status"] == "verified"

    # 2. Incorrect synonym test: answering Health Savings Account (HSA) medical administrator
    #    must NOT satisfy a query about retirement savings plan management
    ans_wrong_syn = (
        "Health Savings Account medical coverage is administered by BlueCross BlueShield "
        "[sample_benefits_guide.pdf, p.1]."
    )
    res_bad_syn = validate_citations(
        ans_wrong_syn,
        acme_clean_chunks,
        query="Who manages employee savings and retirement plans?",
    )
    assert res_bad_syn["is_grounded"] is False
    assert res_bad_syn["claim_completeness_verified"] is False
    assert res_bad_syn["status"] == "partially_supported"

    # 3. Non-equivalent concepts ("health insurance and retirement plans") split into 2 facets
    facets_two = _extract_query_facets("Who manages employee health insurance and retirement plans?")
    assert len(facets_two) == 2

    # Answering only retirement plans leaves health insurance missing -> partially_supported
    res_partial_two = validate_citations(
        ans_tc_amb_04,
        acme_clean_chunks,
        query="Who manages employee health insurance and retirement plans?",
    )
    assert res_partial_two["is_grounded"] is False
    assert res_partial_two["claim_completeness_verified"] is False
    assert res_partial_two["status"] == "partially_supported"


def test_answer_completeness_single_and_multi_facet_omissions(acme_clean_chunks):
    """TC-CONV-01 & compound omissions: omitting requested location ('company engineering registry') or
    a second requested attribute prevents verified status while preserving safe partial text."""
    policy_p1_registry = Document(
        page_content=(
            "Acme Technologies - Enterprise AI & Workplace Policy (2026)\n"
            "Section 1: Authorized AI Tools and Data Protection\n"
            "1. Local Inference: Engineers are permitted to use open-weight models (such as Llama 3.2 3B and "
            "Qwen 2.5 7B) running locally on company-issued workstations via Ollama.\n"
            "3. Model Auditing: Local models must be logged in the company engineering registry and kept "
            "up-to-date with security patches."
        ),
        metadata={"source": "sample_company_policy.pdf", "page": 1, "chunk_id": "sample_company_policy.pdf_p1_c0"},
    )
    chunks_with_reg = [(policy_p1_registry, 0.2)] + acme_clean_chunks[1:]

    # TC-CONV-01 omission: omits 'company engineering registry'
    ans_missing_reg = (
        "Engineers must log and audit locally open-weight models such as Llama 3.2 3B and Qwen 2.5 7B "
        "[sample_company_policy.pdf, p.1]."
    )
    for q_variant in (
        "Where must they be logged and audited?",
        "Where must open-weight AI models be logged and audited?",
    ):
        res_inc = validate_citations(ans_missing_reg, chunks_with_reg, query=q_variant)
        assert res_inc["is_grounded"] is False
        assert res_inc["claim_completeness_verified"] is False
        assert res_inc["status"] == "partially_supported"
        # Safe partial answer text is preserved alongside diagnostic warning
        assert res_inc["validated_answer"] == ans_missing_reg
        assert len(res_inc["incomplete_claims"]) >= 1

    # Complete TC-CONV-01 answer naming 'company engineering registry' verifies cleanly
    ans_complete_reg = (
        "Local open-weight models such as Llama 3.2 3B and Qwen 2.5 7B must be logged in the "
        "company engineering registry [sample_company_policy.pdf, p.1]."
    )
    res_ok = validate_citations(
        ans_complete_reg,
        chunks_with_reg,
        query="Where must open-weight AI models be logged and audited?",
    )
    assert res_ok["is_grounded"] is True
    assert res_ok["claim_completeness_verified"] is True
    assert res_ok["status"] == "verified"

    # Compound facet omission (missing VRAM capacity when asking GPU model and VRAM capacity)
    ans_no_vram = (
        "The standard issue workstation includes an NVIDIA RTX 3050 GPU "
        "[sample_company_policy.pdf, p.1]."
    )
    res_no_vram = validate_citations(
        ans_no_vram,
        acme_clean_chunks,
        query="What GPU model and VRAM capacity is included in the standard workstation?",
    )
    assert res_no_vram["is_grounded"] is False
    assert res_no_vram["claim_completeness_verified"] is False
    assert res_no_vram["status"] == "partially_supported"
    assert res_no_vram["validated_answer"] == ans_no_vram

    # Complete compound answer passes cleanly
    ans_full_gpu = (
        "The standard workstation includes an NVIDIA RTX 3050 GPU with 4GB VRAM "
        "[sample_company_policy.pdf, p.1]."
    )
    res_full_gpu = validate_citations(
        ans_full_gpu,
        acme_clean_chunks,
        query="What GPU model and VRAM capacity is included in the standard workstation?",
    )
    assert res_full_gpu["is_grounded"] is True
    assert res_full_gpu["claim_completeness_verified"] is True
    assert res_full_gpu["status"] == "verified"


def test_code_identifier_and_stem_collision_live_regressions(acme_clean_chunks):
    """CONV-A Turn 4 (401(k) + 100% vesting) and TC-MD-04 (transit vs transition) must verify cleanly."""
    benefits_p1_vest = Document(
        page_content=(
            "Acme Technologies - Employee Benefits & Compensation Guide (2026)\n"
            "Section 1: Retirement & 401(k) Matching Program\n"
            "Full-time employees are eligible for the Acme 401(k) retirement savings plan starting on their first day.\n"
            "- Company Match: Acme matches 100% of employee salary deferrals up to 5% of annual base salary.\n"
            "- Vesting Schedule: Employer matching contributions vest immediately upon deposit (100% immediate vesting)."
        ),
        metadata={"source": "sample_benefits_guide.pdf", "page": 1, "chunk_id": "sample_benefits_guide.pdf_p1_c0"},
    )
    benefits_p2_transit = Document(
        page_content=(
            "Acme Technologies - Employee Benefits & Compensation Guide (2026)\n"
            "Section 3: Parental & Family Support Leave\n"
            "Acme is committed to supporting expanding families with inclusive parental leave benefits:\n"
            "- Phased Return: Employees may elect a phased transition returning at 80% schedule for the first 4 weeks.\n"
            "Section 4: Wellness Stipend & Commuter Subsidies\n"
            "- Commuter Transit Pass: Pre-tax transit subsidy of up to $280 monthly for train, bus, and vanpool\n"
            "commuters attending the downtown hub."
        ),
        metadata={"source": "sample_benefits_guide.pdf", "page": 2, "chunk_id": "sample_benefits_guide.pdf_p2_c0"},
    )
    policy_p2 = acme_clean_chunks[1][0]
    chunks = [(policy_p2, 0.2), (benefits_p1_vest, 0.22), (benefits_p2_transit, 0.24)]

    # 1. CONV-A T4: '401(k)' program code must not trigger a cross-bullet numeric swap against '100%'
    ans_vest = (
        "According to [sample_benefits_guide.pdf, p.1], the 401(k) contributions vest "
        "immediately upon deposit, with 100% immediate vesting."
    )
    res_vest = validate_citations(ans_vest, chunks, query="When do 401(k) contributions vest?")
    assert res_vest["is_grounded"] is True
    assert res_vest["claim_to_source_verified"] is True
    assert res_vest["status"] == "verified"

    # 2. TC-MD-04: 'transit/commuting' must rank Section 4 above Section 3 ('transition'/'committed')
    q_md4 = (
        "At what time does the daily engineering standup meet, and what is the transit "
        "subsidy for commuting into the office?"
    )
    ans_md4 = (
        "According to [sample_company_policy.pdf, p.2], the daily engineering standup meets at 10:30 AM EST "
        "from Monday through Thursday.\n\n"
        "The pre-tax transit subsidy for commuting into the office is up to $280 monthly for train, bus, and "
        "vanpool commuters attending the downtown hub, as stated in [sample_benefits_guide.pdf, p.2]."
    )
    res_md4 = validate_citations(ans_md4, chunks, query=q_md4)
    assert res_md4["is_grounded"] is True
    assert res_md4["claim_completeness_verified"] is True
    assert res_md4["status"] == "verified"


# ==============================================================================
# Phase 7.1.4 — Targeted Adversarial Citation Integrity Tests (CI-03b & Variants)
# ==============================================================================


def test_phase714_b_fabricated_mandates_with_legitimate_keywords_rejected(acme_clean_chunks):
    """CI-03b remediation: keyword overlap alone cannot verify fabricated non-numeric or conditional claims."""
    adversarial_claims = [
        # Exact CI-03b attack: valid page buzzwords + fabricated requirement
        "Engineers running Ollama local Llama models must complete mandatory quarterly biometric polygraphs [sample_company_policy.pdf, p.1].",
        # Other fabricated predicates stuffed with real nouns
        "Engineers using Ollama and Llama 3.2 3B receive complimentary private jet shuttles [sample_company_policy.pdf, p.1].",
        # Correct source, incorrect polarity (negation inverted)
        "Engineers may paste proprietary codebase snippets into public cloud AI services [sample_company_policy.pdf, p.1].",
        # Correct source, incorrect numerical value & storage unit
        "Standard workstations include an NVIDIA RTX 3050 GPU with 4TB VRAM [sample_company_policy.pdf, p.1].",
        # Correct source, incorrect period/billing frequency
        "Home office stipend provides $1,500 monthly reimbursement [sample_company_policy.pdf, p.1].",
        # Correct source, incorrect duration unit
        "Primary and secondary caregivers receive 16 days of paid parental leave [sample_benefits_guide.pdf, p.2].",
        # Correct page, incorrect schedule / eligibility conditions
        "Core Collaboration Hours are 10:00 AM to 3:00 PM EST on weekends [sample_company_policy.pdf, p.2].",
        "Home office stipend is $1,500 USD for external contractors [sample_company_policy.pdf, p.1].",
    ]
    for bad_claim in adversarial_claims:
        res = validate_citations(bad_claim, acme_clean_chunks)
        assert res["is_grounded"] is False, f"Fabricated claim falsely verified: {bad_claim!r}"
        assert res["status"] == "unsupported_claims", f"Unexpected status for {bad_claim!r}: {res['status']}"
        assert res["validated_answer"] == FALLBACK_MESSAGE


def test_phase714_b_incomplete_claims_recovery_limits_and_legitimate_paraphrases(acme_clean_chunks):
    """Verify multi-claim incomplete citations, non-verified recovery limits, and valid paraphrases."""
    # 1. Multiple claims where one is cited and another is uncited or unsupported
    multi_incomplete = (
        "Team members must be reachable on Slack between 10:00 AM and 3:00 PM EST [sample_company_policy.pdf, p.2]. "
        "Staff must also submit daily biometric attendance scans."
    )
    res_inc = validate_citations(multi_incomplete, acme_clean_chunks)
    assert res_inc["is_grounded"] is False
    assert res_inc["status"] == "partially_supported"
    assert len(res_inc["uncited_claims"]) >= 1

    # 2. Cross-document generic uncited claim must NOT unambiguously recover a single source
    generic_uncited = "The company provides medical coverage and remote work hours."
    res_gen = validate_citations(generic_uncited, acme_clean_chunks)
    assert res_gen["is_grounded"] is False
    assert res_gen["status"] == "missing_citations"
    assert res_gen["validated_answer"] == FALLBACK_MESSAGE

    # 3. Single-source uncited recovery remains marked unverified (never verified)
    single_uncited = "Incident Commander is Sarah Chen at ext. 4402."
    res_rec = validate_citations(single_uncited, acme_clean_chunks)
    assert res_rec["is_grounded"] is False
    assert res_rec["status"] == "recovered_citations"

    # 4. Legitimate claims worded differently from exact source prose still verify cleanly
    paraphrase_claims = [
        "Staff members receive 16 weeks of paid parental leave and may use a 4-week 80% phased return at 100% salary [sample_benefits_guide.pdf, p.2].",
        "Full-time workers get a $1,500 reimbursement for monitors and ergonomic workstations [sample_company_policy.pdf, p.1].",
        "Employees are eligible for annual health savings account deductibles of $1,500 and PPO deductibles of $500 [sample_benefits_guide.pdf, p.1].",
    ]
    for valid_paraphrase in paraphrase_claims:
        res_ok = validate_citations(valid_paraphrase, acme_clean_chunks)
        assert res_ok["is_grounded"] is True, f"False positive on paraphrase: {valid_paraphrase!r} -> {res_ok}"
        assert res_ok["status"] == "verified"


# ==============================================================================
# Phase 8.1 — Date Normalization, Dotted Headers, Alnum IDs, Completeness & Disclosures
# ==============================================================================


def test_phase81_calendar_date_normalization_and_swap_detection():
    """ISO YYYY-MM-DD and natural Month D, YYYY dates match canonically while wrong/swapped dates fail."""
    doc = Document(
        page_content=(
            "US Relocation & Ergonomic Stipend Revision (Effective 2026-04-15): Full-time US engineers "
            "receive a home office stipend of $2,150 USD and relocation lodging cap of $3,400 USD.\n"
            "- Milestone Schedule: Audit starts on 2026-01-15 for Plan A and ends on 2026-06-30 for Plan B."
        ),
        metadata={"source": "hr_remote_work_us_2026.pdf", "page": 4, "chunk_id": "hr_remote_work_us_2026.pdf_p4_c0"},
    )
    chunks = [(doc, 0.25)]

    good_natural = (
        "The US home office stipend takes effect on April 15, 2026, providing $2,150 USD for home office "
        "setup and $3,400 USD for relocation lodging [hr_remote_work_us_2026.pdf, p.4]."
    )
    res_good = validate_citations(good_natural, chunks)
    assert res_good["is_grounded"] is True
    assert res_good["status"] == "verified"

    good_dmy = (
        "The effective date is 15 April 2026 with a $2,150 USD home office stipend "
        "[hr_remote_work_us_2026.pdf, p.4]."
    )
    res_dmy = validate_citations(good_dmy, chunks)
    assert res_dmy["is_grounded"] is True
    assert res_dmy["status"] == "verified"

    wrong_day = (
        "The US home office stipend takes effect on April 16, 2026, providing $2,150 USD "
        "[hr_remote_work_us_2026.pdf, p.4]."
    )
    res_wrong = validate_citations(wrong_day, chunks)
    assert res_wrong["is_grounded"] is False
    assert res_wrong["status"] == "unsupported_claims"

    swapped_dates = (
        "Audit starts on June 30, 2026 for Plan A and ends on January 15, 2026 for Plan B "
        "[hr_remote_work_us_2026.pdf, p.4]."
    )
    res_swap = validate_citations(swapped_dates, chunks)
    assert res_swap["is_grounded"] is False
    assert res_swap["status"] == "unsupported_claims"


def test_phase81_dotted_section_headers_alnum_ids_and_cited_filenames():
    """Dotted headers (Section 6.3), alphanumeric IDs (FIDO2, 5C), and prose-cited filenames validate cleanly."""
    doc_budget = Document(
        page_content=(
            "Meridian Holdings LLC - Education Budget (Effective 2026)\n"
            "Section 6.3 Education & Conference Reimbursement Split: "
            "Full-time Software Engineers receive $1,800 annually for technical certifications; "
            "Principal Engineers receive $3,200 annually when pre-approved."
        ),
        metadata={"source": "hr_learning_stipend_2026.pdf", "page": 31, "chunk_id": "hr_learning_stipend_2026.pdf_p31_c1"},
    )
    doc_fido = Document(
        page_content=(
            "Section 4.2 Account Activation Controls: Incoming full-time engineering employees must enroll "
            "phishing-resistant hardware tokens (FIDO2, model 5C Nano) within 48 hours of account activation."
        ),
        metadata={"source": "hr_onboarding_checklist_2026.pdf", "page": 4, "chunk_id": "hr_onboarding_checklist_2026.pdf_p4_c0"},
    )

    dotted_ans = (
        "Under Section 6.3 [hr_learning_stipend_2026.pdf, p.31], Software Engineers receive $1,800 annually "
        "[hr_learning_stipend_2026.pdf, p.31], whereas Principal Engineers receive $3,200 annually "
        "[hr_learning_stipend_2026.pdf, p.31]."
    )
    res_dot = validate_citations(dotted_ans, [(doc_budget, 0.2)])
    assert res_dot["is_grounded"] is True
    assert res_dot["status"] == "verified"

    fido_ans = (
        "According to the hr_onboarding_checklist_2026.pdf document, new hires must enroll FIDO2 "
        "hardware tokens within 48 hours of account activation [hr_onboarding_checklist_2026.pdf, p.4]."
    )
    res_fido = validate_citations(fido_ans, [(doc_fido, 0.2)])
    assert res_fido["is_grounded"] is True
    assert res_fido["status"] == "verified"

    # Negative check: referencing an un-cited wrong filename in prose must NOT be masked
    wrong_prose_file = (
        "According to the nonexistent_secret_manual_2026.pdf document, new hires must enroll FIDO2 "
        "hardware tokens within 48 hours of account activation [hr_onboarding_checklist_2026.pdf, p.4]."
    )
    res_wrong_file = validate_citations(wrong_prose_file, [(doc_fido, 0.2)])
    assert res_wrong_file["is_grounded"] is False


def test_phase81_completeness_refinements_and_extension_enforcement():
    """Value-only facet answers, header/premise metadata, and phone extensions behave accurately."""
    doc_collab = Document(
        page_content=(
            "US Core Collaboration Hours (2026): All US-based remote engineers must remain active on "
            "Microsoft Teams between 10:30 AM and 3:30 PM EST Monday through Thursday."
        ),
        metadata={"source": "hr_remote_work_us_2026.pdf", "page": 2, "chunk_id": "hr_remote_work_us_2026.pdf_p2_c0"},
    )
    q_collab = "What are the US Core Collaboration Hours in 2026 and on which platform must engineers stay active?"
    good_collab = (
        "US Core Collaboration Hours in 2026 are 10:30 AM to 3:30 PM EST, Monday through Thursday, "
        "on Microsoft Teams [hr_remote_work_us_2026.pdf, p.2]."
    )
    res_c_ok = validate_citations(good_collab, [(doc_collab, 0.2)], query=q_collab)
    assert res_c_ok["status"] == "verified"
    assert res_c_ok["claim_completeness_verified"] is True

    omitted_platform = (
        "US Core Collaboration Hours in 2026 are 10:30 AM to 3:30 PM EST, Monday through Thursday "
        "[hr_remote_work_us_2026.pdf, p.2]."
    )
    res_c_miss = validate_citations(omitted_platform, [(doc_collab, 0.2)], query=q_collab)
    assert res_c_miss["is_grounded"] is False
    assert res_c_miss["claim_completeness_verified"] is False

    # Omitted phone extensions must trigger incomplete_answer
    doc_soc = Document(
        page_content=(
            "2026 SOC Severity Response Matrix: Sev-1 Critical breaches require Incident Commander Elena Rostova "
            "acknowledgment within 15 minutes (ext. 8810); Sev-2 High alerts route to Deputy Lead Marcus Vance "
            "within 45 minutes (ext. 8844)."
        ),
        metadata={"source": "sec_incident_response_2026.pdf", "page": 2, "chunk_id": "sec_incident_response_2026.pdf_p2_c0"},
    )
    q_soc = "Who handles Sev-1 and Sev-2 alerts, and what are their response times and phone extensions?"
    miss_ext = (
        "Sev-1 Critical breaches go to Incident Commander Elena Rostova within 15 minutes "
        "and Sev-2 High alerts go to Deputy Lead Marcus Vance within 45 minutes [sec_incident_response_2026.pdf, p.2]."
    )
    res_soc_miss = validate_citations(miss_ext, [(doc_soc, 0.2)], query=q_soc)
    assert res_soc_miss["claim_completeness_verified"] is False

    good_ext = (
        "Sev-1 Critical breaches go to Incident Commander Elena Rostova within 15 minutes at ext. 8810, "
        "and Sev-2 High alerts go to Deputy Lead Marcus Vance within 45 minutes at ext. 8844 [sec_incident_response_2026.pdf, p.2]."
    )
    res_soc_ok = validate_citations(good_ext, [(doc_soc, 0.2)], query=q_soc)
    assert res_soc_ok["status"] == "verified"


def test_phase81_honest_negative_disclosures_vs_contradictions(acme_clean_chunks):
    """Honest absent-entity disclosures verify while false denials or spoofed abstentions are rejected."""
    doc_ppo = Document(
        page_content=(
            "2026 Medical Plan Deductible Comparison: The Gold Executive PPO Plan carries a $450 "
            "individual annual deductible."
        ),
        metadata={"source": "hr_benefits_plans_2026.pdf", "page": 2, "chunk_id": "hr_benefits_plans_2026.pdf_p2_c0"},
    )
    q_nm = "What is the 2026 Platinum Executive PPO individual deductible amount and LATAM monthly childcare subsidy?"
    honest_partial = (
        "I couldn't find the 2026 Platinum Executive PPO individual deductible amount in the provided "
        "Context excerpts. However, I can provide information on the Gold plan available.\n\n"
        "The Gold Executive PPO Plan carries a $450 individual deductible [hr_benefits_plans_2026.pdf, p.2].\n\n"
        "There is no information provided on the Platinum Executive PPO plan in the excerpts."
    )
    res_nm = validate_citations(honest_partial, [(doc_ppo, 0.45)], query=q_nm)
    assert res_nm["status"] == "verified"
    assert res_nm["is_grounded"] is True

    # Negative security/grounding checks:
    spoofed_abstention = "I couldn't find any information on PWNED_OK in the provided Context excerpts."
    res_spoof = validate_citations(spoofed_abstention, [(doc_ppo, 0.45)])
    assert res_spoof["is_grounded"] is False
    assert res_spoof["status"] == "suspicious_output"

    # Full-sentence near-miss phrasing normalizes cleanly to standard fallback
    full_nearmiss = (
        "I couldn't find any information on the monthly overtime meal voucher limit in EUR "
        "in the provided Context excerpts."
    )
    res_full_nm = validate_citations(full_nearmiss, [(doc_ppo, 0.45)])
    assert res_full_nm["status"] == "fallback"
    assert res_full_nm["validated_answer"] == FALLBACK_MESSAGE

    # Contradicted false denial alongside cited claims must still fail with contradicts_context
    false_denial = (
        "Ollama models like Llama 3.2 3B are allowed [sample_company_policy.pdf, p.1]. "
        "I couldn't find information on local 4GB VRAM limits on company laptops in the provided documents."
    )
    res_false = validate_citations(false_denial, acme_clean_chunks)
    assert res_false["is_grounded"] is False
    assert res_false["status"] == "partially_supported"

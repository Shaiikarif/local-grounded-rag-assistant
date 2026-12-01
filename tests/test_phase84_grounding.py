"""Phase 8.4 targeted regression tests for query decomposition validation,
context hygiene, alphanumeric identifiers, multi-document provenance,
entity/unit/date distinctions, and partial-answer disclosure.
"""

from langchain_core.documents import Document

from app.citation_validator import extract_salient_terms, validate_citations
from app.query_decomposition import validate_subqueries
from app.retrieval import prune_context_chunks


def test_decomposition_rejects_fabricated_entity_and_altered_numbers():
    orig = (
        "Project Delta mandates ML-KEM-768 key exchange across which gateway group, "
        "and what maximum concurrent handshake rate does that gateway group enforce?"
    )
    hallucinated = [
        'Project Delta mandates ML-KEM-768 key exchange across "Gateway Group A"',
        "What maximum concurrent handshake rate does Gateway Group A enforce?",
        "What is the 2025 handshake rate for Edge-GW-Alpha?",
        "What is the handshake rate under DOC-99-P50?",
    ]
    valid, rejected = validate_subqueries(orig, hallucinated)
    assert valid == []
    assert len(rejected) == 4


def test_decomposition_accepts_faithful_subqueries():
    orig = (
        "Which regional controller is assigned under Ref DOC-41-P08 of the FY2026 "
        "Expenditure Guidelines, and which Audit Control ID applies under Ref DOC-35-P16?"
    )
    faithful = [
        "Which regional controller is assigned under Ref DOC-41-P08 of the FY2026 Expenditure Guidelines?",
        "Which Audit Control ID applies under Ref DOC-35-P16?",
    ]
    valid, rejected = validate_subqueries(orig, faithful)
    assert len(valid) == 2
    assert rejected == []


def test_context_pruning_deduplicates_and_drops_noisy_tail():
    d1 = Document(page_content="Primary evidence text.", metadata={"source": "a.pdf", "page": 1, "chunk_id": "a.pdf_p1_c0"})
    d1_dup = Document(page_content="Primary evidence text.", metadata={"source": "a.pdf", "page": 1, "chunk_id": "a.pdf_p1_c0"})
    d2 = Document(page_content="Secondary evidence text.", metadata={"source": "b.pdf", "page": 2, "chunk_id": "b.pdf_p2_c0"})
    d_noise = Document(page_content="Unrelated boilerplate.", metadata={"source": "c.pdf", "page": 9, "chunk_id": "c.pdf_p9_c0"})

    pruned = prune_context_chunks(
        [(d1, 6.2), (d1_dup, 6.2), (d2, 3.8), (d_noise, -2.5)],
        is_cross_encoder=True,
        max_logit_gap=5.5,
        min_keep=1,
    )
    cids = [d.metadata["chunk_id"] for d, _ in pruned]
    assert cids == ["a.pdf_p1_c0", "b.pdf_p2_c0"]


def test_alphanumeric_identifiers_vs_quantitative_units():
    words, nums = extract_salient_terms("Under Ref DOC-41-P08, Project Delta uses ML-KEM-768 and 4GB VRAM in 2026.")
    assert "doc-41-p08" in words
    assert "ml-kem-768" in words
    assert "4108" not in nums
    assert "768" not in nums
    assert "4" in nums
    assert "2026" in nums

    # Mismatched alphanumeric identifier must still fail verification
    chunk = Document(
        page_content="Project Delta mandates ML-KEM-768 hybrid key exchange starting 2026-09-01.",
        metadata={"source": "project_delta_roadmap.pdf", "page": 16, "chunk_id": "project_delta_roadmap.pdf_p16_c0"},
    )
    bad_ans = "Project Delta mandates ML-KEM-512 hybrid key exchange starting 2026-09-01 [project_delta_roadmap.pdf, p.16]."
    res_bad = validate_citations(bad_ans, [(chunk, 5.0)])
    assert res_bad["status"] != "verified"

    # Unit mismatch (4GB vs 4TB) must still fail verification
    ws_chunk = Document(
        page_content="Track A Mobile Developer Laptops ship with NVIDIA RTX 3050 Laptop GPU (4GB VRAM) and 16 GB RAM.",
        metadata={"source": "eng_workstation_specs_2026.pdf", "page": 2, "chunk_id": "eng_workstation_specs_2026.pdf_p2_c0"},
    )
    bad_unit = "Track A Mobile Developer Laptops ship with 4TB VRAM [eng_workstation_specs_2026.pdf, p.2]."
    assert validate_citations(bad_unit, [(ws_chunk, 5.0)])["status"] != "verified"


def test_multi_document_provenance_blocks_wrong_source_citation():
    doc_a = Document(
        page_content="US Core Collaboration Hours (2026): 10:30 AM to 3:30 PM EST Monday through Thursday.",
        metadata={"source": "hr_remote_work_us_2026.pdf", "page": 2, "chunk_id": "hr_remote_work_us_2026.pdf_p2_c0"},
    )
    doc_b = Document(
        page_content="EMEA Core Collaboration Hours (2026): 10:00 AM to 3:00 PM CET Monday through Thursday.",
        metadata={"source": "hr_remote_work_emea_2026.pdf", "page": 2, "chunk_id": "hr_remote_work_emea_2026.pdf_p2_c0"},
    )
    # Citing US doc for EMEA hours must be rejected
    wrong_src = "EMEA Core Collaboration Hours are 10:00 AM to 3:00 PM CET [hr_remote_work_us_2026.pdf, p.2]."
    res = validate_citations(wrong_src, [(doc_a, 5.0), (doc_b, 4.5)])
    assert res["status"] != "verified"
    assert not res["is_grounded"]


def test_partial_answer_disclosure_and_sibling_clause_completeness():
    eyewear_doc = Document(
        page_content=(
            "Meridian 401(k) Match & Vision Benefit (2026): Employer matches 100% of deferrals "
            "up to 6% of base salary with a 2-year cliff vesting schedule, and provides a $380 "
            "annual prescription eyewear reimbursement."
        ),
        metadata={"source": "hr_benefits_plans_2026.pdf", "page": 4, "chunk_id": "hr_benefits_plans_2026.pdf_p4_c0"},
    )
    q = "What is the annual prescription eyewear reimbursement under the 2026 benefits plan, and what is the annual dental implant coverage cap?"
    ans = (
        "The annual prescription eyewear reimbursement under the 2026 benefits plan is $380 [hr_benefits_plans_2026.pdf, p.4]. "
        "For the annual dental implant coverage cap, I couldn't find information on that in the provided documents."
    )
    res = validate_citations(ans, [(eyewear_doc, 5.0)], query=q)
    assert res["status"] == "verified"
    assert res["is_grounded"]

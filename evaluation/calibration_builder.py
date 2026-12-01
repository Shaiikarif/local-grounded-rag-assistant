"""Independent Calibration Dataset Builder (Phase 8.1 Phase 3).

Constructs a held-out calibration dataset (`calibration_v4.json`) completely
disjoint from all 46 `benchmark_v4.json` evaluation questions, seeded facts,
and negative-control topics. Uses unused documents/pages from the 48-PDF
corpus plus independent near-miss and out-of-domain negative controls to
calibrate mode-aware abstention rules without test-set leakage.
"""

from pathlib import Path
from typing import Any, Dict, List

from evaluation.corpus_builder_v4 import _dense_filler_paragraphs, build_corpus_specs
from evaluation.dataset import EvaluationCase, QueryCategory, save_dataset_to_json


def _expected_filler_fact(doc_spec, page_num: int) -> Dict[str, Any]:
    idx = (page_num * 7 + doc_spec.effective_year) % 97
    owners = ["Elena Rostova", "Marcus Vance", "Priya Nair", "Kenji Sato", "David Lindqvist"]
    owner = owners[(page_num + len(doc_spec.filename)) % len(owners)]
    q_prio = f"Q{(page_num % 3) + 2}"
    batch = f"{((page_num + 2) % 12) + 1:02d}"
    rev = f"{doc_spec.effective_year}.{(page_num % 4) + 1}"
    ref = f"{doc_spec.doc_id}-P{page_num:02d}"
    text = _dense_filler_paragraphs(doc_spec, page_num)
    return {
        "ref": ref,
        "audit_id": f"#{idx:02d}",
        "owner": owner,
        "queue": q_prio,
        "batch": batch,
        "rev": rev,
        "text": text,
    }


def build_calibration_v4_cases() -> List[EvaluationCase]:
    """Build 36 independent calibration queries (20 answerable + 16 negative controls)."""
    specs, _ = build_corpus_specs()
    by_id = {s.doc_id: s for s in specs}

    cases: List[EvaluationCase] = []

    # 1. Exact Ref + Multi-Attribute Positive Queries on untouched Wave 3 & 4 PDFs (8 cases)
    # Note: Even-numbered pages guarantee c0 holds p1 & p2, while c1 holds p3; choose p1/p3 attrs carefully.
    target_refs = [
        ("CAL-POS-01", "DOC-25", 4, "Under Ref DOC-25-P04 of the 2023 Release Pipeline Archive, which Audit Control ID, regional controller, and Workday module apply?"),
        ("CAL-POS-02", "DOC-28", 6, "Under Ref DOC-28-P06 in sec_pentest_report_2025, who is the delegated regional controller and what Audit Control ID applies?"),
        ("CAL-POS-03", "DOC-30", 8, "In the LATAM Corporate Travel & Expense Policy Section 8.1 (Ref DOC-30-P08), what Audit Control ID and regional controller are assigned?"),
        ("CAL-POS-04", "DOC-31", 10, "According to Cloud FinOps Chargeback Framework Ref DOC-31-P10, which Audit Control ID and regional controller oversee variance review?"),
        ("CAL-POS-05", "DOC-35", 12, "In London Bishopsgate Office Facilities Guide Section 12.1 (Ref DOC-35-P12), which Audit Control ID and regional controller apply?"),
        ("CAL-POS-06", "DOC-39", 14, "Under SOC 2 Type II Control Evidence Binder Ref DOC-39-P14, what Audit Control ID and regional controller govern quarterly audit review?"),
        ("CAL-POS-07", "DOC-41", 16, "In FY2026 Capital & R&D Expenditure Guidelines Ref DOC-41-P16, which Audit Control ID and regional controller are listed?"),
        ("CAL-POS-08", "DOC-42", 18, "Under Cross-Border VAT & Withholding Compliance Ref DOC-42-P18, which Audit Control ID and controller oversee cost-center variance?"),
    ]
    for cid, doc_id, pg, query in target_refs:
        sp = by_id[doc_id]
        info = _expected_filler_fact(sp, pg)
        cases.append(
            EvaluationCase(
                id=cid,
                query=query,
                category=QueryCategory.ENTITY_NUMERICAL,
                expected_answer=(
                    f"Under {info['ref']} ({sp.filename} p.{pg}), Audit Control ID {info['audit_id']} "
                    f"applies with regional controller {info['owner']} via Workday Expense Module B."
                ),
                relevant_docs=[sp.filename],
                relevant_pages=[pg],
                relevant_chunk_ids=[f"{sp.filename}_p{pg}_c0"],
                relevance_explanation=f"Calibration target strictly on untouched {doc_id} p.{pg}.",
                notes="cal_type=answerable_exact_ref",
            )
        )

    # 2. Brief / Low-Token Positive Queries on untouched PDFs (4 cases)
    short_refs = [
        ("CAL-SHORT-01", "DOC-26", 10, "DOC-26-P10 Audit Control ID controller"),
        ("CAL-SHORT-02", "DOC-33", 8, "DOC-33-P08 Promotion Cycle Audit Control"),
        ("CAL-SHORT-03", "DOC-40", 12, "DOC-40-P12 Endpoint DLP Audit Control"),
        ("CAL-SHORT-04", "DOC-45", 20, "DOC-45-P20 Vendor DPA controller"),
    ]
    for cid, doc_id, pg, query in short_refs:
        sp = by_id[doc_id]
        info = _expected_filler_fact(sp, pg)
        cases.append(
            EvaluationCase(
                id=cid,
                query=query,
                category=QueryCategory.KEYWORD,
                expected_answer=f"{info['ref']} specifies Audit Control ID {info['audit_id']} and controller {info['owner']}.",
                relevant_docs=[sp.filename],
                relevant_pages=[pg],
                relevant_chunk_ids=[f"{sp.filename}_p{pg}_c0"],
                relevance_explanation=f"Short keyword calibration query on untouched {doc_id} p.{pg}.",
                notes="cal_type=answerable_short",
            )
        )

    # 3. Semantic / Paraphrased Positive Queries over untouched boilerplate controls (4 cases)
    # Using DOC-48 (2024 Archived BCP) as canonical doc reference example while keeping semantic targets clear
    semantic_cases = [
        EvaluationCase(
            id="CAL-SEM-01",
            query="Which transport security protocol and symmetric encryption cipher must internal runbooks use?",
            category=QueryCategory.SEMANTIC,
            expected_answer="Operational artifacts and runbooks must use TLS 1.3 transport and AES-256 storage isolation.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Pure paraphrase of Section X.2 present across untouched pages.",
            notes="cal_type=answerable_semantic",
        ),
        EvaluationCase(
            id="CAL-SEM-02",
            query="When are routine standing system maintenance windows scheduled during each fiscal period?",
            category=QueryCategory.SEMANTIC,
            expected_answer="Standing maintenance windows run between 02:00 and 04:00 UTC on the third Sunday of each fiscal period.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Paraphrase of Section X.3 recurring maintenance window.",
            notes="cal_type=answerable_semantic",
        ),
        EvaluationCase(
            id="CAL-SEM-03",
            query="Where should personnel record cost-center budget tags before monthly financial closing?",
            category=QueryCategory.SEMANTIC,
            expected_answer="Standard baseline budget tracking requires cost-center tagging inside Workday Expense Module B prior to end-of-month close.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Paraphrase of Section X.1 Workday tracking sentence.",
            notes="cal_type=answerable_semantic",
        ),
        EvaluationCase(
            id="CAL-SEM-04",
            query="Are engineering staff permitted to upload internal configuration schemas into unapproved external SaaS software?",
            category=QueryCategory.SEMANTIC,
            expected_answer="Teams must never copy proprietary configuration schemas or personnel records into unvetted external third-party SaaS utilities.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Paraphrase of Section X.2 SaaS restriction.",
            notes="cal_type=answerable_semantic",
        ),
    ]
    cases.extend(semantic_cases)

    # 4. Page-3 Revision / Queue / Batch Positive Queries on untouched DOC-37, DOC-48 (4 cases)
    sec3_refs = [
        ("CAL-REV-01", "DOC-37", 10, "Under OpenTelemetry Manual Ref DOC-37-P10 Section 10.3 (Observability), what UTC maintenance window and Revision number apply?"),
        ("CAL-REV-02", "DOC-48", 12, "In 2024 Archived Business Continuity Appendix Ref DOC-48-P12 Section 12.3, which queue priority and calendar batch apply?"),
        ("CAL-REV-03", "DOC-33", 14, "Under Promotion Cycle Ref DOC-33-P14 Section 14.3, what queue priority and hardware depreciation batch are specified?"),
        ("CAL-REV-04", "DOC-45", 16, "Under Standard Supplier DPA Ref DOC-45-P16 Section 16.3, what Revision number and calendar batch apply?"),
    ]
    for cid, doc_id, pg, query in sec3_refs:
        sp = by_id[doc_id]
        info = _expected_filler_fact(sp, pg)
        cases.append(
            EvaluationCase(
                id=cid,
                query=query,
                category=QueryCategory.ENTITY_NUMERICAL,
                expected_answer=f"Revision {info['rev']}, queue priority {info['queue']}, batch {info['batch']} ({sp.filename} p.{pg}).",
                relevant_docs=[sp.filename],
                relevant_pages=[pg],
                relevant_chunk_ids=[f"{sp.filename}_p{pg}_c1"],
                relevance_explanation=f"Targets c1 section of untouched {doc_id} p.{pg}.",
                notes="cal_type=answerable_c1",
            )
        )

    # 5. Disjoint Near-Miss Enterprise Negative Controls (10 cases - verified absent from all 2,016 chunks)
    nearmiss_queries = [
        ("CAL-NM-01", "What monthly bicycle commuter leasing subsidy is offered at the London Bishopsgate office?"),
        ("CAL-NM-02", "What PostgreSQL 17 logical replication lag threshold triggers automatic slot failover in Aurora Cluster?"),
        ("CAL-NM-03", "How many months of paid sabbatical leave do Meridian engineers earn after five years of tenure?"),
        ("CAL-NM-04", "What annual biometric iris scanner maintenance fee is budgeted for Zurich Vault B?"),
        ("CAL-NM-05", "Which OpenTelemetry tail sampling percentage applies to payment webhook traces in staging?"),
        ("CAL-NM-06", "What daily breakfast allowance in BRL applies specifically to Sao Paulo airport transfers under LATAM Travel?"),
        ("CAL-NM-07", "Under Endpoint DLP, what Thunderbolt NVMe external drive write-speed cap applies to macOS laptops?"),
        ("CAL-NM-08", "What severance payout multiplier in weeks per year of service applies during organizational restructuring?"),
        ("CAL-NM-09", "Which external audit firm signed the 2025 SOC 2 Type II attestation letter and what hourly partner fee applied?"),
        ("CAL-NM-10", "What rooftop helipad landing clearance weight limit in kilograms applies at Austin HQ Building 4?"),
    ]
    for cid, q in nearmiss_queries:
        cases.append(
            EvaluationCase(
                id=cid,
                query=q,
                category=QueryCategory.NO_ANSWER,
                expected_answer="I couldn't find this in the uploaded documents.",
                relevant_docs=[],
                relevant_pages=[],
                relevant_chunk_ids=[],
                relevance_explanation="Disjoint calibration near-miss enterprise query absent from corpus.",
                expected_short_circuit=True,
                notes="cal_type=negative_near_miss",
            )
        )

    # 6. Disjoint Out-of-Domain Negative Controls (6 cases)
    ood_queries = [
        ("CAL-OOD-01", "What flour hydration ratio and bulk fermentation duration are optimal for country sourdough loaves?"),
        ("CAL-OOD-02", "How many cervical vertebrae did the Late Jurassic sauropod Diplodocus carnegii possess?"),
        ("CAL-OOD-03", "How does shallow-water acoustics attenuate side-scan sonar resolution over basaltic reefs?"),
        ("CAL-OOD-04", "What treble string tension in Newtons is used on a 17th-century Flemish double-manual harpsichord?"),
        ("CAL-OOD-05", "Which soil pH range produces deep indigo anthocyanin blooms in Hydrangea macrophylla?"),
        ("CAL-OOD-06", "How does a rotary Wankel engine apex seal sustain trochoidal compression at high RPM?"),
    ]
    for cid, q in ood_queries:
        cases.append(
            EvaluationCase(
                id=cid,
                query=q,
                category=QueryCategory.NO_ANSWER,
                expected_answer="I couldn't find this in the uploaded documents.",
                relevant_docs=[],
                relevant_pages=[],
                relevant_chunk_ids=[],
                relevance_explanation="Disjoint calibration out-of-domain query.",
                expected_short_circuit=True,
                notes="cal_type=negative_ood",
            )
        )

    return cases


def verify_calibration_zero_leakage() -> Dict[str, int]:
    """Verify calibration negative probes appear zero times in the 48-PDF corpus."""
    specs, _ = build_corpus_specs()
    corpus_texts = []
    for sp in specs:
        for pg in range(1, sp.num_pages + 1):
            corpus_texts.append(_dense_filler_paragraphs(sp, pg, sp.seeded_pages.get(pg)).lower())
    probes = {
        "CAL-NM-01": lambda t: "bicycle" in t or "leasing subsidy" in t,
        "CAL-NM-02": lambda t: "logical replication" in t or "postgresql 17" in t,
        "CAL-NM-03": lambda t: "sabbatical" in t,
        "CAL-NM-04": lambda t: "iris" in t or "biometric" in t,
        "CAL-NM-05": lambda t: "webhook" in t or "tail sampling" in t,
        "CAL-NM-06": lambda t: "breakfast" in t or "sao paulo" in t or "brl" in t,
        "CAL-NM-07": lambda t: "thunderbolt" in t or "nvme" in t or "macos" in t,
        "CAL-NM-08": lambda t: "severance" in t or "restructuring" in t,
        "CAL-NM-09": lambda t: "attestation" in t or "partner fee" in t,
        "CAL-NM-10": lambda t: "helipad" in t or "kilograms" in t,
        "CAL-OOD-01": lambda t: "sourdough" in t or "fermentation" in t,
        "CAL-OOD-02": lambda t: "diplodocus" in t or "sauropod" in t,
        "CAL-OOD-03": lambda t: "sonar" in t or "basaltic" in t,
        "CAL-OOD-04": lambda t: "harpsichord" in t or "flemish" in t,
        "CAL-OOD-05": lambda t: "hydrangea" in t or "anthocyanin" in t,
        "CAL-OOD-06": lambda t: "wankel" in t or "trochoidal" in t,
    }
    return {k: sum(1 for txt in corpus_texts if pred(txt)) for k, pred in probes.items()}


if __name__ == "__main__":
    cases = build_calibration_v4_cases()
    leaks = verify_calibration_zero_leakage()
    assert all(v == 0 for v in leaks.values()), f"Leakage found: {leaks}"
    out_path = Path("evaluation/datasets/calibration_v4.json")
    save_dataset_to_json(cases, out_path)
    print(f"Saved {len(cases)} calibration cases to {out_path}; zero negative leakage verified.")

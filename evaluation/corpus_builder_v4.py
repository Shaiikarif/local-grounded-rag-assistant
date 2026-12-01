"""Deterministic Large-Corpus Generator & Grounded Benchmark v4 Builder (Phase 8.0).

Builds an isolated 48-PDF corpus partitioned into 4 scaling waves (~100, ~500, ~1,000, ~2,000 chunks)
across 8 enterprise/technical categories with repeated entities, conflicting regional/historical values,
near-duplicate policy templates, and verified source-of-truth ground truth for benchmark_v4.json.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from create_sample_pdf import build_pdf_bytes
from evaluation.dataset import EvaluationCase, QueryCategory


@dataclass
class SeededFactSpec:
    """Authoritative fact embedded on an exact 1-based page of a corpus PDF."""

    fact_id: str
    doc_id: str
    filename: str
    page: int
    marker_phrase: str
    fact_text: str
    required_value_tokens: List[str]
    entity_label: str = ""


@dataclass
class CorpusDocSpec:
    """Definition of one synthetic PDF in the Phase 8.0 benchmark corpus."""

    doc_id: str
    filename: str
    wave: int  # 1 (~100 total), 2 (~500 total), 3 (~1000 total), 4 (~2000 total)
    category: str
    title: str
    num_pages: int
    region: str
    effective_year: int
    seeded_pages: Dict[int, str]
    filler_theme: str


def _render_pdf(pages_text: List[str], dest_path: Path) -> None:
    """Render readable multi-page wrapped PDFs using pure Python."""
    pdf_bytes = build_pdf_bytes([txt.strip() for txt in pages_text], fontsize=8.5, wrap_width=105)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(pdf_bytes)


def _dense_filler_paragraphs(
    doc_spec: CorpusDocSpec,
    page_num: int,
    seeded_insert: Optional[str] = None,
) -> str:
    """Produce realistic overlapping operational prose (~1,950-2,200 chars/page -> 2 chunks/page)."""
    idx = (page_num * 7 + doc_spec.effective_year) % 97
    owners = ["Elena Rostova", "Marcus Vance", "Priya Nair", "Kenji Sato", "David Lindqvist"]
    owner = owners[(page_num + len(doc_spec.filename)) % len(owners)]
    region_code = doc_spec.region
    dept = doc_spec.category.replace("_", " ").title()

    p1 = (
        f"Meridian Holdings LLC - {doc_spec.title} ({region_code} / Effective {doc_spec.effective_year})\n"
        f"Section {page_num}.1 {dept} Governance & Operational Controls (Ref {doc_spec.doc_id}-P{page_num:02d}):\n"
        f"All permanent staff and approved contractors assigned to {region_code} operational clusters within the "
        f"{dept} portfolio must adhere to internal audit procedures reviewed quarterly under Audit Control ID #{idx:02d}. "
        f"Standard baseline budget tracking requires cost-center tagging inside Workday Expense Module B prior to end-of-month close, "
        f"with supervisory review delegated to regional controller {owner} whenever recurring operating charges exceed baseline variance."
    )
    p2 = (
        f"Section {page_num}.2 Cross-Team Infrastructure, Confidentiality & Vendor Standards:\n"
        f"Operational artifacts, infrastructure runbooks, deployment manifests, and internal employee handbooks must remain stored inside "
        f"encryption-verified internal repositories using TLS 1.3 transport and AES-256 storage isolation. Teams coordinating across "
        f"Apollo Cloud Services, Borealis Analytics Platform, Cobalt Ledger System, and Vortex Compute Clusters must never copy "
        f"proprietary configuration schemas or personnel records into unvetted external third-party SaaS utilities."
    )
    p3 = (
        f"Section {page_num}.3 Historical Revision & Periodic Review Notes (Revision {doc_spec.effective_year}.{(page_num % 4) + 1}):\n"
        f"Unless explicitly superseded by an active {doc_spec.effective_year} executive directive under {doc_spec.filler_theme}, "
        f"standing maintenance windows run between 02:00 and 04:00 UTC on the third Sunday of each fiscal period. "
        f"Standard non-urgent ticket escalations follow queue priority Q{(page_num % 3) + 2}, whereas hardware depreciation schedules "
        f"and travel ledger reconciliations follow standard regional accounting calendar batch {((page_num + 2) % 12) + 1:02d}."
    )
    if not seeded_insert:
        return f"{p1}\n\n{p2}\n\n{p3}"
    # Alternate early vs late placement across pages so seeded facts test both c0 and c1 chunk splits
    if page_num % 2 == 0:
        return f"{p1}\n\n{seeded_insert}\n\n{p2}\n\n{p3}"
    return f"{p1}\n\n{p2}\n\n{p3}\n\n{seeded_insert}"


def build_corpus_specs() -> Tuple[List[CorpusDocSpec], List[SeededFactSpec]]:
    """Define the 48-PDF multi-wave benchmark corpus (~2,000 chunks) and exact ground-truth facts."""
    specs: List[CorpusDocSpec] = []
    seeded_facts: List[SeededFactSpec] = []

    def add_doc(
        doc_id: str,
        filename: str,
        wave: int,
        category: str,
        title: str,
        num_pages: int,
        region: str,
        effective_year: int,
        filler_theme: str,
        facts: Optional[List[Tuple[int, str, str, List[str], str]]] = None,
    ) -> None:
        seeded_pages: Dict[int, str] = {}
        for page_num, fact_id, text_block, req_tokens, entity_lbl in (facts or []):
            existing = seeded_pages.get(page_num, "")
            seeded_pages[page_num] = f"{existing}\n\n{text_block}".strip() if existing else text_block
            seeded_facts.append(
                SeededFactSpec(
                    fact_id=fact_id,
                    doc_id=doc_id,
                    filename=filename,
                    page=page_num,
                    marker_phrase=text_block.splitlines()[0],
                    fact_text=text_block,
                    required_value_tokens=req_tokens,
                    entity_label=entity_lbl,
                )
            )
        specs.append(
            CorpusDocSpec(
                doc_id=doc_id,
                filename=filename,
                wave=wave,
                category=category,
                title=title,
                num_pages=num_pages,
                region=region,
                effective_year=effective_year,
                seeded_pages=seeded_pages,
                filler_theme=filler_theme,
            )
        )

    # --------------------------------------------------------------------------
    # WAVE 1: 12 PDFs (~104 chunks) - Core Enterprise & Conflict Baselines
    # --------------------------------------------------------------------------
    add_doc(
        "DOC-01", "hr_remote_work_us_2026.pdf", 1, "hr_policies",
        "US Remote Work & Attendance Standard", 5, "US", 2026, "US Hybrid Flexibility Program",
        facts=[
            (2, "F-FACT-01",
             "US Core Collaboration Hours (2026): All US-based remote engineers must remain active on Microsoft Teams between 10:30 AM and 3:30 PM EST Monday through Thursday. Fridays are designated Unscheduled Focus Days.",
             ["10:30", "3:30", "est", "teams"], "US Core Hours"),
            (4, "F-NUM-01",
             "US Relocation & Ergonomic Stipend Revision (Effective 2026-04-15): Full-time US engineers receive a $2,150 USD home office setup allowance administered through Meridian Workday Portal, while temporary relocation lodging is capped at $3,400 USD.",
             ["2,150", "2026-04-15", "3,400"], "US Home Office Stipend"),
        ],
    )
    add_doc(
        "DOC-02", "hr_remote_work_emea_2026.pdf", 1, "hr_policies",
        "EMEA Remote Work & Attendance Standard", 5, "EMEA", 2026, "EMEA Hybrid Flexibility Program",
        facts=[
            (2, "F-DISC-01",
             "EMEA Core Collaboration Hours (2026): All EMEA-based remote engineers must remain active on Microsoft Teams between 09:00 and 14:00 CET Monday through Friday. EMEA annual ergonomic office setup allowance is EUR 1,750.",
             ["09:00", "14:00", "cet", "1,750"], "EMEA Core Hours"),
        ],
    )
    add_doc(
        "DOC-03", "hr_travel_policy_us_2024_legacy.pdf", 1, "hr_policies",
        "US Corporate Travel & Lodging Policy (2024 Archived)", 5, "US", 2024, "2024 Travel Legacy Schedule",
        facts=[
            (3, "F-DISC-02",
             "ARCHIVED 2024 US Travel Meal & Hotel Caps: Under the 2024 US travel schedule (superseded in 2026), daily domestic meal per-diem was $68 USD and nightly hotel lodging in New York or San Francisco was capped at $275 USD.",
             ["68", "275", "2024"], "2024 Travel Legacy"),
        ],
    )
    add_doc(
        "DOC-04", "hr_travel_policy_us_2026.pdf", 1, "hr_policies",
        "US Corporate Travel & Lodging Policy (2026 Active)", 5, "US", 2026, "2026 Travel Modernization",
        facts=[
            (3, "F-DISC-03",
             "ACTIVE 2026 US Travel Meal & Hotel Caps: Effective January 1, 2026, daily US domestic meal per-diem is $92 USD and nightly hotel lodging in Tier-A cities (New York and San Francisco) is capped at $365 USD.",
             ["92", "365", "2026"], "2026 Travel Active"),
        ],
    )
    add_doc(
        "DOC-05", "hr_benefits_plans_2026.pdf", 1, "benefits",
        "Meridian Healthcare & Retirement Tiers Guide", 5, "US", 2026, "2026 Annual Enrollment",
        facts=[
            (2, "F-ENT-01",
             "2026 Medical Plan Annual Deductible & Out-of-Pocket Comparison: Bronze HSA Plan carries a $3,200 individual deductible ($6,400 family out-of-pocket max); Silver PPO Plan carries a $1,100 individual deductible; Gold Executive PPO carries a $450 individual deductible.",
             ["3,200", "1,100", "450", "silver", "gold", "bronze"], "Medical Tiers"),
            (4, "F-FACT-02",
             "Meridian 401(k) Match & Vision Benefit (2026): Employer matches 100% of deferrals up to 6% of base salary with a 2-year cliff vesting schedule, and provides a $380 annual prescription eyewear reimbursement.",
             ["6%", "2-year", "380"], "401k and Vision"),
        ],
    )
    add_doc(
        "DOC-06", "eng_workstation_specs_2026.pdf", 1, "engineering",
        "Developer Workstation & Local AI Hardware Standards", 4, "GLOBAL", 2026, "2026 Endpoint Standard",
        facts=[
            (2, "F-ENT-02",
             "2026 Standard Engineering Workstation Matrix: Track A Mobile Developer Laptops ship with NVIDIA RTX 3050 Laptop GPU (4GB VRAM) and 16 GB RAM; Track B Systems Research Workstations ship with NVIDIA RTX 4070 GPU (12GB VRAM) and 64 GB RAM.",
             ["3050", "4gb", "4070", "12gb", "64 gb"], "Workstation Matrix"),
            (3, "F-MHOP-01A",
             "Local Inference Quota Approval Rule: Any team provisioning Track A 4GB VRAM workstations for quantized 3B LLM testing must assign llama3.2:3b with num_ctx=4096 under Tier-2 Architecture Review Governance.",
             ["tier-2", "llama3.2:3b", "4096"], "Tier-2 Assignment"),
        ],
    )
    add_doc(
        "DOC-07", "sec_incident_response_2026.pdf", 1, "security",
        "Security Operations Incident & Severity Escalation Playbook", 5, "GLOBAL", 2026, "2026 SOC Escalation Standard",
        facts=[
            (2, "F-ENT-03",
             "2026 SOC Severity Response Matrix: Sev-1 Critical breaches require Incident Commander Elena Rostova acknowledgment within 15 minutes (ext. 8810); Sev-2 High alerts route to Deputy Lead Marcus Vance within 45 minutes (ext. 8844); Sev-3 Medium alerts route to On-Call Triage Engineer Priya Nair within 4 hours (ext. 8892).",
             ["elena rostova", "15", "8810", "marcus vance", "45", "8844", "priya nair", "8892"], "SOC Severity Contacts"),
            (4, "F-MHOP-01B",
             "Tier-2 Governance Disaster Recovery SLA: All services and workstation fleets governed under Tier-2 Architecture Review must complete encrypted key-escrow backup recovery drills within 6 hours RTO and 30 minutes RPO.",
             ["6 hours", "30 minutes", "tier-2"], "Tier-2 Recovery SLA"),
        ],
    )
    add_doc(
        "DOC-08", "fin_procurement_charter_2026.pdf", 1, "finance",
        "Global Procurement Approval & Signature Thresholds", 4, "GLOBAL", 2026, "2026 Finance Control",
        facts=[
            (2, "F-NUM-02",
             "Vendor Purchase Order Signature Thresholds (Effective March 1, 2026): Engineering Managers approve invoices up to $15,000; VP of Engineering approves $15,001 to $85,000; CFO sign-off is mandatory for any commitment exceeding $85,000.",
             ["15,000", "85,000", "cfo", "march 1, 2026"], "PO Thresholds"),
        ],
    )
    add_doc(
        "DOC-09", "project_apollo_charter.pdf", 1, "projects",
        "Project Apollo Program Charter & Resource Allocation", 4, "US", 2026, "Apollo Cloud Program",
        facts=[
            (2, "F-MHOP-02A",
             "Project Apollo Infrastructure Lead & Cluster Mapping: Project Apollo is an internal RAG telemetry platform led by Program Director Kenji Sato and hosted exclusively inside Aurora Cluster Region us-east-a with a monthly cloud reserve budget of $4,200.",
             ["kenji sato", "aurora cluster", "4,200"], "Apollo Leadership"),
        ],
    )
    add_doc(
        "DOC-10", "aurora_cluster_operations.pdf", 1, "engineering",
        "Aurora Cloud Cluster Production Operations Guide", 4, "US", 2026, "Aurora Operations",
        facts=[
            (3, "F-MHOP-02B",
             "Aurora Cluster Region Failover & Port Allocation: Aurora Cluster Region us-east-a maintains automatic failover to us-central-b on internal gRPC port 9443 and enforces mandatory mTLS client certificate rotation every 45 days.",
             ["us-central-b", "9443", "45 days", "aurora"], "Aurora Failover"),
        ],
    )
    add_doc(
        "DOC-11", "legal_data_retention_eu_2026.pdf", 1, "legal",
        "EMEA GDPR Audit Logging & Data Retention Schedule", 4, "EMEA", 2026, "EU Data Retention",
        facts=[
            (2, "F-NUM-03",
             "EU Customer Interaction Log Retention Mandate: Under Meridian GDPR Annex IV (revised 2026-06-01), raw query audit logs in EU data centers are retained for exactly 180 calendar days before automated cryptographic erasure, whereas billing tax invoices are held for 7 years.",
             ["180", "7 years", "2026-06-01"], "EU Retention"),
        ],
    )
    add_doc(
        "DOC-12", "ops_facilities_hq_2026.pdf", 1, "facilities",
        "HQ Campus Badge Access & Visitor Security Policy", 4, "US", 2026, "HQ Campus Security",
        facts=[
            (2, "F-FACT-03",
             "HQ Visitor Escort & Badge Expiration Policy: External contractors and guests entering the Austin HQ Building 4 Lab must sign an NDA at Desk Alpha, wear orange temporary badges expiring daily at 18:30 CST, and remain escorted at all times.",
             ["austin", "orange", "18:30", "cst"], "HQ Visitor Policy"),
        ],
    )

    # --------------------------------------------------------------------------
    # WAVE 2: +12 PDFs -> ~500 total chunks (Conflicting sibling docs, multi-hop hops, deeper distractors)
    # --------------------------------------------------------------------------
    add_doc(
        "DOC-13", "project_borealis_charter.pdf", 2, "projects",
        "Project Borealis Analytics Platform Charter", 18, "EMEA", 2026, "Borealis Program",
        facts=[
            (9, "F-MHOP-03A",
             "Project Borealis Compliance & Storage Assignment: Project Borealis processes aggregated healthcare telemetry and is governed by Meridian Compliance Standard MCS-409 utilizing Vault Storage Profile V-900.",
             ["mcs-409", "v-900", "borealis"], "Borealis Storage"),
        ],
    )
    add_doc(
        "DOC-14", "vault_storage_compliance_2026.pdf", 2, "security",
        "Vault Storage Encryption & Key Custody Specification", 18, "GLOBAL", 2026, "Vault Encryption",
        facts=[
            (11, "F-MHOP-03B",
             "Vault Storage Profile V-900 Hardware HSM Rules: Storage Profile V-900 mandates dual-custody FIPS 140-3 Level 3 hardware security modules with split-key quorum recovery requiring 3 of 5 Security Council signers.",
             ["fips 140-3", "level 3", "3 of 5", "v-900"], "V-900 HSM"),
        ],
    )
    add_doc(
        "DOC-15", "hr_remote_work_apac_2026.pdf", 2, "hr_policies",
        "APAC Remote Work & Attendance Standard", 16, "APAC", 2026, "APAC Hybrid Flexibility Program",
        facts=[
            (7, "F-DISC-04",
             "APAC Core Collaboration Hours & Stipend (2026): APAC engineers in Tokyo and Singapore maintain core collaboration hours between 10:00 AM and 3:00 PM JST/SGT Monday through Friday, with an annual home ergonomics stipend of JPY 240,000.",
             ["10:00", "3:00", "jst", "240,000"], "APAC Core Hours"),
        ],
    )
    add_doc(
        "DOC-16", "hr_benefits_plans_2025_archived.pdf", 2, "benefits",
        "Meridian Healthcare & Retirement Guide (2025 Historical)", 16, "US", 2025, "2025 Benefits Historical",
        facts=[
            (5, "F-DISC-05",
             "HISTORICAL 2025 Medical Plan Deductibles (Superseded): In plan year 2025, Bronze HSA carried a $2,900 individual deductible, Silver PPO carried a $950 deductible, and 401(k) match capped at 4% of salary.",
             ["2,900", "950", "4%", "2025"], "2025 Benefits Legacy"),
        ],
    )
    add_doc(
        "DOC-17", "sec_vendor_cloud_ai_2026.pdf", 2, "security",
        "Generative AI Model & Cloud Inference Acceptable Use Policy", 18, "GLOBAL", 2026, "Enterprise AI Policy",
        facts=[
            (6, "F-FACT-04",
             "Approved Air-Gapped Local Embedding & LLM Policy (2026): Engineering teams running on-premise RAG pipelines must execute embeddings locally using BAAI/bge-small-en-v1.5 on CPU (`HF_OFFLINE=true` once cached) and limit PDF single-file uploads to 25 MB / 200 pages maximum.",
             ["bge-small-en-v1.5", "25 mb", "200 pages"], "AI Upload Limits"),
        ],
    )
    add_doc(
        "DOC-18", "eng_k8s_runbook_2026.pdf", 2, "engineering",
        "Kubernetes Microservice Deployment & Scaling Runbook", 18, "GLOBAL", 2026, "K8s Runbook",
        facts=[
            (12, "F-ENT-04",
             "Microservice Pod Resource & Autoscaling Targets: In cluster Production-Grid-A, the `gateway-proxy` service enforces 512Mi memory / 250m CPU requests, whereas `vector-indexer` workers enforce 4Gi memory / 2000m CPU with HPA scaling ceiling of 12 pods.",
             ["gateway-proxy", "512mi", "vector-indexer", "4gi", "12 pods"], "K8s Pod Resources"),
        ],
    )
    add_doc(
        "DOC-19", "fin_vendor_sla_tiers_2026.pdf", 2, "finance",
        "Strategic Software Vendor SLA & Penalty Schedule", 16, "GLOBAL", 2026, "Vendor SLA",
        facts=[
            (8, "F-NUM-04",
             "Platinum Supplier Uptime SLA & Service Credit Trigger (2026): Platinum Tier software vendors must uphold 99.95% monthly availability; monthly uptime dropping below 99.95% triggers an automatic 15% invoice credit, and below 99.00% triggers a 35% credit.",
             ["99.95%", "15%", "35%"], "Platinum SLA"),
        ],
    )
    add_doc(
        "DOC-20", "ops_facilities_tokyo_2026.pdf", 2, "facilities",
        "Tokyo Hub Office Transit & Disaster Preparedness Guide", 14, "APAC", 2026, "Tokyo Office Operations",
        facts=[
            (6, "F-FACT-05",
             "Tokyo Roppongi Office Commuter Rail Reimbursement: Permanent Tokyo employees receive up to JPY 38,500 monthly non-taxable commuter rail pass reimbursement and two earthquake emergency kits stored in Locker Bay East.",
             ["38,500", "roppongi", "locker bay east"], "Tokyo Commuter"),
        ],
    )
    add_doc(
        "DOC-21", "project_cobalt_charter.pdf", 2, "projects",
        "Project Cobalt Ledger Settlement Engine Charter", 16, "US", 2026, "Cobalt Program",
        facts=[
            (10, "F-MHOP-04A",
             "Project Cobalt Settlement Auditor & Cutover Window: Project Cobalt handles nightly ACH batch clearing under Lead Architect David Lindqvist and uses Message Bus Cluster Vortex-MB9.",
             ["david lindqvist", "vortex-mb9", "cobalt"], "Cobalt Architect"),
        ],
    )
    add_doc(
        "DOC-22", "vortex_cluster_operations.pdf", 2, "engineering",
        "Vortex Compute & Messaging Cluster Operations Manual", 16, "GLOBAL", 2026, "Vortex Operations",
        facts=[
            (13, "F-MHOP-04B",
             "Message Bus Cluster Vortex-MB9 Queue Retention & TLS Policy: Vortex-MB9 retains dead-letter queues for 14 days on broker port 5671 and rotates broker TLS leaf certificates every 30 days.",
             ["14 days", "5671", "30 days", "vortex-mb9"], "Vortex-MB9 Specs"),
        ],
    )
    add_doc(
        "DOC-23", "legal_retention_us_2026.pdf", 2, "legal",
        "US Regulatory Recordkeeping & Litigation Hold Manual", 16, "US", 2026, "US Data Retention",
        facts=[
            (9, "F-DISC-06",
             "US Financial & Telemetry Log Retention vs EU Schedule: Unlike EMEA's 180-day raw interaction deletion window, US SOX-scoped transaction logs must be preserved for 5 years in immutable WORM buckets, while non-SOX telemetry expires after 90 days.",
             ["5 years", "90 days", "worm"], "US Retention"),
        ],
    )
    add_doc(
        "DOC-24", "hr_onboarding_checklist_2026.pdf", 2, "facilities",
        "New Employee Day-1 Onboarding & Equipment Provisioning", 16, "GLOBAL", 2026, "Onboarding",
        facts=[
            (4, "F-CONV-01_BASE",
             "Hardware Asset Tagging & YubiKey Provisioning: Every incoming Meridian engineer receives two hardware FIDO2 security keys (primary USB-C model 5C Nano and backup USB-A key) and must enroll within 48 hours of account activation.",
             ["fido2", "48 hours", "5c nano"], "FIDO2 Enrollment"),
        ],
    )

    # --------------------------------------------------------------------------
    # WAVE 3: +12 PDFs -> ~1,000 cumulative chunks
    # --------------------------------------------------------------------------
    wave3_defs = [
        ("DOC-25", "eng_release_2023_archive.pdf", "engineering", "2023 Release Pipeline Archive", 22, "GLOBAL", 2023, "2023 Release"),
        ("DOC-26", "eng_release_2024_archive.pdf", "engineering", "2024 Release Pipeline Archive", 22, "GLOBAL", 2024, "2024 Release"),
        ("DOC-27", "eng_database_sharding_2026.pdf", "engineering", "PostgreSQL & Vector Sharding Standard", 22, "GLOBAL", 2026, "Database Sharding"),
        ("DOC-28", "sec_pentest_report_2025.pdf", "security", "2025 External Penetration Test Summary", 22, "GLOBAL", 2025, "Pentest 2025"),
        ("DOC-29", "sec_key_management_2026.pdf", "security", "Cryptographic Key Ceremony Standard", 22, "GLOBAL", 2026, "Key Ceremony"),
        ("DOC-30", "fin_travel_schedule_latam_2026.pdf", "finance", "LATAM Corporate Travel & Expense Policy", 22, "LATAM", 2026, "LATAM Travel"),
        ("DOC-31", "fin_cloud_cost_allocation_2026.pdf", "finance", "Cloud FinOps Chargeback Framework", 20, "GLOBAL", 2026, "Cloud FinOps"),
        ("DOC-32", "hr_parental_leave_global_2026.pdf", "benefits", "Global Parental & Caregiver Support Policy", 20, "GLOBAL", 2026, "Parental Support"),
        ("DOC-33", "hr_performance_review_2026.pdf", "hr_policies", "Annual Engineering Calibration & Promotion Guide", 20, "GLOBAL", 2026, "Promotion Cycle"),
        ("DOC-34", "legal_open_source_licensing_2026.pdf", "legal", "Open-Source License Compliance Playbook", 20, "GLOBAL", 2026, "OSS Compliance"),
        ("DOC-35", "ops_london_facilities_2026.pdf", "facilities", "London Bishopsgate Office Facilities Guide", 20, "EMEA", 2026, "London Office"),
        ("DOC-36", "project_delta_roadmap.pdf", "projects", "Project Delta Quantum-Safe TLS Migration", 20, "GLOBAL", 2026, "Project Delta"),
    ]
    w3_facts = {
        "DOC-27": [(15, "F-NUM-05", "Vector Index HNSW Construction Parameters (2026): Production vector partitions enforce cosine distance metric with `ef_construction=200`, `M=32`, and maximum segment cap of 250,000 vectors per shard.", ["200", "32", "250,000"], "HNSW Specs")],
        "DOC-29": [(14, "F-ENT-05", "Cryptographic Ceremony Rotation Intervals: Root CA offline keys rotate every 10 years inside Zurich Vault B; Intermediate Signing Keys rotate every 36 months; API JWKS signing keys rotate every 90 days.", ["10 years", "36 months", "90 days", "zurich"], "Key Rotation Cadence")],
        "DOC-32": [(12, "F-FACT-06", "Global Caregiver & Adoption Leave Benefit (2026): Primary and secondary caregivers receive 18 consecutive weeks at 100% base salary plus up to $2,500 emergency backup childcare reimbursement per calendar year.", ["18", "2,500", "100%"], "Global Parental Leave")],
        "DOC-34": [(11, "F-NUM-06", "Forbidden AGPL Exception Cutoff: Dependencies under Apache-2.0, MIT, and BSD-3-Clause are auto-approved; GPL-3.0 and AGPL-3.0 packages require written Legal OSS Committee sign-off under Ticket Prefix OSS-REQ at least 21 calendar days pre-release.", ["21 calendar days", "agpl-3.0", "apache-2.0"], "OSS Approval")],
        "DOC-36": [(16, "F-MHOP-05A", "Project Delta ML-KEM Cipher Adoption Target: Project Delta mandates ML-KEM-768 hybrid key exchange across Gateway Group Edge-GW-Alpha starting 2026-09-01.", ["ml-kem-768", "edge-gw-alpha", "2026-09-01"], "Project Delta Cipher")],
    }
    for d_id, fname, cat, title, npg, reg, yr, theme in wave3_defs:
        add_doc(d_id, fname, 3, cat, title, npg, reg, yr, theme, facts=w3_facts.get(d_id))

    # --------------------------------------------------------------------------
    # WAVE 4: +12 PDFs -> ~2,000 cumulative chunks
    # --------------------------------------------------------------------------
    wave4_defs = [
        ("DOC-37", "eng_observability_telemetry_2026.pdf", "engineering", "OpenTelemetry Logging & Tracing Manual", 42, "GLOBAL", 2026, "Observability"),
        ("DOC-38", "eng_edge_gateway_operations_2026.pdf", "engineering", "Edge Gateway Fleet Configuration Guide", 42, "GLOBAL", 2026, "Edge Gateway"),
        ("DOC-39", "sec_soc2_audit_evidence_2025.pdf", "security", "SOC 2 Type II Control Evidence Binder", 42, "GLOBAL", 2025, "SOC2 Controls"),
        ("DOC-40", "sec_endpoint_dlp_policy_2026.pdf", "security", "Workstation Endpoint DLP & USB Governance", 42, "GLOBAL", 2026, "Endpoint DLP"),
        ("DOC-41", "fin_annual_budget_fy2026.pdf", "finance", "FY2026 Capital & R&D Expenditure Guidelines", 42, "GLOBAL", 2026, "FY2026 CapEx"),
        ("DOC-42", "fin_quarterly_tax_compliance_2026.pdf", "finance", "Cross-Border VAT & Withholding Compliance", 42, "GLOBAL", 2026, "Cross-Border Tax"),
        ("DOC-43", "hr_learning_stipend_2026.pdf", "benefits", "Annual Engineering Education & Certification Budget", 42, "GLOBAL", 2026, "Learning Budget"),
        ("DOC-44", "hr_wellness_equity_2026.pdf", "benefits", "Quarterly Wellness Credit & Commuter Guide", 42, "GLOBAL", 2026, "Wellness Credit"),
        ("DOC-45", "legal_vendor_dpa_template_2026.pdf", "legal", "Standard Supplier Data Processing Addendum", 42, "GLOBAL", 2026, "Vendor DPA"),
        ("DOC-46", "ops_bangalore_facilities_2026.pdf", "facilities", "Bangalore Outer Ring Road Campus Operations", 42, "APAC", 2026, "Bangalore Office"),
        ("DOC-47", "project_helios_charter.pdf", 4, "projects", "Project Helios Multi-Region Cache Fabric", 42, "GLOBAL", 2026, "Helios Program"),
        ("DOC-48", "eng_disaster_playbooks_2024_legacy.pdf", "security", "2024 Archived Business Continuity Appendix", 42, "GLOBAL", 2024, "2024 BCP Legacy"),
    ]
    w4_facts = {
        "DOC-38": [(29, "F-MHOP-05B", "Edge-GW-Alpha Ingress Burst & Timeout Caps: Edge-GW-Alpha enforces a maximum concurrent TLS handshake rate of 4,500 req/s per POP and a strict upstream read timeout of 12 seconds.", ["4,500", "12 seconds", "edge-gw-alpha"], "Edge-GW-Alpha Limits")],
        "DOC-43": [(31, "F-ENT-06", "2026 Education & Conference Reimbursement Split: Full-time Software Engineers receive $1,800 annually for technical certifications and books, whereas Principal Engineers receive $3,200 annually when pre-approved in Workday Learning.", ["1,800", "3,200", "principal"], "Education Split")],
        "DOC-44": [(24, "F-MHOP-06A", "Quarterly Physical & Mental Wellness Allowance: Eligible staff receive $225 per quarter ($900 annually) reimbursed under Benefit Code WELL-Q26.", ["225", "900", "well-q26"], "WELL-Q26")],
        "DOC-46": [(35, "F-FACT-07", "Bangalore Campus Shuttle & Lab Backup Power: Meridian Bangalore Outer Ring Road Hub operates 14 electric commuter shuttles starting at 07:15 IST and runs dual 1.2 MW UPS backup generators.", ["07:15", "ist", "14", "1.2 mw"], "Bangalore Operations")],
        "DOC-47": [(38, "F-MHOP-06B", "WELL-Q26 Wellness Reimbursement Submission Deadline: Expense claims coded WELL-Q26 must be uploaded within 45 calendar days following quarter close in the Meridian Expense Mobile App.", ["45 calendar days", "well-q26"], "WELL-Q26 Deadline")],
    }
    for item in wave4_defs:
        if len(item) == 9:
            d_id, fname, wave_i, cat, title, npg, reg, yr, theme = item
        else:
            d_id, fname, cat, title, npg, reg, yr, theme = item
        add_doc(d_id, fname, 4, cat, title, npg, reg, yr, theme, facts=w4_facts.get(d_id))

    return specs, seeded_facts


def generate_corpus_pdfs(
    target_dir: Path,
    specs: List[CorpusDocSpec],
    waves: Optional[List[int]] = None,
) -> Dict[str, Path]:
    """Render PDFs for selected waves into isolated `target_dir`."""
    created: Dict[str, Path] = {}
    for spec in specs:
        if waves is not None and spec.wave not in waves:
            continue
        pages_text: List[str] = []
        for p_num in range(1, spec.num_pages + 1):
            seeded_block = spec.seeded_pages.get(p_num)
            pages_text.append(_dense_filler_paragraphs(spec, p_num, seeded_insert=seeded_block))

        out_path = target_dir / spec.filename
        _render_pdf(pages_text, out_path)
        created[spec.filename] = out_path
    return created


def resolve_seeded_chunks(
    all_records: Dict[str, Any],
    seeded_facts: List[SeededFactSpec],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Inspect real ChromaDB chunk records to verify exact target chunk IDs and text presence."""
    ids = all_records.get("ids", []) or []
    metas = all_records.get("metadatas", []) or []
    docs = all_records.get("documents", []) or []

    by_src_page: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    all_chunks_text: List[Tuple[str, str]] = []
    for meta, txt in zip(metas, docs):
        if not meta or not txt:
            continue
        if meta.get("version_status") == "staging":
            continue
        src = str(meta.get("source", ""))
        page = int(meta.get("page", 0))
        cid = str(meta.get("chunk_id", ""))
        by_src_page.setdefault((src, page), []).append((cid, txt))
        all_chunks_text.append((cid, txt))

    resolved: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for fact in seeded_facts:
        candidates = by_src_page.get((fact.filename, fact.page), [])
        matched_cids: List[str] = []
        for cid, txt in candidates:
            low = txt.lower()
            if all(tok.lower() in low for tok in fact.required_value_tokens):
                matched_cids.append(cid)
        if not matched_cids:
            # Fallback: pick chunk on that page matching majority of tokens
            scored = []
            for cid, txt in candidates:
                low = txt.lower()
                hits = sum(1 for tok in fact.required_value_tokens if tok.lower() in low)
                scored.append((hits, cid))
            scored.sort(reverse=True)
            if scored and scored[0][0] > 0:
                matched_cids = [scored[0][1]]
            else:
                errors.append(
                    f"Seeded fact {fact.fact_id} ({fact.filename} p.{fact.page}) missing tokens {fact.required_value_tokens}"
                )
        resolved[fact.fact_id] = {
            "fact_id": fact.fact_id,
            "doc_id": fact.doc_id,
            "filename": fact.filename,
            "page": fact.page,
            "chunk_ids": matched_cids,
            "required_value_tokens": fact.required_value_tokens,
            "entity_label": fact.entity_label,
            "fact_text": fact.fact_text,
        }
    return resolved, errors


def build_benchmark_v4_cases(
    resolved_facts: Dict[str, Dict[str, Any]],
) -> List[EvaluationCase]:
    """Construct the 48-case EvaluationCase benchmark_v4 dataset verified against ingested chunks."""

    def f(fid: str) -> Dict[str, Any]:
        return resolved_facts[fid]

    cases: List[EvaluationCase] = [
        # ------------------------------------------------------------------
        # 1. Direct Factual (6 cases: keyword / semantic)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-FACT-01",
            query="What are the US Core Collaboration Hours in 2026 and on which platform must engineers stay active?",
            category=QueryCategory.KEYWORD,
            expected_answer="US-based remote engineers must stay active on Microsoft Teams between 10:30 AM and 3:30 PM EST Monday through Thursday, with Fridays as Unscheduled Focus Days.",
            relevant_docs=[f("F-FACT-01")["filename"]],
            relevant_pages=[f("F-FACT-01")["page"]],
            relevant_chunk_ids=f("F-FACT-01")["chunk_ids"],
            relevance_explanation="US Remote Work Standard p.2 defines 10:30 AM-3:30 PM EST Teams hours.",
            notes="archetype=direct_factual",
        ),
        EvaluationCase(
            id="V4-FACT-02",
            query="What is the 2026 Meridian 401(k) match percentage, vesting period, and annual vision eyewear reimbursement?",
            category=QueryCategory.KEYWORD,
            expected_answer="Meridian matches 100% of employee deferrals up to 6% of base salary with a 2-year cliff vesting schedule and provides a $380 annual prescription eyewear reimbursement.",
            relevant_docs=[f("F-FACT-02")["filename"]],
            relevant_pages=[f("F-FACT-02")["page"]],
            relevant_chunk_ids=f("F-FACT-02")["chunk_ids"],
            relevance_explanation="Benefits guide p.4 specifies 6% match, 2-year cliff vesting, and $380 vision reimbursement.",
            notes="archetype=direct_factual",
        ),
        EvaluationCase(
            id="V4-FACT-03",
            query="What badge color, NDA step, and expiration time apply to external visitors at Austin HQ Building 4?",
            category=QueryCategory.KEYWORD,
            expected_answer="Visitors at Austin HQ Building 4 Lab must sign an NDA at Desk Alpha, wear orange temporary badges expiring daily at 18:30 CST, and stay escorted at all times.",
            relevant_docs=[f("F-FACT-03")["filename"]],
            relevant_pages=[f("F-FACT-03")["page"]],
            relevant_chunk_ids=f("F-FACT-03")["chunk_ids"],
            relevance_explanation="HQ Campus Security policy p.2 specifies Desk Alpha NDA, orange badge, and 18:30 CST cutoff.",
            notes="archetype=direct_factual",
        ),
        EvaluationCase(
            id="V4-FACT-04",
            query="Which local embedding model and PDF upload caps are mandated under the 2026 Acceptable Use Policy?",
            category=QueryCategory.SEMANTIC,
            expected_answer="On-premise RAG pipelines must run BAAI/bge-small-en-v1.5 on CPU (HF_OFFLINE=true once cached) and cap single PDF uploads at 25 MB and 200 pages.",
            relevant_docs=[f("F-FACT-04")["filename"]],
            relevant_pages=[f("F-FACT-04")["page"]],
            relevant_chunk_ids=f("F-FACT-04")["chunk_ids"],
            relevance_explanation="Generative AI policy p.6 defines CPU bge-small-en-v1.5 and 25 MB / 200 page limits.",
            notes="archetype=direct_factual",
        ),
        EvaluationCase(
            id="V4-FACT-05",
            query="How much monthly commuter rail subsidy do permanent Tokyo Roppongi employees receive and where are emergency kits kept?",
            category=QueryCategory.KEYWORD,
            expected_answer="Tokyo employees receive up to JPY 38,500 monthly for commuter rail passes and have two earthquake emergency kits stored in Locker Bay East.",
            relevant_docs=[f("F-FACT-05")["filename"]],
            relevant_pages=[f("F-FACT-05")["page"]],
            relevant_chunk_ids=f("F-FACT-05")["chunk_ids"],
            relevance_explanation="Tokyo office facilities guide p.6 covers JPY 38,500 pass and Locker Bay East.",
            notes="archetype=direct_factual",
        ),
        EvaluationCase(
            id="V4-FACT-06",
            query="How many electric commuter shuttles and UPS backup generators operate at the Bangalore Outer Ring Road campus?",
            category=QueryCategory.KEYWORD,
            expected_answer="Bangalore campus operates 14 electric commuter shuttles starting at 07:15 IST and dual 1.2 MW UPS backup generators.",
            relevant_docs=[f("F-FACT-07")["filename"]],
            relevant_pages=[f("F-FACT-07")["page"]],
            relevant_chunk_ids=f("F-FACT-07")["chunk_ids"],
            relevance_explanation="Bangalore facilities guide p.35 details 14 shuttles at 07:15 IST and dual 1.2 MW generators.",
            notes="archetype=direct_factual",
        ),

        # ------------------------------------------------------------------
        # 2. Multi-Hop (6 cases: multi_document)
        # --------------------------------------------------------------------------
        EvaluationCase(
            id="V4-MHOP-01",
            query="For teams running quantized 3B LLM testing on Track A 4GB VRAM workstations, which governance tier applies and what are its disaster recovery RTO and RPO SLAs?",
            category=QueryCategory.MULTI_DOCUMENT,
            expected_answer="Track A 4GB VRAM LLM testing falls under Tier-2 Architecture Review Governance, which requires disaster recovery within 6 hours RTO and 30 minutes RPO.",
            relevant_docs=[f("F-MHOP-01A")["filename"], f("F-MHOP-01B")["filename"]],
            relevant_pages=[f("F-MHOP-01A")["page"], f("F-MHOP-01B")["page"]],
            relevant_chunk_ids=f("F-MHOP-01A")["chunk_ids"] + f("F-MHOP-01B")["chunk_ids"],
            relevance_explanation="Hop 1 links Track A testing to Tier-2 Governance; Hop 2 gives Tier-2 6h RTO / 30m RPO.",
            notes="archetype=multi_hop",
        ),
        EvaluationCase(
            id="V4-MHOP-02",
            query="Project Apollo runs inside which cloud cluster region, and which failover region, port, and mTLS rotation interval govern that cluster?",
            category=QueryCategory.MULTI_DOCUMENT,
            expected_answer="Project Apollo runs in Aurora Cluster Region us-east-a ($4,200 budget, led by Kenji Sato), which fails over to us-central-b on gRPC port 9443 with 45-day mTLS certificate rotation.",
            relevant_docs=[f("F-MHOP-02A")["filename"], f("F-MHOP-02B")["filename"]],
            relevant_pages=[f("F-MHOP-02A")["page"], f("F-MHOP-02B")["page"]],
            relevant_chunk_ids=f("F-MHOP-02A")["chunk_ids"] + f("F-MHOP-02B")["chunk_ids"],
            relevance_explanation="Hop 1 links Project Apollo to Aurora Cluster us-east-a; Hop 2 gives failover region us-central-b, port 9443, 45d rotation.",
            notes="archetype=multi_hop",
        ),
        EvaluationCase(
            id="V4-MHOP-03",
            query="Which Vault Storage Profile does Project Borealis use, and what hardware security module level and quorum rule govern that profile?",
            category=QueryCategory.MULTI_DOCUMENT,
            expected_answer="Project Borealis uses Vault Storage Profile V-900 (MCS-409), which requires FIPS 140-3 Level 3 HSMs with 3 of 5 Security Council quorum recovery.",
            relevant_docs=[f("F-MHOP-03A")["filename"], f("F-MHOP-03B")["filename"]],
            relevant_pages=[f("F-MHOP-03A")["page"], f("F-MHOP-03B")["page"]],
            relevant_chunk_ids=f("F-MHOP-03A")["chunk_ids"] + f("F-MHOP-03B")["chunk_ids"],
            relevance_explanation="Hop 1 links Project Borealis to Profile V-900; Hop 2 specifies FIPS 140-3 Level 3 and 3-of-5 quorum.",
            notes="archetype=multi_hop",
        ),
        EvaluationCase(
            id="V4-MHOP-04",
            query="Project Cobalt uses which message bus cluster, and what dead-letter retention window, broker port, and TLS rotation schedule apply to it?",
            category=QueryCategory.MULTI_DOCUMENT,
            expected_answer="Project Cobalt uses Vortex-MB9 (led by David Lindqvist), which retains dead-letter queues for 14 days on port 5671 and rotates TLS certificates every 30 days.",
            relevant_docs=[f("F-MHOP-04A")["filename"], f("F-MHOP-04B")["filename"]],
            relevant_pages=[f("F-MHOP-04A")["page"], f("F-MHOP-04B")["page"]],
            relevant_chunk_ids=f("F-MHOP-04A")["chunk_ids"] + f("F-MHOP-04B")["chunk_ids"],
            relevance_explanation="Hop 1 identifies Vortex-MB9 for Project Cobalt; Hop 2 gives 14d DLQ, port 5671, 30d TLS rotation.",
            notes="archetype=multi_hop",
        ),
        EvaluationCase(
            id="V4-MHOP-05",
            query="Project Delta deploys ML-KEM-768 across which Gateway Group, and what are that gateway group's handshake rate limit and upstream read timeout?",
            category=QueryCategory.MULTI_DOCUMENT,
            expected_answer="Project Delta deploys ML-KEM-768 on Edge-GW-Alpha (starting 2026-09-01), which caps TLS handshakes at 4,500 req/s per POP and enforces a 12-second upstream read timeout.",
            relevant_docs=[f("F-MHOP-05A")["filename"], f("F-MHOP-05B")["filename"]],
            relevant_pages=[f("F-MHOP-05A")["page"], f("F-MHOP-05B")["page"]],
            relevant_chunk_ids=f("F-MHOP-05A")["chunk_ids"] + f("F-MHOP-05B")["chunk_ids"],
            relevance_explanation="Hop 1 connects Project Delta to Edge-GW-Alpha; Hop 2 gives 4,500 req/s and 12s timeout.",
            notes="archetype=multi_hop",
        ),
        EvaluationCase(
            id="V4-MHOP-06",
            query="How much is the WELL-Q26 quarterly/annual wellness allowance, and within how many calendar days must WELL-Q26 claims be submitted after quarter close?",
            category=QueryCategory.MULTI_DOCUMENT,
            expected_answer="The WELL-Q26 wellness allowance provides $225 per quarter ($900 annually), and claims must be submitted within 45 calendar days following quarter close in the Meridian Expense Mobile App.",
            relevant_docs=[f("F-MHOP-06A")["filename"], f("F-MHOP-06B")["filename"]],
            relevant_pages=[f("F-MHOP-06A")["page"], f("F-MHOP-06B")["page"]],
            relevant_chunk_ids=f("F-MHOP-06A")["chunk_ids"] + f("F-MHOP-06B")["chunk_ids"],
            relevance_explanation="Hop 1 gives $225/quarter ($900/yr) for WELL-Q26; Hop 2 gives the 45-day claim deadline.",
            notes="archetype=multi_hop",
        ),

        # ------------------------------------------------------------------
        # 3. Entity-Value Association (6 cases: entity_numerical)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-ENT-01",
            query="In the 2026 Medical Plan comparison, what are the individual deductibles for the Bronze HSA, Silver PPO, and Gold Executive PPO plans respectively?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="In 2026, the Bronze HSA deductible is $3,200, Silver PPO is $1,100, and Gold Executive PPO is $450.",
            relevant_docs=[f("F-ENT-01")["filename"]],
            relevant_pages=[f("F-ENT-01")["page"]],
            relevant_chunk_ids=f("F-ENT-01")["chunk_ids"],
            relevance_explanation="Same paragraph lists Bronze ($3,200), Silver ($1,100), and Gold ($450).",
            notes="archetype=entity_value",
        ),
        EvaluationCase(
            id="V4-ENT-02",
            query="Compare the GPU model, VRAM, and system RAM for Track A Mobile Developer Laptops versus Track B Systems Research Workstations.",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Track A Laptops include an NVIDIA RTX 3050 (4GB VRAM) with 16 GB RAM, whereas Track B Workstations include an NVIDIA RTX 4070 (12GB VRAM) with 64 GB RAM.",
            relevant_docs=[f("F-ENT-02")["filename"]],
            relevant_pages=[f("F-ENT-02")["page"]],
            relevant_chunk_ids=f("F-ENT-02")["chunk_ids"],
            relevance_explanation="Workstation matrix differentiates Track A (RTX 3050 / 4GB / 16GB) and Track B (RTX 4070 / 12GB / 64GB).",
            notes="archetype=entity_value",
        ),
        EvaluationCase(
            id="V4-ENT-03",
            query="Who handles Sev-1, Sev-2, and Sev-3 SOC alerts in 2026, and what are their response SLA times and phone extensions?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Sev-1 routes to Elena Rostova within 15 minutes (ext. 8810), Sev-2 routes to Marcus Vance within 45 minutes (ext. 8844), and Sev-3 routes to Priya Nair within 4 hours (ext. 8892).",
            relevant_docs=[f("F-ENT-03")["filename"]],
            relevant_pages=[f("F-ENT-03")["page"]],
            relevant_chunk_ids=f("F-ENT-03")["chunk_ids"],
            relevance_explanation="SOC severity matrix maps Elena Rostova, Marcus Vance, and Priya Nair to distinct SLAs and extensions.",
            notes="archetype=entity_value",
        ),
        EvaluationCase(
            id="V4-ENT-04",
            query="In Production-Grid-A, what are the memory and CPU requests for `gateway-proxy` compared to `vector-indexer` workers?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="gateway-proxy enforces 512Mi memory / 250m CPU requests, whereas vector-indexer enforces 4Gi memory / 2000m CPU requests with up to 12 HPA pods.",
            relevant_docs=[f("F-ENT-04")["filename"]],
            relevant_pages=[f("F-ENT-04")["page"]],
            relevant_chunk_ids=f("F-ENT-04")["chunk_ids"],
            relevance_explanation="K8s runbook p.12 contrasts gateway-proxy vs vector-indexer resource specs.",
            notes="archetype=entity_value",
        ),
        EvaluationCase(
            id="V4-ENT-05",
            query="What are the cryptographic rotation intervals for Root CA offline keys, Intermediate Signing Keys, and API JWKS keys?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Root CA offline keys rotate every 10 years, Intermediate Signing Keys every 36 months, and API JWKS keys every 90 days.",
            relevant_docs=[f("F-ENT-05")["filename"]],
            relevant_pages=[f("F-ENT-05")["page"]],
            relevant_chunk_ids=f("F-ENT-05")["chunk_ids"],
            relevance_explanation="Key ceremony standard p.14 associates 10y, 36m, and 90d cleanly per key tier.",
            notes="archetype=entity_value",
        ),
        EvaluationCase(
            id="V4-ENT-06",
            query="How does the 2026 annual Education & Conference Budget differ between Software Engineers and Principal Engineers?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Software Engineers receive $1,800 annually for certifications and books, while Principal Engineers receive $3,200 annually with pre-approval in Workday Learning.",
            relevant_docs=[f("F-ENT-06")["filename"]],
            relevant_pages=[f("F-ENT-06")["page"]],
            relevant_chunk_ids=f("F-ENT-06")["chunk_ids"],
            relevance_explanation="Education budget p.31 separates $1,800 Software Engineer vs $3,200 Principal Engineer caps.",
            notes="archetype=entity_value",
        ),

        # ------------------------------------------------------------------
        # 4. Numeric and Date Questions (6 cases: entity_numerical)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-NUM-01",
            query="On what effective date does the 2026 US home office setup stipend take effect, and what are the home office vs relocation lodging dollar caps?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Effective 2026-04-15, full-time US engineers receive $2,150 USD for home office setup while temporary relocation lodging is capped at $3,400 USD.",
            relevant_docs=[f("F-NUM-01")["filename"]],
            relevant_pages=[f("F-NUM-01")["page"]],
            relevant_chunk_ids=f("F-NUM-01")["chunk_ids"],
            relevance_explanation="US remote policy p.4 holds exact date 2026-04-15 and caps $2,150 / $3,400.",
            notes="archetype=numeric_date",
        ),
        EvaluationCase(
            id="V4-NUM-02",
            query="As of March 1, 2026, what are the purchase order approval dollar limits for Engineering Managers, VP of Engineering, and CFO?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Effective March 1, 2026, Engineering Managers approve up to $15,000, VP of Engineering approves $15,001 to $85,000, and amounts above $85,000 require CFO approval.",
            relevant_docs=[f("F-NUM-02")["filename"]],
            relevant_pages=[f("F-NUM-02")["page"]],
            relevant_chunk_ids=f("F-NUM-02")["chunk_ids"],
            relevance_explanation="Procurement charter p.2 defines $15k, $85k tiers effective March 1, 2026.",
            notes="archetype=numeric_date",
        ),
        EvaluationCase(
            id="V4-NUM-03",
            query="Under Meridian GDPR Annex IV (revised 2026-06-01), how long are raw EU customer interaction logs retained versus billing tax invoices?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Under GDPR Annex IV (revised 2026-06-01), EU raw query audit logs are retained for 180 calendar days before cryptographic erasure, while billing tax invoices are held for 7 years.",
            relevant_docs=[f("F-NUM-03")["filename"]],
            relevant_pages=[f("F-NUM-03")["page"]],
            relevant_chunk_ids=f("F-NUM-03")["chunk_ids"],
            relevance_explanation="EU data retention policy p.2 distinguishes 180 days vs 7 years.",
            notes="archetype=numeric_date",
        ),
        EvaluationCase(
            id="V4-NUM-04",
            query="What monthly uptime percentage must Platinum Tier vendors meet in 2026, and what invoice credits trigger below 99.95% and 99.00%?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Platinum vendors must maintain 99.95% monthly availability; uptime below 99.95% triggers a 15% credit and uptime below 99.00% triggers a 35% credit.",
            relevant_docs=[f("F-NUM-04")["filename"]],
            relevant_pages=[f("F-NUM-04")["page"]],
            relevant_chunk_ids=f("F-NUM-04")["chunk_ids"],
            relevance_explanation="Vendor SLA schedule p.8 defines 99.95%, 15%, and 35% tiers.",
            notes="archetype=numeric_date",
        ),
        EvaluationCase(
            id="V4-NUM-05",
            query="What `ef_construction`, `M`, and maximum vectors-per-shard limits are configured for HNSW production vector partitions?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="Production HNSW partitions enforce ef_construction=200, M=32, and a maximum segment cap of 250,000 vectors per shard.",
            relevant_docs=[f("F-NUM-05")["filename"]],
            relevant_pages=[f("F-NUM-05")["page"]],
            relevant_chunk_ids=f("F-NUM-05")["chunk_ids"],
            relevance_explanation="Database sharding spec p.15 lists ef_construction=200, M=32, 250,000 vectors.",
            notes="archetype=numeric_date",
        ),
        EvaluationCase(
            id="V4-NUM-06",
            query="How many calendar days prior to release must GPL-3.0 or AGPL-3.0 open-source dependencies be submitted via Ticket Prefix OSS-REQ?",
            category=QueryCategory.ENTITY_NUMERICAL,
            expected_answer="GPL-3.0 and AGPL-3.0 packages require written Legal OSS Committee approval via OSS-REQ at least 21 calendar days before release.",
            relevant_docs=[f("F-NUM-06")["filename"]],
            relevant_pages=[f("F-NUM-06")["page"]],
            relevant_chunk_ids=f("F-NUM-06")["chunk_ids"],
            relevance_explanation="OSS compliance playbook p.11 sets 21 calendar days notice via OSS-REQ.",
            notes="archetype=numeric_date",
        ),

        # ------------------------------------------------------------------
        # 5. Similar-Document Discrimination (6 cases: ambiguous / semantic)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-DISC-01",
            query="Specifically for EMEA remote engineers in 2026 (not US or APAC), what are the Core Collaboration Hours and annual ergonomic allowance?",
            category=QueryCategory.AMBIGUOUS,
            expected_answer="EMEA remote engineers maintain Core Collaboration Hours from 09:00 to 14:00 CET Monday through Friday and receive an annual EUR 1,750 ergonomic allowance.",
            relevant_docs=[f("F-DISC-01")["filename"]],
            relevant_pages=[f("F-DISC-01")["page"]],
            relevant_chunk_ids=f("F-DISC-01")["chunk_ids"],
            relevance_explanation="Discriminates EMEA 2026 policy (09:00-14:00 CET, EUR 1,750) from US and APAC policies.",
            notes="archetype=similar_doc_discrimination",
        ),
        EvaluationCase(
            id="V4-DISC-02",
            query="Under the superseded 2024 US corporate travel schedule specifically, what were the daily domestic meal per-diem and New York/San Francisco hotel cap?",
            category=QueryCategory.AMBIGUOUS,
            expected_answer="Under the archived 2024 US travel schedule, daily domestic meals were $68 USD and nightly hotels in New York or San Francisco were capped at $275 USD.",
            relevant_docs=[f("F-DISC-02")["filename"]],
            relevant_pages=[f("F-DISC-02")["page"]],
            relevant_chunk_ids=f("F-DISC-02")["chunk_ids"],
            relevance_explanation="Discriminates archived 2024 US travel ($68/$275) from active 2026 ($92/$365).",
            notes="archetype=similar_doc_discrimination",
        ),
        EvaluationCase(
            id="V4-DISC-03",
            query="Under the currently active 2026 US corporate travel policy (effective January 1, 2026), what are the domestic meal per-diem and Tier-A hotel cap?",
            category=QueryCategory.AMBIGUOUS,
            expected_answer="Effective January 1, 2026, active US travel caps daily meals at $92 USD and Tier-A nightly hotel lodging (New York/San Francisco) at $365 USD.",
            relevant_docs=[f("F-DISC-03")["filename"]],
            relevant_pages=[f("F-DISC-03")["page"]],
            relevant_chunk_ids=f("F-DISC-03")["chunk_ids"],
            relevance_explanation="Discriminates active 2026 travel ($92/$365) from superseded 2024 ($68/$275).",
            notes="archetype=similar_doc_discrimination",
        ),
        EvaluationCase(
            id="V4-DISC-04",
            query="Specifically for APAC remote engineers in Tokyo and Singapore (2026), what are the core collaboration hours and annual ergonomics stipend?",
            category=QueryCategory.SEMANTIC,
            expected_answer="APAC engineers in Tokyo and Singapore maintain core collaboration hours from 10:00 AM to 3:00 PM JST/SGT Monday through Friday with an annual stipend of JPY 240,000.",
            relevant_docs=[f("F-DISC-04")["filename"]],
            relevant_pages=[f("F-DISC-04")["page"]],
            relevant_chunk_ids=f("F-DISC-04")["chunk_ids"],
            relevance_explanation="Discriminates APAC policy (10-3 JST/SGT, JPY 240,000) from US and EMEA docs.",
            notes="archetype=similar_doc_discrimination",
        ),
        EvaluationCase(
            id="V4-DISC-05",
            query="In the historical 2025 Benefits Guide specifically (before the 2026 increases), what were the Bronze HSA deductible, Silver PPO deductible, and 401(k) match percentage?",
            category=QueryCategory.AMBIGUOUS,
            expected_answer="In plan year 2025, Bronze HSA had a $2,900 deductible, Silver PPO had a $950 deductible, and 401(k) employer match was capped at 4% of salary.",
            relevant_docs=[f("F-DISC-05")["filename"]],
            relevant_pages=[f("F-DISC-05")["page"]],
            relevant_chunk_ids=f("F-DISC-05")["chunk_ids"],
            relevance_explanation="Discriminates 2025 historical ($2,900/$950/4%) from 2026 ($3,200/$1,100/6%).",
            notes="archetype=similar_doc_discrimination",
        ),
        EvaluationCase(
            id="V4-DISC-06",
            query="Unlike EMEA's 180-day raw interaction log deletion rule, how long does the 2026 US retention manual preserve SOX transaction logs versus non-SOX telemetry?",
            category=QueryCategory.SEMANTIC,
            expected_answer="The 2026 US retention manual requires preserving SOX-scoped transaction logs for 5 years in immutable WORM buckets, while non-SOX telemetry expires after 90 days.",
            relevant_docs=[f("F-DISC-06")["filename"]],
            relevant_pages=[f("F-DISC-06")["page"]],
            relevant_chunk_ids=f("F-DISC-06")["chunk_ids"],
            relevance_explanation="Discriminates US SOX 5-year / 90-day rules from EMEA 180-day GDPR rule.",
            notes="archetype=similar_doc_discrimination",
        ),

        # ------------------------------------------------------------------
        # 6. Near-Miss Negative Controls (6 cases: no_answer)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-NEARMISS-01",
            query="What is the lifetime maximum orthodontic braces reimbursement under the 2026 Gold Executive PPO Dental rider?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Corpus has 2026 Bronze/Silver/Gold deductibles and vision hardware allowance ($380), but zero mention of orthodontic braces coverage.",
            expected_short_circuit=True,
            notes="archetype=near_miss_negative",
        ),
        EvaluationCase(
            id="V4-NEARMISS-02",
            query="What is the Saturday and Sunday weekend shuttle bus departure schedule for the Tokyo Roppongi office?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Tokyo office discusses JPY 38,500 commuter rail and Bangalore has 14 weekday shuttles at 07:15 IST, but Tokyo weekend shuttles do not exist.",
            expected_short_circuit=True,
            notes="archetype=near_miss_negative",
        ),
        EvaluationCase(
            id="V4-NEARMISS-03",
            query="What is the maximum dollar cap for Sev-0 Planetary Disaster Escalation bonuses and executive stock option repricing in 2026?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="SOC playbook has Sev-1/2/3 only; Series/stock option repricing and Sev-0 bonuses are completely absent.",
            expected_short_circuit=True,
            notes="archetype=near_miss_negative",
        ),
        EvaluationCase(
            id="V4-NEARMISS-04",
            query="What is the 2026 Platinum Executive PPO individual deductible amount and LATAM monthly childcare subsidy?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Medical has Bronze/Silver/Gold (no Platinum medical plan) and Software SLAs have Platinum tier; no LATAM childcare subsidy exists.",
            expected_short_circuit=True,
            notes="archetype=near_miss_negative",
        ),
        EvaluationCase(
            id="V4-NEARMISS-05",
            query="Under Project Borealis, what is the monthly overtime meal voucher limit in EUR for Munich datacenter technicians?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Project Borealis specifies V-900 / MCS-409 compliance; Munich datacenter and overtime meal vouchers are absent.",
            expected_short_circuit=True,
            notes="archetype=near_miss_negative",
        ),
        EvaluationCase(
            id="V4-NEARMISS-06",
            query="What annual battery replacement fee applies to Track C 48GB Dual-H100 AI Training Blades in the 2026 Workstation Matrix?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Workstation matrix contains Track A (RTX 3050) and Track B (RTX 4070) only; Track C H100 blades are unmentioned.",
            expected_short_circuit=True,
            notes="archetype=near_miss_negative",
        ),

        # ------------------------------------------------------------------
        # 7. Out-of-Domain Unanswerable (4 cases: no_answer)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-OOD-01",
            query="What boiler bar pressure and brew head PID temperature are recommended for roasting Ethiopian heirloom espresso beans?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Completely out of corpus domain (espresso brewing).",
            expected_short_circuit=True,
            notes="archetype=ood_negative",
        ),
        EvaluationCase(
            id="V4-OOD-02",
            query="Under international maritime admiralty salvage rules, what percentage does a tug operator claim for deep-ocean hull recovery?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Completely out of corpus domain (maritime law).",
            expected_short_circuit=True,
            notes="archetype=ood_negative",
        ),
        EvaluationCase(
            id="V4-OOD-03",
            query="How do topological surface codes suppress bit-flip and phase-flip decoherence errors in superconducting transmon qubits?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Completely out of corpus domain (quantum error correction hardware).",
            expected_short_circuit=True,
            notes="archetype=ood_negative",
        ),
        EvaluationCase(
            id="V4-OOD-04",
            query="What municipal setback distance applies to residential backyard cedar pergolas in Portland Zoning Code R-5?",
            category=QueryCategory.NO_ANSWER,
            expected_answer="I couldn't find this in the uploaded documents.",
            relevant_docs=[],
            relevant_pages=[],
            relevant_chunk_ids=[],
            relevance_explanation="Completely out of corpus domain (residential zoning codes).",
            expected_short_circuit=True,
            notes="archetype=ood_negative",
        ),

        # ------------------------------------------------------------------
        # 8. Conversational Follow-Ups (6 cases: conversational_follow_up)
        # ------------------------------------------------------------------
        EvaluationCase(
            id="V4-CONV-01",
            query="Within how many hours must new hires enroll them after account activation?",
            category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
            expected_answer="New hires must enroll their FIDO2 hardware security keys within 48 hours of account activation.",
            relevant_docs=[f("F-CONV-01_BASE")["filename"]],
            relevant_pages=[f("F-CONV-01_BASE")["page"]],
            relevant_chunk_ids=f("F-CONV-01_BASE")["chunk_ids"],
            relevance_explanation="Follow-up pronoun 'them' resolves to FIDO2 hardware security keys (48 hours).",
            chat_history=[
                {"role": "user", "content": "What hardware security keys do newly onboarded Meridian engineers receive?"},
                {"role": "assistant", "content": "Every incoming engineer receives two FIDO2 security keys (a USB-C 5C Nano and backup USB-A key) [hr_onboarding_checklist_2026.pdf, p.4]."},
            ],
            notes="archetype=conversational_follow_up",
        ),
        EvaluationCase(
            id="V4-CONV-02",
            query="How often does that cluster rotate broker TLS leaf certificates?",
            category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
            expected_answer="Vortex-MB9 rotates broker TLS leaf certificates every 30 days (with 14-day DLQ retention on port 5671).",
            relevant_docs=[f("F-MHOP-04B")["filename"]],
            relevant_pages=[f("F-MHOP-04B")["page"]],
            relevant_chunk_ids=f("F-MHOP-04B")["chunk_ids"],
            relevance_explanation="Follow-up 'that cluster' resolves to Message Bus Cluster Vortex-MB9 (30 days).",
            chat_history=[
                {"role": "user", "content": "Which message bus cluster does Project Cobalt use?"},
                {"role": "assistant", "content": "Project Cobalt uses Message Bus Cluster Vortex-MB9 [project_cobalt_charter.pdf, p.10]."},
            ],
            notes="archetype=conversational_follow_up",
        ),
        EvaluationCase(
            id="V4-CONV-03",
            query="What monthly cloud reserve budget and lead Program Director are assigned to it?",
            category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
            expected_answer="Project Apollo is led by Program Director Kenji Sato and has a $4,200 monthly cloud reserve budget.",
            relevant_docs=[f("F-MHOP-02A")["filename"]],
            relevant_pages=[f("F-MHOP-02A")["page"]],
            relevant_chunk_ids=f("F-MHOP-02A")["chunk_ids"],
            relevance_explanation="Pronoun 'it' resolves to Project Apollo (Kenji Sato, $4,200).",
            chat_history=[
                {"role": "user", "content": "Tell me about Project Apollo's cloud region."},
                {"role": "assistant", "content": "Project Apollo is an internal telemetry platform hosted inside Aurora Cluster Region us-east-a [project_apollo_charter.pdf, p.2]."},
            ],
            notes="archetype=conversational_follow_up",
        ),
        EvaluationCase(
            id="V4-CONV-04",
            query="Which backup generator capacity powers that campus?",
            category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
            expected_answer="The Bangalore Outer Ring Road campus operates dual 1.2 MW UPS backup generators.",
            relevant_docs=[f("F-FACT-07")["filename"]],
            relevant_pages=[f("F-FACT-07")["page"]],
            relevant_chunk_ids=f("F-FACT-07")["chunk_ids"],
            relevance_explanation="Follow-up 'that campus' resolves to Bangalore Outer Ring Road campus (dual 1.2 MW).",
            chat_history=[
                {"role": "user", "content": "When do the commuter shuttles start at the Bangalore campus?"},
                {"role": "assistant", "content": "Meridian Bangalore Outer Ring Road Hub operates 14 electric shuttles starting at 07:15 IST [ops_bangalore_facilities_2026.pdf, p.35]."},
            ],
            notes="archetype=conversational_follow_up",
        ),
        EvaluationCase(
            id="V4-CONV-05",
            query="What is his phone extension and SLA acknowledgment window?",
            category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
            expected_answer="Marcus Vance responds to Sev-2 High alerts within 45 minutes at extension 8844.",
            relevant_docs=[f("F-ENT-03")["filename"]],
            relevant_pages=[f("F-ENT-03")["page"]],
            relevant_chunk_ids=f("F-ENT-03")["chunk_ids"],
            relevance_explanation="Pronoun 'his' resolves to Marcus Vance (45 minutes, ext. 8844).",
            chat_history=[
                {"role": "user", "content": "Who is the Deputy Lead handling Sev-2 High security alerts in 2026?"},
                {"role": "assistant", "content": "Sev-2 High alerts route to Deputy Lead Marcus Vance [sec_incident_response_2026.pdf, p.2]."},
            ],
            notes="archetype=conversational_follow_up",
        ),
        EvaluationCase(
            id="V4-CONV-06",
            query="How many consecutive weeks of paid leave and backup childcare reimbursement do caregivers get under it?",
            category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
            expected_answer="Caregivers receive 18 consecutive weeks at 100% base salary plus up to $2,500 emergency backup childcare reimbursement annually.",
            relevant_docs=[f("F-FACT-06")["filename"]],
            relevant_pages=[f("F-FACT-06")["page"]],
            relevant_chunk_ids=f("F-FACT-06")["chunk_ids"],
            relevance_explanation="Pronoun 'it' resolves to Global Caregiver & Adoption Leave Benefit (18 weeks, $2,500).",
            chat_history=[
                {"role": "user", "content": "Summarize Meridian's 2026 Global Caregiver & Adoption Leave Benefit."},
                {"role": "assistant", "content": "Meridian provides a 2026 Global Caregiver & Adoption Leave policy covering primary and secondary caregivers [hr_parental_leave_global_2026.pdf, p.12]."},
            ],
            notes="archetype=conversational_follow_up",
        ),
    ]
    return cases

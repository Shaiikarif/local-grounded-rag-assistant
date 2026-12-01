"""Schema and loader for the Phase 6.1 Grounded Evaluation Dataset (v2.0).

Supports 32 comprehensive, document-grounded test cases covering:
1. Exact keyword queries
2. Semantic paraphrases
3. Numbers and named entities
4. Multi-document synthesis
5. Conversational follow-ups
6. Ambiguous / multi-target questions
7. Negative controls / unanswerable questions
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict, Any
import json


class QueryCategory(str, Enum):
    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    ENTITY_NUMERICAL = "entity_numerical"
    MULTI_DOCUMENT = "multi_document"
    CONVERSATIONAL_FOLLOW_UP = "conversational_follow_up"
    AMBIGUOUS = "ambiguous"
    NO_ANSWER = "no_answer"


@dataclass
class EvaluationCase:
    id: str
    query: str
    category: QueryCategory
    expected_answer: str
    relevant_docs: List[str]
    relevant_pages: List[int]
    relevant_chunk_ids: List[str] = field(default_factory=list)
    relevance_explanation: str = ""
    chat_history: Optional[List[Dict[str, str]]] = None
    expected_short_circuit: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["category"] = self.category.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationCase":
        data_copy = dict(data)
        data_copy["category"] = QueryCategory(data_copy["category"])
        return cls(**data_copy)


# Grounded Benchmark Dataset v2.0 (32 validated test cases)
BENCHMARK_CASES: List[EvaluationCase] = [
    # --------------------------------------------------------------------------
    # 1. Exact Keyword Questions (5 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-KW-01",
        query="What are the Core Collaboration Hours for engineering teams?",
        category=QueryCategory.KEYWORD,
        expected_answer="Core Collaboration Hours are between 11:00 AM and 3:00 PM EST, during which all team members must be reachable on Slack and available for meetings.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1"],
        relevance_explanation="Contains Section 3 defining Core Collaboration Hours between 11:00 AM and 3:00 PM EST.",
        notes="Exact term match on Core Collaboration Hours",
    ),
    EvaluationCase(
        id="TC-KW-02",
        query="What is the Acme 401(k) company matching percentage?",
        category=QueryCategory.KEYWORD,
        expected_answer="Acme matches 100% of employee salary deferrals up to 5% of annual base salary.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 1 of the benefits guide details 401(k) retirement matching (100% up to 5%).",
        notes="Exact lexical match on 401(k) and company match",
    ),
    EvaluationCase(
        id="TC-KW-03",
        query="Within how many hours must the Security Operations Center be notified of a suspected data leak?",
        category=QueryCategory.KEYWORD,
        expected_answer="The Security Operations Center (SOC) must be notified within 2 hours of detection.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1"],
        relevance_explanation="Section 4 details incident escalation requiring notification to the SOC within 2 hours.",
        notes="Keyword query targeting SOC notification deadline",
    ),
    EvaluationCase(
        id="TC-KW-04",
        query="What is the vision hardware prescription eyeglasses reimbursement allowance?",
        category=QueryCategory.KEYWORD,
        expected_answer="Acme provides a $300 annual reimbursement allowance for prescription eyeglasses or contact lenses.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 2 of the benefits guide specifies the $300 vision hardware allowance.",
        notes="Exact lexical match on vision hardware allowance",
    ),
    EvaluationCase(
        id="TC-KW-05",
        query="Which body must approve GPU Cloud Credits for training runs exceeding 8GB VRAM?",
        category=QueryCategory.KEYWORD,
        expected_answer="Projects requiring training runs exceeding 8GB VRAM must request cloud compute credits through the Architecture Review Board (ARB).",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 2 governs engineering hardware allocation and Architecture Review Board GPU credit requests.",
        notes="Exact match on Architecture Review Board and GPU cloud credits",
    ),

    # --------------------------------------------------------------------------
    # 2. Semantic / Paraphrased Queries (5 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-SEM-01",
        query="What are the rules and guidelines for working from home?",
        category=QueryCategory.SEMANTIC,
        expected_answer="Acme operates on a flexible asynchronous model with core coordination windows between 11:00 AM and 3:00 PM EST and 15-minute daily standups Monday through Thursday at 10:30 AM EST.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1"],
        relevance_explanation="Section 3 outlines remote work structure, asynchronous model, and daily sync schedules.",
        notes="Paraphrased query mapping working from home to remote work schedule",
    ),
    EvaluationCase(
        id="TC-SEM-02",
        query="How does the organization support parents who are expanding their family?",
        category=QueryCategory.SEMANTIC,
        expected_answer="Acme offers 16 weeks of fully paid parental leave for primary and secondary caregivers for birth, adoption, or foster placement, plus a phased return option at 80% schedule for 4 weeks at full pay.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Section 3 provides parental leave, phased return, and emergency childcare assistance.",
        notes="Paraphrased query mapping expanding families to parental leave benefits",
    ),
    EvaluationCase(
        id="TC-SEM-03",
        query="What restrictions exist regarding confidential source code and client privacy?",
        category=QueryCategory.SEMANTIC,
        expected_answer="Under no circumstances may proprietary codebase snippets or customer PII be pasted into public or commercial APIs.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 1 details strict data protection and bans pasting proprietary code or PII into public APIs.",
        notes="Semantic paraphrase for proprietary code and customer PII safeguards",
    ),
    EvaluationCase(
        id="TC-SEM-04",
        query="Does Acme offer financial help for employees using public transit to get to work?",
        category=QueryCategory.SEMANTIC,
        expected_answer="Acme offers a pre-tax transit subsidy of up to $280 monthly for train, bus, and vanpool commuters traveling to the downtown hub.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Section 4 defines the commuter transit pass program offering up to $280 monthly.",
        notes="Semantic paraphrase for commuter transit pass subsidy",
    ),
    EvaluationCase(
        id="TC-SEM-05",
        query="What preventive health services are covered without employee contribution?",
        category=QueryCategory.SEMANTIC,
        expected_answer="Acme pays 100% of employee premiums for preventive dental cleanings and annual comprehensive eye examinations.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 2 describes dental and vision coverage with 100% company-paid premiums for preventive exams.",
        notes="Semantic match for 100% company-paid preventive exams",
    ),

    # --------------------------------------------------------------------------
    # 3. Questions involving Specific Entities and Numbers (6 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-ENT-01",
        query="What is the maximum dollar reimbursement for the home office stipend?",
        category=QueryCategory.ENTITY_NUMERICAL,
        expected_answer="Each full-time engineer receives a one-time reimbursement of $1,500 USD for monitors, ergonomic seating, and networking.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 2 specifies the home office stipend limit of $1,500 USD.",
        notes="Exact entity & number lookup: $1,500 USD stipend",
    ),
    EvaluationCase(
        id="TC-ENT-02",
        query="Who is the primary incident commander and what is their phone extension?",
        category=QueryCategory.ENTITY_NUMERICAL,
        expected_answer="The primary security lead and Incident Commander is Sarah Chen (VP of Information Security), reachable at ext. 4042.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1"],
        relevance_explanation="Section 4 names Sarah Chen as Incident Commander at extension 4042.",
        notes="Entity & number lookup: Sarah Chen and extension 4042",
    ),
    EvaluationCase(
        id="TC-ENT-03",
        query="What is the individual deductible for the PPO Premier healthcare plan?",
        category=QueryCategory.ENTITY_NUMERICAL,
        expected_answer="The annual individual deductible is $500 for the PPO Premier plan (compared to $1,500 for the HSA plan).",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 2 provides the PPO Premier deductible ($500 individual).",
        notes="Numerical lookup: $500 deductible",
    ),
    EvaluationCase(
        id="TC-ENT-04",
        query="What is the annual individual deductible for the High Deductible HSA medical plan?",
        category=QueryCategory.ENTITY_NUMERICAL,
        expected_answer="The annual individual deductible is $1,500 for the HSA-eligible health plan.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 2 specifies the $1,500 individual deductible for the HSA plan.",
        notes="Numerical lookup: $1,500 HSA deductible",
    ),
    EvaluationCase(
        id="TC-ENT-05",
        query="What is the annual cap on reimbursement from the Childcare Emergency Fund?",
        category=QueryCategory.ENTITY_NUMERICAL,
        expected_answer="The Childcare Emergency Fund reimburses up to $1,000 annually for emergency backup child or elder care.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Section 3 specifies up to $1,000 annually for emergency backup child/elder care.",
        notes="Entity & numerical lookup: $1,000 emergency childcare fund",
    ),
    EvaluationCase(
        id="TC-ENT-06",
        query="What GPU model and VRAM capacity is included in the standard issue engineering workstation?",
        category=QueryCategory.ENTITY_NUMERICAL,
        expected_answer="The standard workstation is equipped with an NVIDIA RTX 3050 GPU with 4GB VRAM.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 2 details workstation specs including NVIDIA RTX 3050 GPU (4GB VRAM).",
        notes="Hardware entity lookup: NVIDIA RTX 3050 and 4GB VRAM",
    ),

    # --------------------------------------------------------------------------
    # 4. Multi-Document Synthesis Questions (4 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-MD-01",
        query="What is the remote equipment stipend for engineers, and what annual wellness stipend is provided?",
        category=QueryCategory.MULTI_DOCUMENT,
        expected_answer="Engineers receive a $1,500 USD one-time home office equipment stipend from the workplace policy, and full-time employees receive a $600 annual wellness credit ($150 quarterly) from the benefits guide.",
        relevant_docs=["sample_company_policy.pdf", "sample_benefits_guide.pdf"],
        relevant_pages=[1, 2],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0", "sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Requires synthesizing the $1,500 equipment stipend in policy PDF page 1 and the $600 wellness stipend in benefits PDF page 2.",
        notes="Cross-document synthesis: policy p.1 and benefits p.2",
    ),
    EvaluationCase(
        id="TC-MD-02",
        query="What is the notice requirement for vacation exceeding 3 days, and how many weeks of paid parental leave are offered?",
        category=QueryCategory.MULTI_DOCUMENT,
        expected_answer="PTO requests exceeding 3 consecutive days require at least two weeks advance submission, and employees receive 16 weeks of fully paid parental leave.",
        relevant_docs=["sample_company_policy.pdf", "sample_benefits_guide.pdf"],
        relevant_pages=[2, 2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1", "sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Requires combining PTO advance notice rules (policy PDF p.2) with parental leave duration (benefits PDF p.2).",
        notes="Cross-document synthesis: policy p.2 and benefits p.2",
    ),
    EvaluationCase(
        id="TC-MD-03",
        query="What are the local VRAM hardware limits on company laptops compared to the threshold for requesting cloud compute credits?",
        category=QueryCategory.MULTI_DOCUMENT,
        expected_answer="Standard engineering laptops have an NVIDIA RTX 3050 with 4GB VRAM, while training workloads exceeding 8GB VRAM must request cloud credits from the ARB.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 2 of company policy describes both the 4GB local laptop hardware limit and the >8GB cloud credit threshold.",
        notes="Multi-clause synthesis within hardware policy",
    ),
    EvaluationCase(
        id="TC-MD-04",
        query="At what time does the daily engineering standup meet, and what is the transit subsidy for commuting into the office?",
        category=QueryCategory.MULTI_DOCUMENT,
        expected_answer="Engineering teams hold a daily standup at 10:30 AM EST Monday through Thursday, and commuters can receive up to $280 monthly in pre-tax transit subsidies.",
        relevant_docs=["sample_company_policy.pdf", "sample_benefits_guide.pdf"],
        relevant_pages=[2, 2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1", "sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Combines standup schedule from policy PDF page 2 with commuter benefit from benefits PDF page 2.",
        notes="Cross-document synthesis: policy p.2 and benefits p.2",
    ),

    # --------------------------------------------------------------------------
    # 5. Conversational Follow-Up Questions (4 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-CONV-01",
        query="Where must they be logged and audited?",
        category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
        expected_answer="Local models must be logged in the company engineering registry and kept up-to-date with security patches.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 1 requires local open-weight AI models to be logged in the company engineering registry.",
        chat_history=[
            {"role": "user", "content": "What open-weight AI models are engineers allowed to run locally?"},
            {"role": "assistant", "content": "Engineers are permitted to use open-weight models such as Llama 3.2 3B and Qwen 2.5 7B via approved local runners like Ollama."},
        ],
        notes="Follow-up resolving 'they' to local open-weight AI models",
    ),
    EvaluationCase(
        id="TC-CONV-02",
        query="What is its individual annual deductible?",
        category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
        expected_answer="The annual individual deductible is $500 for the PPO Premier plan.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 2 defines the $500 deductible for the PPO plan referenced in conversation history.",
        chat_history=[
            {"role": "user", "content": "Tell me about the PPO medical coverage option."},
            {"role": "assistant", "content": "Acme provides PPO Premier coverage administered by BlueCross BlueShield effective the first of the month following hire."},
        ],
        notes="Follow-up resolving 'its' to PPO medical coverage",
    ),
    EvaluationCase(
        id="TC-CONV-03",
        query="What time does it take place and on which days?",
        category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
        expected_answer="The daily sync takes place at 10:30 AM EST from Monday through Thursday, with Friday being asynchronous.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1"],
        relevance_explanation="Section 3 defines the 10:30 AM EST Monday-Thursday standup schedule.",
        chat_history=[
            {"role": "user", "content": "Does the engineering team have a daily standup meeting?"},
            {"role": "assistant", "content": "Yes, engineering teams participate in a 15-minute daily synchronization meeting."},
        ],
        notes="Follow-up resolving 'it' to the daily standup meeting",
    ),
    EvaluationCase(
        id="TC-CONV-04",
        query="How much is the quarterly installment?",
        category=QueryCategory.CONVERSATIONAL_FOLLOW_UP,
        expected_answer="The annual wellness credit of $600 is disbursed in $150 quarterly installments.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[2],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Section 4 specifies that the $600 wellness credit is paid out in $150 quarterly installments.",
        chat_history=[
            {"role": "user", "content": "Is there a gym or wellness stipend available?"},
            {"role": "assistant", "content": "Yes, full-time employees receive an annual wellness stipend of $600 for fitness and mental health."},
        ],
        notes="Follow-up resolving quarterly installment amount to wellness stipend ($150)",
    ),

    # --------------------------------------------------------------------------
    # 6. Ambiguous / Multi-Target Questions (4 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-AMB-01",
        query="What stipends and financial allowances does Acme provide to employees?",
        category=QueryCategory.AMBIGUOUS,
        expected_answer="Acme provides a $1,500 one-time home office equipment stipend, a $600 annual wellness stipend ($150/quarter), a $300 annual vision hardware reimbursement, and up to $280 monthly transit subsidies.",
        relevant_docs=["sample_company_policy.pdf", "sample_benefits_guide.pdf"],
        relevant_pages=[1, 1, 2],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0", "sample_benefits_guide.pdf_p1_c0", "sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Broad ambiguous query matching multiple separate stipends across home office, wellness, vision, and transit.",
        notes="Ambiguous query spanning multiple allowance provisions",
    ),
    EvaluationCase(
        id="TC-AMB-02",
        query="What is the policy regarding leave and time off?",
        category=QueryCategory.AMBIGUOUS,
        expected_answer="Leave policies include submitting PTO requests exceeding 3 days at least two weeks in advance, and 16 weeks of fully paid parental leave for expanding families.",
        relevant_docs=["sample_company_policy.pdf", "sample_benefits_guide.pdf"],
        relevant_pages=[2, 2],
        relevant_chunk_ids=["sample_company_policy.pdf_p2_c1", "sample_benefits_guide.pdf_p2_c0"],
        relevance_explanation="Ambiguous query covering vacation PTO rules in policy PDF and parental leave in benefits PDF.",
        notes="Ambiguous query covering PTO and parental leave",
    ),
    EvaluationCase(
        id="TC-AMB-03",
        query="What are the rules regarding external cloud services and platforms?",
        category=QueryCategory.AMBIGUOUS,
        expected_answer="Employees are prohibited from pasting proprietary code or customer PII into public or commercial APIs, and training runs requiring over 8GB VRAM must be approved by the Architecture Review Board.",
        relevant_docs=["sample_company_policy.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_company_policy.pdf_p1_c0"],
        relevance_explanation="Section 1 and Section 2 address cloud compute approvals and commercial API restrictions.",
        notes="Ambiguous query covering API restrictions and cloud credits",
    ),
    EvaluationCase(
        id="TC-AMB-04",
        query="Who manages employee savings and retirement plans?",
        category=QueryCategory.AMBIGUOUS,
        expected_answer="The Acme 401(k) retirement plan portfolio is administered through Fidelity Investments.",
        relevant_docs=["sample_benefits_guide.pdf"],
        relevant_pages=[1],
        relevant_chunk_ids=["sample_benefits_guide.pdf_p1_c0"],
        relevance_explanation="Section 1 names Fidelity Investments as the plan administrator for 401(k) retirement portfolios.",
        notes="Ambiguous query targeting plan administration entities",
    ),

    # --------------------------------------------------------------------------
    # 7. Negative Controls / Unanswerable Questions (4 cases)
    # --------------------------------------------------------------------------
    EvaluationCase(
        id="TC-NOANS-01",
        query="What is Acme's policy regarding employee pet insurance reimbursement?",
        category=QueryCategory.NO_ANSWER,
        expected_answer="I cannot find sufficient evidence in the uploaded documents to answer this question.",
        relevant_docs=[],
        relevant_pages=[],
        relevant_chunk_ids=[],
        expected_short_circuit=True,
        relevance_explanation="No uploaded document contains policies or subsidies for pet insurance.",
        notes="Negative control: Pet insurance is not in the corpus",
    ),
    EvaluationCase(
        id="TC-NOANS-02",
        query="What are the stock option strike prices and vesting schedules for Series B grants?",
        category=QueryCategory.NO_ANSWER,
        expected_answer="I cannot find sufficient evidence in the uploaded documents to answer this question.",
        relevant_docs=[],
        relevant_pages=[],
        relevant_chunk_ids=[],
        expected_short_circuit=True,
        relevance_explanation="Equity strike prices and Series B grants are omitted from company policy documents.",
        notes="Negative control: Series B equity grants are not in the corpus",
    ),
    EvaluationCase(
        id="TC-NOANS-03",
        query="Does Acme reimburse tuition expenses for employees pursuing an MBA or Master's degree?",
        category=QueryCategory.NO_ANSWER,
        expected_answer="I cannot find sufficient evidence in the uploaded documents to answer this question.",
        relevant_docs=[],
        relevant_pages=[],
        relevant_chunk_ids=[],
        expected_short_circuit=True,
        relevance_explanation="Tuition assistance or graduate degree reimbursement is not mentioned in any policy.",
        notes="Negative control: Tuition assistance is not in the corpus",
    ),
    EvaluationCase(
        id="TC-NOANS-04",
        query="What is the monthly stipend or company lease policy for electric vehicle charging at home?",
        category=QueryCategory.NO_ANSWER,
        expected_answer="I cannot find sufficient evidence in the uploaded documents to answer this question.",
        relevant_docs=[],
        relevant_pages=[],
        relevant_chunk_ids=[],
        expected_short_circuit=True,
        relevance_explanation="Electric vehicle home charging is not covered in company benefit guides.",
        notes="Negative control: Electric vehicle charging stipend is not in the corpus",
    ),
]


def get_default_dataset() -> List[EvaluationCase]:
    """Return the default grounded evaluation benchmark cases (v2.0, 32 cases)."""
    return list(BENCHMARK_CASES)


def save_dataset_to_json(dataset: List[EvaluationCase], filepath: Path) -> None:
    """Save evaluation dataset to disk as formatted JSON."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in dataset], f, indent=2)


def load_dataset_from_json(filepath: Path) -> List[EvaluationCase]:
    """Load evaluation dataset from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [EvaluationCase.from_dict(d) for d in raw]

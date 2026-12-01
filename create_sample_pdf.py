"""Utility script to generate clean, properly wrapped multi-page sample PDFs."""

from pathlib import Path
import textwrap
from typing import List

from app.config import settings
from app.utils import setup_logger

logger = setup_logger("SamplePDF")

POLICY_PAGES: List[str] = [
    """Acme Technologies - Enterprise AI & Workplace Policy (2026)

Section 1: Authorized AI Tools and Data Protection
All employees utilizing Generative AI models must adhere to strict internal data protection protocols.
1. Local Inference: Engineers are permitted to use open-weight models (such as Llama 3.2 3B and Qwen 2.5 7B) running locally on company-issued workstations via Ollama.
2. Proprietary Code: Under no circumstances may proprietary codebase snippets or customer PII be pasted into public, unvetted cloud AI services.
3. Model Auditing: Local models must be logged in the company engineering registry and kept up-to-date with security patches.

Section 2: Engineering Hardware Allocation & Stipend
To support local machine learning workflows, engineering staff receive the following standard equipment:
- Standard Issue Workstation: Dell XPS or ThinkPad equipped with an NVIDIA RTX 3050 GPU (4GB VRAM), 16 GB DDR5 RAM, and 512 GB NVMe SSD.
- Home Office Stipend: Each full-time engineer is granted a one-time reimbursement of $1,500 USD for monitors, ergonomic seating, and noise-canceling headphones.
- GPU Cloud Credits: Projects requiring training runs exceeding 8GB VRAM must request cloud compute credits via the DevOps portal.""",
    """Acme Technologies - Enterprise AI & Workplace Policy (2026)

Section 3: Remote Work Schedule & Core Collaboration Windows
Acme operates on a flexible asynchronous model with defined synchronous coordination windows:
- Core Collaboration Hours: All team members must be reachable on Slack and available for meetings between 10:00 AM and 3:00 PM Eastern Standard Time (EST).
- Daily Standup: Engineering teams hold a 15-minute daily sync at 10:30 AM EST from Monday through Thursday. Fridays are designated 'No-Meeting Focus Days'.
- Vacation & Leave: Paid time off (PTO) requests exceeding 3 consecutive days must be submitted at least two weeks in advance through BambooHR.

Section 4: Incident Response & Security Escalation Contacts
In the event of suspected data leakage, credential compromise, or unapproved AI system access:
- Immediate Notification: Notify the Security Operations Center (SOC) within 2 hours of detection.
- Security Contact: Email security@acme.example or call the emergency hotline at +1-800-555-0199.
- Incident Commander: The primary security lead is Sarah Chen (VP of Information Security), reachable at ext. 4402.""",
]

BENEFITS_PAGES: List[str] = [
    """Acme Technologies - Employee Benefits & Compensation Guide (2026)

Section 1: Retirement & 401(k) Matching Program
Full-time employees are eligible for the Acme 401(k) retirement savings plan starting on their first day of employment.
- Company Match: Acme matches 100% of employee salary deferrals up to 5% of annual base salary.
- Vesting Schedule: Employer matching contributions vest immediately upon deposit (100% immediate vesting).
- Plan Administrator: The 401(k) portfolio is managed through Fidelity Investments with access to index funds and target-date portfolios.

Section 2: Health, Dental, and Vision Insurance Plans
Acme provides comprehensive healthcare coverage effective on the first calendar day of the month following hire date:
- Medical Coverage: Two plan options (High Deductible HSA-eligible plan and PPO Premier) administered by BlueCross BlueShield. The annual individual deductible is $500 for PPO and $1,500 for HSA.
- Dental & Vision: Company pays 100% of employee premiums for preventive dental cleanings and annual comprehensive eye examinations.
- Vision Hardware: $300 annual reimbursement allowance for prescription eyeglasses or contact lenses.""",
    """Acme Technologies - Employee Benefits & Compensation Guide (2026)

Section 3: Parental & Family Support Leave
Acme is committed to supporting expanding families with inclusive parental leave benefits:
- Primary & Secondary Caregiver Leave: 16 weeks of fully paid parental leave for birth, adoption, or foster child placement.
- Phased Return: Employees may elect a phased transition returning at 80% schedule for the first 4 weeks while receiving 100% standard salary.
- Childcare Emergency Fund: Reimbursement of up to $1,000 annually for emergency backup child or elder care services.

Section 4: Wellness Stipend & Commuter Subsidies
- Annual Wellness Stipend: Full-time employees receive a $600 annual wellness credit disbursed in $150 quarterly installments for gym memberships, fitness equipment, or mental health subscriptions.
- Commuter Transit Pass: Pre-tax transit subsidy of up to $280 monthly for train, bus, and vanpool commuters attending the downtown hub.""",
]


def build_pdf_bytes(
    pages_text: List[str],
    fontsize: float = 10.5,
    wrap_width: int = 92,
) -> bytes:
    """Build a valid multi-page PDF byte payload with wrapped Helvetica text using pure Python."""
    objs: List[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # Placeholder for /Pages
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    font_id = 3
    page_ids: List[int] = []
    line_height = round(fontsize * 1.35, 2)

    for text in pages_text:
        wrapped_lines: List[str] = []
        for raw_line in text.splitlines():
            if not raw_line.strip():
                wrapped_lines.append("")
                continue
            wrapped_lines.extend(textwrap.wrap(raw_line, width=wrap_width) or [""])

        parts = [f"BT /F1 {fontsize} Tf 48 744 Td {line_height} TL"]
        if not wrapped_lines:
            parts.append("ET")
        else:
            for idx, line in enumerate(wrapped_lines):
                escaped = (
                    line.replace("\\", "\\\\")
                    .replace("(", "\\(")
                    .replace(")", "\\)")
                )
                parts.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
            parts.append("ET")

        stream = "\n".join(parts).encode("latin-1", errors="replace")
        content_id = len(objs) + 1
        objs.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_id = len(objs) + 1
        page_ids.append(page_id)
        objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets: List[int] = []
    for obj_id, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _write_wrapped_pages_pdf(
    pages_text: List[str],
    output_path: Path,
    margin_pt: float = 54.0,
    fontsize: float = 11.0,
) -> Path:
    """Render wrapped multi-page PDF text cleanly without external C dependencies."""
    del margin_pt
    pdf_bytes = build_pdf_bytes([txt.strip() for txt in pages_text], fontsize=fontsize)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pdf_bytes)
    logger.info("Created clean wrapped PDF at: %s", output_path)
    return output_path


def create_sample_pdf(output_path: Path) -> Path:
    """Generate the clean, wrapped two-page company policy PDF."""
    return _write_wrapped_pages_pdf(POLICY_PAGES, output_path, fontsize=11.0)


def create_benefits_guide_pdf(output_path: Path) -> Path:
    """Generate the clean, wrapped two-page employee benefits guide PDF."""
    return _write_wrapped_pages_pdf(BENEFITS_PAGES, output_path, fontsize=10.5)


if __name__ == "__main__":
    data_dir = settings.get_data_path()
    create_sample_pdf(data_dir / "sample_company_policy.pdf")
    create_benefits_guide_pdf(data_dir / "sample_benefits_guide.pdf")

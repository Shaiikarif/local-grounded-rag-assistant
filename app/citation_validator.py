"""Citation and grounding validation module for RAG responses.

Parses and normalizes inline citations across supported variants into a canonical
representation ([filename.pdf, p.X]), resolves filenames, 1-based page numbers,
and optional chunk references against retrieved context metadata, detects fabricated
or unresolvable citations, verifies claim-to-source association (including numeric
co-occurrence, entity-value pairing, cross-chunk misattribution, uncited claims,
citation-only footers, and answer completeness), and returns transparent evidence logs.
"""

import re
import unicodedata
from datetime import date
from typing import Any, Dict, List, Optional, Set, Tuple
from langchain_core.documents import Document

from app.utils import (
    detect_mixed_script_confusable_tokens,
    edit_distance_le_one,
    fold_confusables_for_security,
    setup_logger,
    strip_obfuscation_chars,
)

logger = setup_logger("CitationValidator")

# Supported citation formats (matched in priority order over non-overlapping spans):
# 1. Context-header style echoed by small LLMs:
#    [Document: file.pdf | Page: 2 | Ref: file.pdf_p2_c1] or [Document: file.pdf | Page: 2]
HEADER_CITATION_PATTERN = re.compile(
    r"\[\s*(?:Document|Doc|Source)\s*:\s*([^|\[\]]+?\.[a-zA-Z][a-zA-Z0-9]{1,9})\s*\|\s*(?:Page|p\.?)\s*:\s*(\d+)(?:\s*\|\s*Ref\s*:\s*([^\[\]]+?))?\s*\]",
    re.IGNORECASE,
)

# 2. Canonical and chunk-suffixed inline style:
#    [file.pdf, p.2], [Annual Report 2024.pdf, page 2], [file.pdf, p.2_c1], [Document: file.pdf, p.2_c0]
INLINE_CITATION_PATTERN = re.compile(
    r"\[\s*(?:(?:Document|Doc|Source)\s*:\s*)?([a-zA-Z0-9_\-\.\s]+?\.[a-zA-Z][a-zA-Z0-9]{1,9})\s*,\s*(?:p\.|page|pages|p)?\s*(\d+)(?:_(c\d+))?\s*\]",
    re.IGNORECASE,
)

# 3. Document-only citation lacking a page number (flagged as incomplete during validation):
#    [file.pdf], [Annual Report 2024.pdf], [Document: file.pdf]
DOC_ONLY_PATTERN = re.compile(
    r"\[\s*(?:(?:Document|Doc|Source)\s*:\s*)?([a-zA-Z0-9_\-\.\s]+?\.[a-zA-Z][a-zA-Z0-9]{1,9})\s*\]",
    re.IGNORECASE,
)

# Standard English stopwords excluded when extracting salient factual content words
ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "with", "would", "you", "your", "yours", "yourself", "yourselves", "also", "per",
    "according", "check", "see", "well", "addition", "use", "used", "using", "uses",
}

# Meta-framing words introduced by prompts/LLM prose that must not inflate overlap scores
META_FRAMING_TERMS: Set[str] = {
    "provided", "context", "document", "documents", "excerpt", "excerpts", "chunk", "chunks",
    "source", "sources", "section", "sections", "point", "points", "following", "mentioned",
    "stated", "states", "specified", "specifies", "details", "explicitly", "generally",
    "available", "sample", "policy", "guide", "company", "acme", "technologies", "employee",
    "employees", "however", "additionally", "regarding", "follows",
}

# Coherent concept equivalence groups used ONLY for query-facet clustering and facet completeness matching
# (kept isolated from strict claim-to-source verification so non-equivalent terms cannot substitute).
CONCEPT_EQUIVALENCE_GROUPS: Dict[str, Set[str]] = {
    "__concept_retirement__": {"retirement", "retire", "savings", "pension", "401k", "401", "ira"},
    "__concept_plan_vessel__": {"plan", "plans", "portfolio", "portfolios", "program", "account"},
    "__concept_rules__": {"rule", "rules", "guideline", "guidelines", "policy", "policies", "requirement", "requirements", "restriction", "restrictions", "protocol", "protocols"},
    "__concept_benefit_pay__": {"stipend", "stipends", "allowance", "allowances", "reimbursement", "reimbursements", "subsidy", "subsidies"},
    "__concept_manage__": {"manage", "manages", "managed", "administer", "administers", "administered", "administrator"},
    "__concept_workstation__": {"laptop", "laptops", "workstation", "workstations", "computer", "computers"},
    "__concept_extension__": {"ext", "extension", "extensions", "phone", "telephone"},
    "__concept_leave__": {"pto", "vacation", "leave", "holidays"},
    "__concept_platform__": {"service", "services", "platform", "platforms", "tool", "tools", "api", "apis"},
    "__concept_medical__": {"medical", "health", "healthcare", "insurance", "deductible", "deductibles"},
    "__concept_remote__": {"remote", "asynchronous", "telework", "telecommute"},
    "__concept_security__": {"privacy", "confidential", "proprietary", "pii", "codebase"},
}

PHRASE_CONCEPT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)\bworking\s+from\s+home\b|\bwork\s+from\s+home\b|\bremote\s+work\b"), "__concept_remote__"),
    (re.compile(r"(?i)\bpaid\s+time\s+off\b|\btime\s+off\b"), "__concept_leave__"),
    (re.compile(r"(?i)\bhealth\s+insurance\b|\bmedical\s+(?:plan|coverage)\b"), "__concept_medical__"),
    (re.compile(r"(?i)\bsavings\s+plan\b|\bretirement\s+(?:plan|savings|portfolio|program)\b|\b401\(k\)\b"), "__concept_retirement__"),
    (re.compile(r"(?i)\bwellness\s+credits?\b"), "__concept_benefit_pay__"),
    (re.compile(r"(?i)\bphone\s+extensions?\b"), "__concept_extension__"),
]

_UNIT_FILLER_FOR_PAIRING: Set[str] = {
    "am", "pm", "est", "pst", "cst", "mst", "usd", "gb", "mb", "tb", "per", "each", "first",
}

ABSTENTION_PHRASE_PATTERN = re.compile(
    r"^(?:(?:unfortunately|sorry|therefore),\s+)?"
    r"i\s+(?:couldn't|could not|was unable to|cannot)\s+find\s+"
    r"(?:this|that|(?:any\s+)?(?:the\s+)?(?:additional\s+|further\s+|specific\s+)?information\b[^.]*?)\s+"
    r"(?:in|on|from)\s+the\s+(?:(?:uploaded|provided|supplied|given|available|retrieved|relevant|context)\s+)*"
    r"(?:documents?|excerpts?|context)(?:\s+(?:provided|supplied|given))*"
    r"(?:\s+(?:about|regarding|for|on)\b[^.]*)?\.?$",
    re.IGNORECASE,
)

NEGATIVE_DOC_CLAIM_PATTERN = re.compile(
    r"(?i)\b(?:the\s+)?(?:documents?|context|text|excerpts?|policy|guide|manual|charter|matrix|schedule|comparison)\s+"
    r"(?:do|does)\s+not\s+(?:explicitly\s+)?(?:state|mention|specify|include|provide|contain)\b"
    r"|\bnot\s+(?:explicitly\s+)?(?:stated|mentioned|specified)\s+in\s+(?:the\s+)?(?:documents?|context|text|excerpts?)\b"
    r"|\bno\s+(?:explicit|specific)?\s*(?:rule|rules|guideline|guidelines|mention|information|details?|limits?)\s+"
    r"(?:regarding|for|about|on|of|provided\s+(?:for|on|about|regarding))\b"
    r"|\bthere\s+is\s+no\s+(?:specific\s+)?(?:mention|information(?:\s+provided)?)\s+(?:of|on|about|regarding)\b"
)

PARTIAL_NEGATIVE_DISCLOSURE_PATTERN = re.compile(
    r"(?i)^(?:(?:unfortunately|sorry|however|note\s*:),?\s+)?"
    r"(?:(?:regarding|as\s+for|concerning|for)\s+[^,.]{2,90},\s+)?"
    r"i\s+(?:couldn't|could not|was unable to|cannot)\s+find\s+"
    r"(?:any\s+|the\s+)?[^.]{2,140}?\s+"
    r"(?:in|on|from)\s+the\s+(?:(?:uploaded|provided|supplied|given|available|retrieved|relevant|context)\s+)*"
    r"(?:documents?|excerpts?|context)(?:\s+(?:provided|supplied|given))*\b"
)

TRANSITIONAL_OFFER_PATTERN = re.compile(
    r"(?i)^(?:however|that\s+said|additionally),?\s+i\s+(?:can\s+provide|found)\s+"
    r"(?:relevant\s+)?information\s+(?:on|about|regarding)\b[^.]*\.?$"
)

SCOPE_CLOSURE_PATTERN = re.compile(
    r"(?i)^(?:there\s+(?:are|is)\s+no\s+(?:further|additional|other)\b|"
    r"no\s+(?:further|additional|other)\s+(?:restrictions?|rules?|details?|information)\b|"
    r"i\s+(?:couldn't|could not|cannot|was unable to)\s+find\s+(?:any\s+)?(?:additional|further|more)\s+information\b|"
    r"note\s*:\s*the\s+(?:question|user)\s+(?:asked|requested)\b[^.]*\b(?:answer|response)\s+(?:provided|above)\s+(?:includes|covers|contains)\b)"
)

PARTIAL_NOTE_CLOSURE_PATTERN = re.compile(
    r"(?i)^(?:note\s*:\s*)?i\s+(?:couldn't|could not|cannot|was unable to)\s+find\s+"
    r"(?:any\s+)?(?:(?:additional|further|other|more)\s+information\b|information\s+(?:on|about|regarding)\s+(?:additional|other|further)\b)"
)

ABBREV_DOT_PATTERN = re.compile(
    r"(?i)\b(ext|approx|vs|no|dr|mr|ms|prof|fig|sec|inc|ltd|e\.g|i\.e)\.(?=\s+[A-Za-z0-9\"\'\(])"
)

LIMITATION_NOTICE = (
    "Local claim-level verification is heuristic based on lexical, numeric co-occurrence, "
    "entity-pairing, and completeness checks against cited chunks. It does not guarantee deep "
    "semantic or logical entailment."
)


def _overlaps_existing(start: int, end: int, spans: List[Tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any previously matched character span."""
    return any(not (end <= s or start >= e) for s, e in spans)


def _scan_citation_spans(text: str) -> List[Dict[str, Any]]:
    """Scan text for supported citation variants over non-overlapping character spans."""
    if not text:
        return []

    matches: List[Dict[str, Any]] = []
    covered_spans: List[Tuple[int, int]] = []

    for match in HEADER_CITATION_PATTERN.finditer(text):
        start, end = match.span()
        if _overlaps_existing(start, end, covered_spans):
            continue
        source = match.group(1).strip()
        if source.lower().startswith("http"):
            continue
        page = int(match.group(2).strip())
        chunk_ref = match.group(3).strip() if match.group(3) else None
        covered_spans.append((start, end))
        matches.append({
            "span": (start, end),
            "raw": match.group(0).strip(),
            "normalized": f"[{source}, p.{page}]",
            "citation_format": "document_header" if chunk_ref else "document_header_no_ref",
            "source": source,
            "page": page,
            "has_page": True,
            "chunk_ref": chunk_ref,
            "chunk_suffix": None,
        })

    for match in INLINE_CITATION_PATTERN.finditer(text):
        start, end = match.span()
        if _overlaps_existing(start, end, covered_spans):
            continue
        source = match.group(1).strip()
        if source.lower().startswith("http"):
            continue
        page = int(match.group(2).strip())
        chunk_suffix = match.group(3).strip().lower() if match.group(3) else None
        covered_spans.append((start, end))
        matches.append({
            "span": (start, end),
            "raw": match.group(0).strip(),
            "normalized": f"[{source}, p.{page}]",
            "citation_format": "inline_chunk_suffix" if chunk_suffix else "canonical",
            "source": source,
            "page": page,
            "has_page": True,
            "chunk_ref": None,
            "chunk_suffix": chunk_suffix,
        })

    for match in DOC_ONLY_PATTERN.finditer(text):
        start, end = match.span()
        if _overlaps_existing(start, end, covered_spans):
            continue
        source = match.group(1).strip()
        if source.lower().startswith("http"):
            continue
        covered_spans.append((start, end))
        matches.append({
            "span": (start, end),
            "raw": match.group(0).strip(),
            "normalized": match.group(0).strip(),
            "citation_format": "document_only",
            "source": source,
            "page": None,
            "has_page": False,
            "chunk_ref": None,
            "chunk_suffix": None,
        })

    matches.sort(key=lambda m: m["span"][0])
    return matches


def parse_inline_citations(text: str) -> List[Dict[str, Any]]:
    """Extract and normalize all supported inline citations from text."""
    return [
        {k: v for k, v in item.items() if k != "span"}
        for item in _scan_citation_spans(text)
    ]


def strip_citations(text: str) -> str:
    """Remove all recognized citation brackets from text while leaving prose intact."""
    if not text:
        return ""
    matches = _scan_citation_spans(text)
    if not matches:
        return text
    result = text
    for item in reversed(matches):
        s, e = item["span"]
        result = result[:s] + result[e:]
    return result


def _strip_citation_boilerplate(text: str) -> str:
    """Remove citation brackets and standalone citation-intro labels like 'Cite as:'."""
    stripped = strip_citations(text)
    stripped = re.sub(
        r"(?i)\(\s*cite\s+(?:facts\s+(?:below|from\s+this\s+excerpt)\s+)?(?:inline\s+)?as[^)]*\)",
        " ",
        stripped,
    )
    return re.sub(
        r"(?i)\b(?:cite\s+(?:facts\s+(?:below\s+)?from\s+this\s+excerpt\s+)?(?:inline\s+)?as|sources?|references?)\s*:\s*",
        " ",
        stripped,
    )


def _strip_section_headers_for_numbers(text: str) -> str:
    """Remove structural prefixes like 'Section 3', 'Section 6.3', 'point 2', or list markers '1.'
    so structural ordinals are not falsely counted as quantitative factual matches."""
    cleaned = re.sub(
        r"(?i)\b(?:section|sec\.?|point|item|step|rule|paragraph|part)\s+\d+(?:\.\d+)*(?:[a-z])?\b",
        "section",
        text,
    )
    cleaned = re.sub(r"(?m)^\s*\d+(?:\.\d+)*\.\s+", "", cleaned)
    return cleaned


_WORD_TOKEN_RE = re.compile(
    r"[a-zA-Z0-9_\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]+"
    r"(?:-[a-zA-Z0-9_\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]+)*"
)

_MONTH_NAME_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_ISO_DATE_NORM_RE = re.compile(r"\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_US_SLASH_DATE_NORM_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b")
_MONTH_DAY_YEAR_RE = re.compile(
    r"(?i)\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b"
)
_DAY_MONTH_YEAR_RE = re.compile(
    r"(?i)\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?,?\s+"
    r"((?:19|20)\d{2})\b"
)


def _format_canonical_date_token(year_s: str, month_s: str, day_s: str, raw: str) -> str:
    try:
        y, m, d = int(year_s), int(month_s), int(day_s)
        date(y, m, d)
        return f"date{y:04d}{m:02d}{d:02d}"
    except ValueError:
        return raw


def _normalize_calendar_dates(text: str) -> str:
    """Canonicalize ISO and natural calendar dates (e.g. 2026-04-15 and April 15, 2026) to dateYYYYMMDD."""
    out = _ISO_DATE_NORM_RE.sub(
        lambda m: _format_canonical_date_token(m.group(1), m.group(2), m.group(3), m.group(0)),
        text,
    )
    out = _MONTH_DAY_YEAR_RE.sub(
        lambda m: _format_canonical_date_token(
            m.group(3), str(_MONTH_NAME_MAP.get(m.group(1).lower(), 0)), m.group(2), m.group(0)
        ),
        out,
    )
    out = _DAY_MONTH_YEAR_RE.sub(
        lambda m: _format_canonical_date_token(
            m.group(3), str(_MONTH_NAME_MAP.get(m.group(2).lower(), 0)), m.group(1), m.group(0)
        ),
        out,
    )
    out = _US_SLASH_DATE_NORM_RE.sub(
        lambda m: _format_canonical_date_token(m.group(3), m.group(1), m.group(2), m.group(0)),
        out,
    )
    return out


def _normalize_numeric_text(text: str) -> str:
    """Lowercase, merge comma-grouped digits (1,500 -> 1500), and canonicalize calendar dates."""
    return _normalize_calendar_dates(re.sub(r"(?<=\d),(?=\d)", "", text.lower()))


def _tokenize_normalized(text: str) -> List[str]:
    return _WORD_TOKEN_RE.findall(_normalize_numeric_text(text))


def _is_alphanumeric_identifier(tok: str) -> bool:
    """Return True for letter-prefixed alphanumeric codes (e.g. DOC-41-P08, ML-KEM-768, V-900)
    that are exact identifiers rather than arithmetic quantities.
    Excludes canonicalized calendar dates (`dateYYYYMMDD`)."""
    if not tok or tok.startswith("date") and len(tok) == 12 and tok[4:].isdigit():
        return False
    return bool(tok[0].isalpha() and any(ch.isdigit() for ch in tok))


def extract_salient_terms(
    text: str,
    exclude_meta: bool = False,
) -> Tuple[Set[str], Set[str]]:
    """Extract content words and normalized numeric tokens from text, excluding citations."""
    clean = _strip_citation_boilerplate(text)
    clean = _strip_section_headers_for_numbers(clean)
    tokens = _tokenize_normalized(clean)

    content_words: Set[str] = set()
    numeric_tokens: Set[str] = set()

    for tok in tokens:
        digits_only = re.sub(r"\D", "", tok)
        if digits_only:
            content_words.add(tok)
            if not _is_alphanumeric_identifier(tok):
                numeric_tokens.add(digits_only)
        elif tok not in ENGLISH_STOPWORDS and len(tok) >= 3:
            if exclude_meta and tok in META_FRAMING_TERMS:
                continue
            content_words.add(tok)

    return content_words, numeric_tokens


def _segment_claims_with_origin(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Segment answer prose into claim entries and detect standalone citation footers.

    Unlike naive single-line footer attachment (which glued a trailing `Cite as:` footer
    to only the final bullet of a multi-source answer), a standalone trailing citation footer
    covering earlier uncited factual claims is propagated to EVERY uncited claim in that
    trailing block so each bullet/claim is audited individually against the footer citation.
    """
    if not text:
        return [], False

    matches = _scan_citation_spans(text)
    placeholders: Dict[str, str] = {}
    masked = text
    for idx, item in enumerate(reversed(matches)):
        s, e = item["span"]
        key = f"__CITE_TOKEN_{len(matches) - 1 - idx}__"
        placeholders[key] = text[s:e]
        masked = masked[:s] + key + masked[e:]

    raw_segments: List[str] = []
    for line in masked.splitlines():
        line = line.strip()
        if not line:
            continue
        protected_line = ABBREV_DOT_PATTERN.sub(r"\1__ABBR_DOT__", line)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\'\-\*])", protected_line)
        for p in parts:
            p = p.replace("__ABBR_DOT__", ".").strip()
            if p:
                raw_segments.append(p)

    # Restore placeholders and classify each segment as prose vs citation-only line
    classified: List[Tuple[str, bool]] = []
    for seg in raw_segments:
        for key, orig in placeholders.items():
            seg = seg.replace(key, orig)
        prose_only = re.sub(r"[^a-zA-Z0-9]+", "", _strip_citation_boilerplate(seg))
        classified.append((seg, not bool(prose_only)))

    claims: List[Dict[str, Any]] = []
    pending_leading_cites: List[str] = []
    has_footer_only_citation = False

    idx = 0
    while idx < len(classified):
        seg, is_cite_only = classified[idx]
        if not is_cite_only:
            cites_in_seg = parse_inline_citations(seg)
            if pending_leading_cites:
                # If a top header sits directly above a non-factual colon lead-in (e.g. "Hours are:"),
                # pass the leading cite through to the substantive fact on the next line.
                is_colon_leadin = seg.rstrip().endswith(":") and not _is_substantive_factual_claim(seg)
                if is_colon_leadin and not cites_in_seg:
                    claims.append({
                        "text": seg,
                        "has_inline_citation": False,
                        "citation_source": "none",
                    })
                    idx += 1
                    continue
                full_seg = f"{' '.join(pending_leading_cites)} {seg}"
                cites_in_seg = parse_inline_citations(full_seg)
                pending_leading_cites.clear()
            else:
                full_seg = seg
            claims.append({
                "text": full_seg,
                "has_inline_citation": bool(cites_in_seg),
                "citation_source": "inline" if cites_in_seg else "none",
            })
            idx += 1
            continue

        # Citation-only line/segment
        if not claims:
            pending_leading_cites.append(seg)
            idx += 1
            continue

        remaining_after = classified[idx + 1 :]
        is_explicit_footer = bool(re.match(r"(?i)^(?:cite\b|sources?:|references?:)", seg))
        at_end_of_answer = all(
            c_only or bool(SCOPE_CLOSURE_PATTERN.match(_strip_citation_boilerplate(s_txt).strip()))
            for s_txt, c_only in remaining_after
        )
        if not is_explicit_footer and not at_end_of_answer:
            # Mid-answer standalone header belongs to the following block, not preceding claims
            pending_leading_cites.append(seg)
            idx += 1
            continue

        # Collect consecutive uncited claims directly preceding this standalone footer
        uncited_run_indices: List[int] = []
        j = len(claims) - 1
        while j >= 0 and not claims[j]["has_inline_citation"] and claims[j]["citation_source"] == "none":
            uncited_run_indices.append(j)
            j -= 1

        if uncited_run_indices:
            uncited_run_indices.reverse()
            # Filter out non-factual lead-in framing headings (e.g., "Policies include:")
            factual_indices = [
                k for k in uncited_run_indices
                if _is_substantive_factual_claim(claims[k]["text"]) or claims[k]["text"].lstrip().startswith(("-", "*"))
            ]
            target_indices = factual_indices if factual_indices else uncited_run_indices
            if len(target_indices) > 1 or any(claims[k]["text"].lstrip().startswith(("-", "*")) for k in target_indices):
                has_footer_only_citation = True
            for k in target_indices:
                claims[k]["text"] = f"{claims[k]['text']} {seg}"
                claims[k]["citation_source"] = "footer"
        else:
            # Redundant footer directly following an already-cited claim
            claims[-1]["text"] = f"{claims[-1]['text']} {seg}"
        idx += 1

    if pending_leading_cites and not claims:
        claims.append({
            "text": " ".join(pending_leading_cites),
            "has_inline_citation": True,
            "citation_source": "inline",
        })

    if not claims:
        claims = [{"text": text.strip(), "has_inline_citation": bool(matches), "citation_source": "inline"}]

    # Split multi-citation compound sentences (e.g., "Clause A [cite1], and Clause B [cite2].")
    # so each clause is checked strictly against its own attached citation.
    expanded_claims: List[Dict[str, Any]] = []
    for item in claims:
        c_text = item["text"]
        spans = _scan_citation_spans(c_text)
        if len(spans) >= 2 and item["citation_source"] == "inline":
            split_points: List[int] = [0]
            last_start = 0
            pieces_tmp: List[str] = []
            for s_idx, sp in enumerate(spans):
                end_pos = sp["span"][1]
                # Consume trailing comma/semicolon right after the closing bracket if present
                while end_pos < len(c_text) and c_text[end_pos] in ",;":
                    end_pos += 1
                candidate_piece = c_text[last_start:end_pos].strip()
                remainder = c_text[end_pos:].strip()
                if s_idx < len(spans) - 1 and candidate_piece and remainder:
                    c_words, c_nums = extract_salient_terms(candidate_piece, exclude_meta=True)
                    r_words, r_nums = extract_salient_terms(remainder, exclude_meta=True)
                    if (len(c_words) >= 2 or bool(c_nums)) and (len(r_words) >= 2 or bool(r_nums)):
                        pieces_tmp.append(candidate_piece)
                        last_start = end_pos
            if pieces_tmp:
                tail_piece = c_text[last_start:].strip()
                if tail_piece:
                    pieces_tmp.append(tail_piece)
                for pt in pieces_tmp:
                    expanded_claims.append({
                        "text": pt,
                        "has_inline_citation": bool(parse_inline_citations(pt)),
                        "citation_source": "inline",
                    })
                continue
        expanded_claims.append(item)

    return expanded_claims, has_footer_only_citation


def split_into_claims(text: str) -> List[str]:
    """Split text into sentence-level claim segments while protecting bracketed citations."""
    segments, _ = _segment_claims_with_origin(text)
    return [seg["text"] for seg in segments]


def _is_substantive_factual_claim(claim_text: str) -> bool:
    """Return True if segment asserts concrete policy facts rather than framing/transitions."""
    stripped = _strip_citation_boilerplate(claim_text).strip()
    if not stripped:
        return False
    if SCOPE_CLOSURE_PATTERN.match(stripped):
        return False
    if stripped.endswith(":") and not re.search(r"\d", stripped):
        return False
    if NEGATIVE_DOC_CLAIM_PATTERN.search(stripped):
        return True
    distinctive_words, claim_numbers = extract_salient_terms(stripped, exclude_meta=True)
    return bool(claim_numbers) or len(distinctive_words) >= 3


def _split_chunk_sentences(text: str) -> List[str]:
    """Reconstruct PDF soft-wrapped lines and split into logical bullet/sentence units."""
    logical_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        is_new_block = bool(
            re.match(r"^(?:[-*\u2022]\s+|\d+\.\s+|Section\s+\d+\b|Acme\s+Technologies\b)", line, re.IGNORECASE)
        )
        if not logical_lines:
            logical_lines.append(line)
            continue
        prev = logical_lines[-1]
        prev_is_heading = bool(re.match(r"^(?:Acme\s+Technologies\b|Section\s+\d+\b)", prev, re.IGNORECASE))
        prev_ends_sentence = bool(re.search(r"[.!?:]\s*$", prev))
        if is_new_block or prev_is_heading or prev_ends_sentence:
            logical_lines.append(line)
        else:
            logical_lines[-1] = f"{prev} {line}"

    units: List[str] = []
    for lline in logical_lines:
        protected = ABBREV_DOT_PATTERN.sub(r"\1__ABBR_DOT__", lline)
        for sent in re.split(r"(?<=[.!?])\s+", protected):
            s = sent.replace("__ABBR_DOT__", ".").strip()
            if s:
                units.append(s)
    return units


def _match_word_set(words: Set[str], chunk_tokens: Set[str], chunk_stems: Set[str]) -> Set[str]:
    """Return subset of `words` matching exact tokens or 4-character prefixes in chunk."""
    matched: Set[str] = set()
    for word in words:
        if word in chunk_tokens:
            matched.add(word)
        elif len(word) >= 4 and not any(c.isdigit() for c in word) and word[:4] in chunk_stems:
            matched.add(word)
    return matched


def _extract_tokens_and_stems(text: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """Extract normalized tokens, non-header numeric tokens, and 4-char alpha stems."""
    norm = _normalize_numeric_text(_strip_section_headers_for_numbers(text))
    toks = set(_WORD_TOKEN_RE.findall(norm))
    nums = {
        re.sub(r"\D", "", t)
        for t in toks
        if re.sub(r"\D", "", t) and not _is_alphanumeric_identifier(t)
    }
    stems = {t[:4] for t in toks if len(t) >= 4 and not any(c.isdigit() for c in t)}
    return toks, nums, stems


def _extract_composite_value_signatures(text: str) -> Set[str]:
    """Extract normalized numeric tokens plus atomic time/date signatures so values like 10:30 vs 10:00 don't collide."""
    norm = _normalize_numeric_text(_strip_section_headers_for_numbers(_strip_citation_boilerplate(text)))
    sigs: Set[str] = set()
    has_clock = False
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b", norm):
        sigs.add(f"time_{int(m.group(1))}:{m.group(2)}")
        has_clock = True
    for m in re.finditer(r"\bdate((?:19|20)\d{2})(\d{2})(\d{2})\b", norm):
        sigs.add(f"date_{m.group(1)}_{int(m.group(2))}_{int(m.group(3))}")
    for m in re.finditer(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", norm):
        sigs.add(f"date_{m.group(1)}_{int(m.group(2))}_{int(m.group(3))}")
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", norm):
        sigs.add(f"date_{m.group(3)}_{int(m.group(1))}_{int(m.group(2))}")

    _, nums = extract_salient_terms(norm, exclude_meta=True)
    if not has_clock:
        sigs |= nums
    else:
        # Exclude bare hour/minute ints only if explicit HH:MM time signatures already capture them,
        # while still retaining non-clock quantities like '15' in '15-minute daily sync at 10:30 AM'.
        clock_parts: Set[str] = set()
        for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b", norm):
            clock_parts.add(str(int(m.group(1))))
            clock_parts.add(m.group(1))
            clock_parts.add(m.group(2))
        sigs |= (nums - clock_parts)
    return sigs


def _is_calendar_year_sig(val: str) -> bool:
    """Return True if token is a standalone 4-digit calendar/policy year (1900-2099)."""
    return bool(re.match(r"^(?:19|20)\d{2}$", str(val)))


def _split_entity_value_clauses(text: str) -> List[Tuple[Set[str], Set[str], Set[str], str]]:
    """Split a sentence or claim into (entities, numeric_tokens, value_signatures, clause_text) bindings."""
    cleaned = _normalize_numeric_text(_strip_section_headers_for_numbers(_strip_citation_boilerplate(text)))
    # Protect ranges like 'between 10:00 am and 3:00 pm' or 'monday and thursday'
    cleaned = re.sub(
        r"(?i)\bbetween\s+([^,;.]{1,25}?)\s+and\s+([^,;.]{1,25})",
        r"between \1 __range_and__ \2",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\bmonday\s+and\s+thursday\b", "monday __range_and__ thursday", cleaned)
    # Protect paired resource/hardware specs within one entity (e.g., '512Mi memory / 250m CPU', '4Gi memory and 2000m CPU')
    cleaned = re.sub(
        r"(?i)(\b\d+(?:\.\d+)?\s*(?:b|kb|mb|gb|tb|mi|gi|m|k|cpu|gpu|ram|vram|cores?)\b(?:\s+(?:memory|ram|vram|cpu|requests?|limits?|storage))?)\s*(?:/|\band\b)\s*(?=\d)",
        r"\1 __pair_sep__ ",
        cleaned,
    )

    def _raw_split(s: str) -> List[str]:
        parts: List[str] = []
        # Split first at strong clause boundaries (; / while / whereas / compared to / vs)
        major_chunks = re.split(r"\b(?:while|whereas|compared\s+to|vs\.?|versus)\b|;", s)
        for mc in major_chunks:
            mc_s = mc.strip()
            if not mc_s:
                continue
            # Preserve parallel list predications ("the Bronze HSA, Silver PPO, and Gold PPO plans are $3,200, $1,100, and $450 [respectively]")
            m_par_list = re.search(r"\b(?:is|are|was|were|carry|carries|have|has)\b", mc_s, re.IGNORECASE)
            if m_par_list:
                lhs = mc_s[: m_par_list.start()]
                rhs = mc_s[m_par_list.end() :]
                rhs_nums = re.findall(r"[\$€£]?\d[\d,]*(?:\.\d+)?%?", rhs)
                if (not re.search(r"\d", lhs)) and len(rhs_nums) >= 2 and ("," in lhs or re.search(r"\band\b", lhs, re.I)):
                    parts.append(mc_s.replace("__range_and__", "and").replace("__pair_sep__", "/"))
                    continue
            for p in re.split(r"\b(?:and|or)\b|[,/]", mc_s):
                p_clean = p.replace("__range_and__", "and").replace("__pair_sep__", "/").strip()
                if p_clean:
                    parts.append(p_clean)
        expanded: List[str] = []
        for p in parts:
            # Split nested parenthetical sub-clauses only if BOTH outer and inner parts hold entity+digit
            m_par = re.match(r"^(.*?)\(([^()]+)\)(.*)$", p)
            if m_par:
                outer = f"{m_par.group(1)} {m_par.group(3)}".strip()
                inner = m_par.group(2).strip()
                o_w, o_n = extract_salient_terms(outer, exclude_meta=True)
                i_w, i_n = extract_salient_terms(inner, exclude_meta=True)
                o_e = (o_w - o_n) - _UNIT_FILLER_FOR_PAIRING
                i_e = (i_w - i_n) - _UNIT_FILLER_FOR_PAIRING
                if o_n and o_e and i_n and i_e:
                    expanded.extend([outer, inner])
                    continue
            expanded.append(p)
        return expanded

    def _clauses_each_have_entity_and_digit(parts: List[str], require_exclusive: bool = False) -> bool:
        val_parts = [p for p in parts if re.search(r"\d", p)]
        if len(val_parts) < 2:
            return False
        ent_sets: List[Set[str]] = []
        for vp in val_parts:
            w, n = extract_salient_terms(vp, exclude_meta=True)
            ents = {x for x in (w - n) if not any(ch.isdigit() for ch in x)} - _UNIT_FILLER_FOR_PAIRING
            if not n or not ents:
                return False
            ent_sets.append(ents)
        if require_exclusive:
            return all(
                bool(ent_sets[i] - set().union(*(ent_sets[j] for j in range(len(ent_sets)) if j != i)))
                for i in range(len(ent_sets))
            )
        return True

    # Strip misleading colon intro headers (e.g., "* HSA deductibles: $1,500 for PPO and $500 for HSA")
    # only if text before ':' has no digits and post-colon clauses bind their own exclusive entities + values.
    m_colon = re.match(r"^([^:\n]+):\s*(.+)$", cleaned)
    if m_colon and not re.search(r"\d", m_colon.group(1)):
        cand = _raw_split(m_colon.group(2))
        if _clauses_each_have_entity_and_digit(cand, require_exclusive=True):
            cleaned = m_colon.group(2).strip()

    # Strip copular umbrella lead-ins ("The annual individual deductible is $500 for PPO and $1,500 for HSA")
    # only if post-verb clauses each bind their own exclusive distinguishing entity + numeric value.
    m_verb = re.search(r"\b(?:is|are|was|were)\b", cleaned)
    if m_verb and not re.search(r"\d", cleaned[: m_verb.start()]):
        tail_cand = cleaned[m_verb.end():].strip()
        if _clauses_each_have_entity_and_digit(_raw_split(tail_cand), require_exclusive=True):
            cleaned = tail_cand

    result: List[Tuple[Set[str], Set[str], Set[str], str]] = []
    for raw_sub in _raw_split(cleaned):
        sub_words, sub_nums = extract_salient_terms(raw_sub, exclude_meta=True)
        # Keep strictly non-numeric entity nouns out of sub_ents so date/code tokens like '2026-06-30' never pose as entity names
        sub_ents = {
            w for w in (sub_words - sub_nums)
            if not any(ch.isdigit() for ch in w)
        } - _UNIT_FILLER_FOR_PAIRING
        sub_sigs = _extract_composite_value_signatures(raw_sub)
        result.append((sub_ents, sub_nums, sub_sigs, raw_sub))
    return result


def _clause_concept_match(
    target_entities: Set[str],
    clause_entities: Set[str],
) -> Set[str]:
    """Match entity terms strictly via exact/4-char stem overlap (with narrow workstation synonym)."""
    clause_stems = {w[:4] for w in clause_entities if len(w) >= 4}
    hits = _match_word_set(target_entities, clause_entities, clause_stems)
    if hits:
        return hits
    # Allow safe hardware equipment equivalence when matching cross-bullet laptop/workstation claims
    ws_group = CONCEPT_EQUIVALENCE_GROUPS["__concept_workstation__"]
    if (target_entities & ws_group) and (clause_entities & ws_group):
        return target_entities & ws_group
    return set()


_QUANT_UNIT_SUFFIX_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:b|kb|mb|gb|tb|pb|ms|s|sec|secs|m|min|mins|h|hr|hrs|d|w|wk|wks|mo|mos|y|yr|yrs|mi|km|kg|g|mg|lb|lbs|oz|ft|in|px|k)?$"
)


def _is_quantitative_slot_token(tok: str) -> bool:
    """Return True only for quantitative numbers, times, dates, or unit values — never alphanumeric IDs like 'fido2' or '5c'."""
    if not tok:
        return False
    low = tok.lower()
    if low.startswith("time_") or low.startswith("date_") or re.match(r"^date\d{8}$", low):
        return True
    if low.isdigit():
        return True
    return bool(_QUANT_UNIT_SUFFIX_RE.match(low))


def _detect_numeric_entity_swap(
    claim_num: str,
    claim_non_numeric: Set[str],
    claim_numbers: Set[str],
    sentences_with_num: List[str],
    claim_text: Optional[str] = None,
    all_chunk_sentences: Optional[List[str]] = None,
) -> Optional[Dict[str, str]]:
    """Detect single-value, bidirectional multi-value, parallel-order, or cross-bullet numeric swaps.

    Returns None if pairing is clean, or `{"status": ..., "reason": ...}` if swapped or ambiguous.
    """
    claim_str = claim_text or ""
    claim_clauses = _split_entity_value_clauses(claim_str) if claim_str else []
    claim_val_clauses = [c for c in claim_clauses if c[1] or c[2]]

    detected_errors: List[Tuple[int, Dict[str, str]]] = []
    has_clean_matching_sentence = False

    # Build source sentence pool to check (primary `sentences_with_num`)
    for sent in sentences_with_num:
        sent_toks, _, sent_stems = _extract_tokens_and_stems(sent)
        sent_overlap = len(_match_word_set(claim_non_numeric, sent_toks, sent_stems))

        src_clauses = [c for c in _split_entity_value_clauses(sent) if c[1] or c[2]]
        if len(src_clauses) < 2:
            if sent_overlap >= (2 if len(claim_non_numeric) >= 3 else 1):
                has_clean_matching_sentence = True
            continue

        # Compute exclusive entities & exclusive value signatures for each comparative source sub-clause
        disjoint_slots: List[Tuple[Set[str], Set[str], Set[str]]] = []
        for idx, (e_i, n_i, s_i, _) in enumerate(src_clauses):
            other_e = set().union(*(src_clauses[j][0] for j in range(len(src_clauses)) if j != idx))
            other_n = set().union(*(src_clauses[j][1] for j in range(len(src_clauses)) if j != idx))
            other_s = set().union(*(src_clauses[j][2] for j in range(len(src_clauses)) if j != idx))
            e_only = e_i - other_e
            s_only = s_i - other_s
            n_only = n_i - other_n
            if e_only and (s_only or n_only):
                disjoint_slots.append((e_only, n_only, s_only or n_only))

        if len(disjoint_slots) < 2:
            if sent_overlap >= (2 if len(claim_non_numeric) >= 3 else 1):
                has_clean_matching_sentence = True
            continue

        claim_norm_full = _normalize_numeric_text(_strip_citation_boilerplate(claim_str)) if claim_str else ""
        claim_sigs_full = _extract_composite_value_signatures(claim_str) if claim_str else claim_numbers

        # Check A0: Explicit ambiguous value disjunction / shared pool across >=2 disjoint slots
        # (e.g., "The PPO and HSA plans both carry deductibles of either $500 or $1,500")
        if claim_norm_full:
            ambig_ent_cnt = sum(1 for e_o, _, _ in disjoint_slots if _clause_concept_match(e_o, claim_non_numeric))
            ambig_val_cnt = sum(
                1 for _, n_o, s_o in disjoint_slots
                if (claim_sigs_full & s_o) or (claim_numbers & n_o)
            )
            has_value_disjunction = bool(
                re.search(
                    r"\beither\s+[^,.;]{1,35}\s+or\b|[\$€£]?\d[\d,.:%a-z]*\s+or\s+[\$€£]?\d|"
                    r"\bshare\s+(?:the\s+|deductibles?|values?|limits?|rates?|amounts?)\b",
                    claim_norm_full,
                )
            )
            if ambig_ent_cnt >= 2 and ambig_val_cnt >= 2 and has_value_disjunction:
                detected_errors.append((
                    sent_overlap,
                    {
                        "status": "uncertain_association",
                        "reason": (
                            "Multiple entities and multiple numeric values appear in an ambiguous "
                            "disjunction or pooled phrasing; association cannot be verified confidently."
                        ),
                    },
                ))
                continue

        # Check A1: Clause-by-clause entity-value swap verification (catches single & dual swaps like TC-AMB-01!)
        clause_swap_found: Optional[Dict[str, str]] = None
        if claim_val_clauses:
            for c_ents, c_nums, c_sigs, c_raw in claim_val_clauses:
                c_vals = c_sigs | c_nums
                for s_idx, (e_owner, n_owner, sig_owner) in enumerate(disjoint_slots):
                    # Value belongs exclusively to slot `s_idx`
                    overlap_vals = c_vals & sig_owner
                    if not overlap_vals:
                        continue
                    # Do not treat a standalone policy/calendar year (e.g. '(2026)') as an entity-swap value
                    # when the clause also carries non-year quantitative metrics (e.g. '10:00 AM', '$365').
                    non_year_overlap = {v for v in overlap_vals if not _is_calendar_year_sig(v)}
                    has_non_year_in_claim = any(not _is_calendar_year_sig(v) for v in c_vals)
                    if not non_year_overlap and has_non_year_in_claim:
                        continue
                    # Check if this claim clause pairs `s_idx`'s value with another slot's exclusive entity instead of owner
                    other_slots_ents = set().union(*(
                        disjoint_slots[j][0] for j in range(len(disjoint_slots)) if j != s_idx
                    ))
                    hits_owner = _clause_concept_match(e_owner, c_ents)
                    hits_sibling = _clause_concept_match(other_slots_ents, c_ents)
                    if hits_sibling and not hits_owner:
                        # If all slots share one unsplit clause containing >=2 entities and >=2 values, check A2 parallel order instead
                        multi_slot_vals = sum(1 for sl in disjoint_slots if c_vals & sl[2])
                        multi_slot_ents = sum(1 for sl in disjoint_slots if _clause_concept_match(sl[0], c_ents))
                        if not (multi_slot_vals >= 2 and multi_slot_ents >= 2):
                            clause_swap_found = {
                                "status": "unsupported_claim",
                                "reason": (
                                    f"Value {sorted(overlap_vals)} in cited text belongs to {sorted(e_owner)}, "
                                    f"whereas claim clause asserts {sorted(hits_sibling)}."
                                ),
                            }
                            break
                if clause_swap_found:
                    break

        if clause_swap_found:
            detected_errors.append((sent_overlap, clause_swap_found))
            continue

        # Legacy single-claim fallback when claim_text wasn't split (or single sentence without comparative conjuncts)
        target_slots = [sl for sl in disjoint_slots if claim_num in sl[1] or claim_num in sl[2]]
        sibling_slots = [sl for sl in disjoint_slots if claim_num not in sl[1] and claim_num not in sl[2]]
        if target_slots and sibling_slots:
            t_ents = set().union(*(sl[0] for sl in target_slots))
            sib_ents = set().union(*(sl[0] for sl in sibling_slots))
            sib_nums = set().union(*(sl[1] for sl in sibling_slots))
            hits_sib = _match_word_set(sib_ents, claim_non_numeric, {w[:4] for w in claim_non_numeric if len(w) >= 4})
            hits_tgt = _match_word_set(claim_non_numeric, t_ents, {t[:4] for t in t_ents if len(t) >= 4})
            if hits_sib and not hits_tgt and not (sib_nums & claim_numbers):
                detected_errors.append((
                    sent_overlap,
                    {
                        "status": "unsupported_claim",
                        "reason": (
                            f"Numeric value '{claim_num}' in cited text belongs to {sorted(t_ents)}, "
                            f"whereas the claim asserts {sorted(hits_sib)}."
                        ),
                    },
                ))
                continue

        # Check A2: Collapsed / parallel or ambiguous multi-entity + multi-value association
        if claim_norm_full:
            src_quant_tokens = {
                t for t in _tokenize_normalized(sent) if _is_quantitative_slot_token(t)
            }
            src_id_nums = set(re.findall(r"(?i)\b(\d+)\([a-z]+\)", sent))
            src_id_nums |= {y for y in re.findall(r"\(\s*(\d{4})\s*\)", sent)}
            claim_quant_tokens = {
                t for t in _tokenize_normalized(claim_str) if _is_quantitative_slot_token(t)
            }
            claim_quant_digits = {re.sub(r"\D", "", t) for t in claim_quant_tokens if re.sub(r"\D", "", t)}

            raw_slot_sigs: List[Set[str]] = []
            for e_owner, n_owner, sig_owner in disjoint_slots:
                sigs_i = {
                    s for s in (sig_owner | n_owner)
                    if _is_quantitative_slot_token(s)
                    and s not in src_id_nums
                    and (
                        s.startswith("time_")
                        or s.startswith("date_")
                        or any(re.sub(r"\D", "", qt) == re.sub(r"\D", "", s) for qt in src_quant_tokens)
                    )
                }
                raw_slot_sigs.append(sigs_i)

            # Only treat 4-digit calendar years (e.g., 2024 vs 2026) as parallel ordered values when >=2 disjoint slots
            # carry distinct years (never pair a single policy year with a dollar/metric value like 2024 vs $68).
            year_only_slots = sum(
                1 for sigs_i in raw_slot_sigs if sigs_i and all(_is_calendar_year_sig(s) for s in sigs_i)
            )
            matched_ent_slots: List[Tuple[int, int]] = []
            matched_val_slots: List[Tuple[int, int]] = []
            for s_idx, (e_owner, n_owner, sig_owner) in enumerate(disjoint_slots):
                slot_quant_sigs = raw_slot_sigs[s_idx]
                if year_only_slots < 2:
                    slot_quant_sigs = {s for s in slot_quant_sigs if not _is_calendar_year_sig(s)}
                if not slot_quant_sigs:
                    continue
                if _clause_concept_match(e_owner, claim_non_numeric) and (
                    (claim_sigs_full & slot_quant_sigs) or (claim_quant_digits & slot_quant_sigs)
                ):
                    ent_positions = [
                        m.start()
                        for tok in e_owner
                        for m in re.finditer(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", claim_norm_full)
                    ]
                    val_tokens = [
                        re.sub(
                            r"^date_(\d{4})_(\d{1,2})_(\d{1,2})$",
                            lambda mm: f"date{int(mm.group(1)):04d}{int(mm.group(2)):02d}{int(mm.group(3)):02d}",
                            re.sub(r"^time_", "", s),
                        )
                        for s in slot_quant_sigs
                    ]
                    val_positions = [
                        m.start()
                        for vt in val_tokens
                        if vt
                        for m in re.finditer(rf"(?<![a-z0-9_.]){re.escape(vt)}(?![a-z0-9_.])", claim_norm_full)
                    ]
                    if ent_positions and val_positions:
                        matched_ent_slots.append((min(ent_positions), s_idx))
                        matched_val_slots.append((min(val_positions), s_idx))

            # Inspect when >=2 exclusive entity-value pairs co-occur inside one collapsed clause
            # or in a parallel list construction ("For PPO and HSA plans, deductibles are $1,500 and $500")
            if len(matched_ent_slots) >= 2 and len(matched_val_slots) >= 2:
                ent_order = [idx for _, idx in sorted(matched_ent_slots)]
                val_order = [idx for _, idx in sorted(matched_val_slots)]
                slot_ent_union = set().union(*(sl[0] for sl in disjoint_slots))
                slot_val_union = set().union(*(sl[2] for sl in disjoint_slots))
                collapsed_clauses = [
                    c for c in claim_val_clauses
                    if sum(1 for sl in disjoint_slots if _clause_concept_match(sl[0], c[0])) >= 2
                    and sum(1 for sl in disjoint_slots if (c[2] | c[1]) & sl[2]) >= 2
                ]
                unbound_val_clauses = [
                    c for c in claim_val_clauses
                    if ((c[2] | c[1]) & slot_val_union)
                    and not _clause_concept_match(slot_ent_union, c[0])
                ]
                has_ambiguous_disjunction = bool(re.search(r"\b(?:both|either|or|share)\b", claim_norm_full))
                if collapsed_clauses or len(claim_val_clauses) == 1 or unbound_val_clauses:
                    if has_ambiguous_disjunction:
                        detected_errors.append((
                            sent_overlap,
                            {
                                "status": "uncertain_association",
                                "reason": "Multiple entities and multiple numeric values co-occur ambiguously in one clause; association cannot be verified confidently.",
                            },
                        ))
                        continue
                    if ent_order != val_order:
                        detected_errors.append((
                            sent_overlap,
                            {
                                "status": "unsupported_claim",
                                "reason": (
                                    f"Parallel entity-to-value ordering {ent_order} -> {val_order} "
                                    f"reverses the pairing in the cited source sentence."
                                ),
                            },
                        ))
                        continue

        if sent_overlap >= (2 if len(claim_non_numeric) >= 3 else 1):
            has_clean_matching_sentence = True

    if detected_errors and not has_clean_matching_sentence:
        detected_errors.sort(key=lambda x: x[0], reverse=True)
        return detected_errors[0][1]

    # Check B: Cross-bullet dual/multi-number association swap across separate sentences in the cited chunk
    id_nums = set(re.findall(r"(?i)\b(\d+)\([a-z]+\)", claim_str))
    id_nums |= {y for y in re.findall(r"\(\s*(\d{4})\s*\)", claim_str)}
    quant_claim_numbers = claim_numbers - id_nums
    if all_chunk_sentences and len(claim_val_clauses) >= 2 and len(quant_claim_numbers) >= 2:
        single_sent_holds_all = any(
            quant_claim_numbers <= _extract_tokens_and_stems(s)[1]
            for s in all_chunk_sentences
        )
        if not single_sent_holds_all:
            sent_data = [
                (s, _extract_tokens_and_stems(s)[1], extract_salient_terms(s, exclude_meta=True)[0] - _UNIT_FILLER_FOR_PAIRING)
                for s in all_chunk_sentences
            ]
            for c_ents, c_nums, c_sigs, c_raw in claim_val_clauses:
                eff_c_nums = c_nums - id_nums
                if not c_ents or not eff_c_nums:
                    continue
                owning_sents = [sd for sd in sent_data if eff_c_nums <= sd[1]]
                if not owning_sents:
                    continue
                # Find any sibling sentence containing a DIFFERENT number and exclusive ownership of this clause's entity
                for s_alt, n_alt, w_alt in sent_data:
                    eff_n_alt = n_alt - id_nums
                    if (eff_c_nums & eff_n_alt) or not eff_n_alt:
                        continue
                    alt_ents_clean = w_alt - n_alt
                    own_ents_clean = set().union(*(sd[2] - sd[1] for sd in owning_sents))
                    alt_only_ents = alt_ents_clean - own_ents_clean
                    own_only_ents = own_ents_clean - alt_ents_clean
                    alt_hits = len(_clause_concept_match(alt_only_ents, c_ents))
                    own_only_hits = len(_clause_concept_match(own_only_ents, c_ents))
                    if alt_hits >= 1 and own_only_hits == 0:
                        return {
                            "status": "unsupported_claim",
                            "reason": (
                                f"Cross-bullet association mismatch: clause '{c_raw}' pairs value(s) {sorted(eff_c_nums)} "
                                f"with entities belonging to another bullet carrying {sorted(eff_n_alt)}."
                            ),
                        }

    return None


def _compute_distinctive_overlap(claim_text: str, docs: List[Document]) -> Tuple[float, Set[str], Set[str]]:
    """Compute overlap ratio of distinctive non-framing claim words against given documents."""
    words, nums = extract_salient_terms(claim_text, exclude_meta=True)
    non_num = words - nums
    if not non_num or not docs:
        return 1.0 if not non_num else 0.0, non_num, nums
    joined = " ".join(d.page_content for d in docs)
    toks, doc_nums, stems = _extract_tokens_and_stems(joined)
    if nums and not (nums <= doc_nums):
        return 0.0, non_num, nums
    matched = _match_word_set(non_num, toks, stems)
    return len(matched) / len(non_num), non_num, nums


# Narrow safe synonyms allowed during claim verification (paraphrase tolerance without weakening conditions)
_SAFE_CLAIM_SYNONYM_GROUPS: List[Set[str]] = [
    {"employee", "employees", "worker", "workers", "staff", "personnel"},
    {"permitted", "allowed", "authorized", "may"},
    {"annual", "annually", "yearly"},
    {"workstation", "workstations", "laptop", "laptops", "computer", "computers"},
    {"stipend", "reimbursement", "allowance", "subsidy", "credit"},
    {"vacation", "leave", "pto"},
    {"health", "medical", "healthcare"},
    {"ext", "extension"},
]

# Light connective verbs/prepositions ignored when measuring contiguous fabricated predicate runs
_NEUTRAL_PROSE_FILLER: Set[str] = {
    "get", "gets", "receive", "receives", "received", "use", "uses", "used", "using",
    "via", "per", "within", "across", "during", "keep", "stay", "stays", "provide",
    "provides", "provided", "include", "includes", "included", "offer", "offers", "offered",
    "carry", "carries", "run", "runs", "running", "make", "makes", "take", "takes",
    "exact", "dollar", "amount",
}

# Restrictive qualifiers/conditions whose presence in a claim must be backed by the cited chunk
_STRICT_QUALIFIER_TERMS: Set[str] = {
    "mandatory", "optional", "prohibited", "forbidden", "banned", "exempt", "ineligible",
    "exclusively", "always", "never", "weekend", "weekends", "contractor", "contractors",
    "external", "intern", "interns", "part-time", "biometric", "polygraph", "polygraphs",
}

_UNIT_CANONICAL_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(%|percent(?:age)?)\b", re.IGNORECASE), "%"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(tb|terabytes?)\b", re.IGNORECASE), "tb"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(gb|gigabytes?)\b", re.IGNORECASE), "gb"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(mb|megabytes?)\b", re.IGNORECASE), "mb"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(kb|kilobytes?)\b", re.IGNORECASE), "kb"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(hrs?|hours?)\b", re.IGNORECASE), "hour"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(mins?|minutes?)\b", re.IGNORECASE), "minute"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(days?)\b", re.IGNORECASE), "day"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(weeks?)\b", re.IGNORECASE), "week"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(months?)\b", re.IGNORECASE), "month"),
    (re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*|-)(years?)\b", re.IGNORECASE), "year"),
]

_PERIOD_FAMILY_PATTERNS: Dict[str, re.Pattern] = {
    "daily": re.compile(r"(?i)\b(?:daily|per\s+day|each\s+day|a\s+day)\b"),
    "weekly": re.compile(r"(?i)\b(?:weekly|per\s+week|each\s+week|a\s+week)\b"),
    "monthly": re.compile(r"(?i)\b(?:monthly|per\s+month|each\s+month|a\s+month)\b"),
    "quarterly": re.compile(r"(?i)\b(?:quarterly|per\s+quarter|each\s+quarter)\b"),
    "annual": re.compile(r"(?i)\b(?:annual|annually|yearly|per\s+year|each\s+year|a\s+year)\b"),
    "one_time": re.compile(r"(?i)\b(?:one-?time|once)\b"),
}

_SOURCE_PROHIBITION_RE = re.compile(
    r"(?i)\b(?:never|under\s+no\s+circumstances|must\s+not|may\s+not|cannot|can't|prohibited|forbidden|banned|not\s+permitted|not\s+allowed)\b"
)
_CLAIM_PERMISSION_RE = re.compile(r"(?i)\b(?:may|allowed|permitted|can|exempt|free\s+to)\b")
_CLAIM_NEGATION_RE = re.compile(r"(?i)\b(?:not|never|no|prohibited|forbidden|banned|cannot|can't|unable)\b")

_SAFE_FRAMING_LEAD_WORDS: Set[str] = {
    "yes", "no", "sure", "here", "following", "below", "above", "summary", "overview",
    "relevant", "policy", "guide", "document", "documents", "information", "details",
    "according", "based", "note", "context", "excerpts", "provided", "company", "acme",
}


def _extract_numeric_unit_pairs(text: str) -> Set[Tuple[str, str]]:
    """Extract normalized (digits, canonical_unit) pairs from text (e.g., ('4', 'tb'), ('100', '%'))."""
    pairs: Set[Tuple[str, str]] = set()
    norm = _normalize_numeric_text(_strip_citation_boilerplate(text))
    for pat, unit_label in _UNIT_CANONICAL_PATTERNS:
        for m in pat.finditer(norm):
            digits = re.sub(r"\D", "", m.group(1))
            if digits:
                pairs.add((digits, unit_label))
    return pairs


def _extract_period_buckets(text: str) -> Set[str]:
    """Extract canonical recurrence/frequency buckets asserted in text."""
    clean = _strip_citation_boilerplate(text)
    return {name for name, pat in _PERIOD_FAMILY_PATTERNS.items() if pat.search(clean)}


# Multi-word standard acronyms present in corporate/benefits documents
_ACRONYM_EXPANSIONS: Dict[str, Set[str]] = {
    "hsa": {"health", "savings", "account"},
    "pto": {"paid", "time", "off"},
    "est": {"eastern", "standard", "time"},
    "llm": {"large", "language", "model", "models"},
    "llms": {"large", "language", "model", "models"},
}


def _match_with_safe_claim_synonyms(
    words: Set[str],
    chunk_tokens: Set[str],
    chunk_stems: Set[str],
) -> Set[str]:
    """Match words against cited chunk tokens/stems plus curated synonyms and standard acronyms."""
    matched = _match_word_set(words, chunk_tokens, chunk_stems)
    for w in words - matched:
        for grp in _SAFE_CLAIM_SYNONYM_GROUPS:
            if w in grp:
                grp_stems = {t[:4] for t in grp if len(t) >= 4}
                if (grp & chunk_tokens) or (grp_stems & chunk_stems):
                    matched.add(w)
                    break
        if w not in matched and w in {"hire", "hires"} and (chunk_tokens & {"incoming", "onboarding", "newly"}):
            if chunk_tokens & {"employee", "employees", "engineer", "engineers", "engineering", "staff", "personnel", "worker", "workers"}:
                matched.add(w)
        if w not in matched:
            for acronym, expanded_terms in _ACRONYM_EXPANSIONS.items():
                if w in expanded_terms and acronym in chunk_tokens:
                    matched.add(w)
                    break
                if w == acronym and len(expanded_terms & chunk_tokens) >= 2:
                    matched.add(w)
                    break
    return matched


def _match_strict_qualifiers(strict_words: Set[str], chunk_tokens: Set[str]) -> Set[str]:
    """Match restrictive condition/qualifier terms using exact singular/plural forms only (no [:4] stem collisions)."""
    matched: Set[str] = set()
    for w in strict_words:
        singular = w[:-1] if w.endswith("s") and len(w) > 4 else w
        plural = f"{singular}s"
        if w in chunk_tokens or singular in chunk_tokens or plural in chunk_tokens:
            matched.add(w)
    return matched


def _check_units_and_conditions(
    claim_text: str,
    claim_numbers: Set[str],
    cited_chunks: List[Document],
    all_chunk_sentences: List[str],
    all_chunk_sections: List[str],
) -> Optional[str]:
    """Validate units, temporal frequencies, restrictive qualifiers, and polarity consistency."""
    joined = " ".join(c.page_content for c in cited_chunks)
    chunk_tokens, _, chunk_stems = _extract_tokens_and_stems(joined)

    # 1. Explicit numeric unit compatibility (e.g., 4GB vs 4TB, 16 weeks vs 16 days, 100% vs $100)
    claim_unit_pairs = _extract_numeric_unit_pairs(claim_text)
    if claim_unit_pairs:
        chunk_unit_pairs = _extract_numeric_unit_pairs(joined)
        for num_val, c_unit in claim_unit_pairs:
            # Check matching sentence(s) for same numeric value
            num_sents = [s for s in all_chunk_sentences if num_val in _extract_tokens_and_stems(s)[1]]
            sent_unit_pairs = _extract_numeric_unit_pairs(" ".join(num_sents)) if num_sents else chunk_unit_pairs
            if (num_val, c_unit) not in sent_unit_pairs and (num_val, c_unit) not in chunk_unit_pairs:
                return f"Numeric value '{num_val}' does not match asserted unit '{c_unit}' in cited evidence."

    # 2. Temporal / recurrence period compatibility (e.g., 'monthly' vs 'one-time'/'annual')
    claim_periods = _extract_period_buckets(claim_text)
    if claim_periods:
        chunk_periods = _extract_period_buckets(joined)
        missing_periods = claim_periods - chunk_periods
        if missing_periods:
            # Allow 'annual' if 'year' token/period exists in evidence
            chunk_low = joined.lower()
            truly_missing = {
                p for p in missing_periods
                if not (p == "annual" and re.search(r"\b(?:annual\w*|yearly|year)\b", chunk_low))
            }
            if truly_missing:
                return (
                    f"Asserted period/frequency qualifier {sorted(truly_missing)} "
                    f"not found in cited chunk evidence."
                )

    # 3. Restrictive qualifier guard (weekends, contractors, mandatory, biometric, exempt, etc.)
    # Uses exact singular/plural matching so 'weekend' never collides with 'weeks' or 'external' with 'extension'.
    claim_words, _ = extract_salient_terms(claim_text, exclude_meta=True)
    claim_strict = claim_words & _STRICT_QUALIFIER_TERMS
    if claim_strict:
        matched_strict = _match_strict_qualifiers(claim_strict, chunk_tokens)
        missing_strict = claim_strict - matched_strict
        if missing_strict:
            return f"Restrictive condition/qualifier {sorted(missing_strict)} absent from cited chunk."

    # 4. Polarity inversion check between claim and best matching evidence section/sentence
    claim_clean = _strip_citation_boilerplate(claim_text)
    if _CLAIM_PERMISSION_RE.search(claim_clean) and not _CLAIM_NEGATION_RE.search(claim_clean):
        ev_pool = all_chunk_sentences or all_chunk_sections or [joined]
        claim_subj = claim_words - _NEUTRAL_PROSE_FILLER
        if len(claim_subj) >= 2:
            best_overlap = 0
            best_ev = ""
            for ev in ev_pool:
                e_toks, _, e_stems = _extract_tokens_and_stems(ev)
                hits = len(_match_with_safe_claim_synonyms(claim_subj, e_toks, e_stems))
                if hits > best_overlap:
                    best_overlap = hits
                    best_ev = ev
            if best_overlap >= 2 and _SOURCE_PROHIBITION_RE.search(best_ev):
                return "Polarity contradiction: cited evidence prohibits or restricts this action."

    return None


def _analyze_ungrounded_predicate_runs(
    claim_text: str,
    matched_words: Set[str],
    eval_words: Set[str],
) -> Tuple[Set[str], int]:
    """Return heavy ungrounded terms and longest consecutive run of heavy ungrounded terms."""
    clean = _normalize_numeric_text(_strip_section_headers_for_numbers(_strip_citation_boilerplate(claim_text)))
    raw_tokens = _WORD_TOKEN_RE.findall(clean)
    heavy_missing = (eval_words - matched_words) - _NEUTRAL_PROSE_FILLER
    if not heavy_missing:
        return set(), 0

    max_run = 0
    cur_run = 0
    for tok in raw_tokens:
        if tok in ENGLISH_STOPWORDS or tok in META_FRAMING_TERMS:
            # Connectors like 'or'/'and'/'of' preserve contiguous unsupported span when flanked by missing nouns
            if cur_run > 0 and tok in {"and", "or", "of", "for", "with"}:
                continue
            cur_run = 0
            continue
        if tok in heavy_missing:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        elif tok in matched_words or tok in _NEUTRAL_PROSE_FILLER:
            cur_run = 0
        else:
            cur_run = 0

    return heavy_missing, max_run


def verify_claim_grounding(
    claim_text: str,
    cited_chunks: List[Document],
    threshold: float = 0.20,
    other_chunks: Optional[List[Document]] = None,
) -> Dict[str, Any]:
    """Verify whether a factual claim is genuinely supported by its specifically cited chunk(s).

    Checks:
    1. Strict numeric presence (excluding structural Section numbers).
    2. Numeric sentence co-occurrence (prevents matching an unrelated sentence on the same page
       that merely shares the same number, e.g., $1,500 stipend vs $1,500 HSA deductible).
    3. Sub-clause entity-value pairing (prevents Plan A / Plan B number swaps on one line).
    4. Salient lexical overlap (excluding prompt/meta framing terms; slightly stricter on long claims).
    5. Stronger uncited alternative check when `other_chunks` is supplied.
    """
    evidence_summary = [
        {
            "chunk_id": str(c.metadata.get("chunk_id", "")),
            "source": c.metadata.get("source"),
            "page": c.metadata.get("page"),
            "snippet": c.page_content.strip()[:180],
        }
        for c in cited_chunks
    ]

    if not cited_chunks:
        distinctive_raw, _ = extract_salient_terms(claim_text, exclude_meta=True)
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_no_chunks",
            "support_score": 0.0,
            "reason": "No valid retrieved chunks exist for cited source.",
            "missing_terms": sorted(distinctive_raw),
            "evidence_used": [],
        }

    # Mask literal mentions of actually-cited chunk filenames in prose (e.g., "of the sec_incident_response_2026.pdf document")
    # AFTER stripping bracketed citations so `[file.pdf, p.X]` does not degrade into `[ , p.X]`.
    claim_for_grounding = _strip_citation_boilerplate(claim_text)
    for c in cited_chunks:
        src_name = str(c.metadata.get("source") or "").strip()
        if src_name:
            claim_for_grounding = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(src_name)}(?![A-Za-z0-9_])",
                " ",
                claim_for_grounding,
                flags=re.IGNORECASE,
            )

    content_words, claim_numbers = extract_salient_terms(claim_for_grounding, exclude_meta=False)
    distinctive_words, _ = extract_salient_terms(claim_for_grounding, exclude_meta=True)
    non_numeric_distinctive = distinctive_words - claim_numbers

    joined_cited = " ".join(c.page_content for c in cited_chunks)
    chunk_tokens, chunk_numbers, chunk_stems = _extract_tokens_and_stems(joined_cited)

    if not content_words:
        return {
            "claim": claim_text,
            "is_supported": True,
            "status": "supported",
            "support_score": 1.0,
            "reason": "Claim contains no specific factual assertions.",
            "missing_terms": [],
            "evidence_used": evidence_summary,
        }

    # 1. Strict check on factual numeric assertions (ignoring structural section headers)
    # A standalone 4-digit year (e.g., '2026') is also satisfied if the chunk contains an ISO/canonical date of that year.
    missing_numbers = {
        n for n in (claim_numbers - chunk_numbers)
        if not (len(n) == 4 and any(len(dn) == 8 and dn.startswith(n) for dn in chunk_numbers))
    }
    if missing_numbers:
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_claim",
            "support_score": 0.0,
            "reason": f"Numeric assertion(s) {sorted(missing_numbers)} not found in cited chunk text.",
            "missing_terms": sorted(missing_numbers),
            "evidence_used": evidence_summary,
        }

    # 1b. Strict check on letter-prefixed alphanumeric identifiers (e.g., ML-KEM-768, DOC-41-P08, V-900)
    claim_alnum_ids = {t for t in content_words if _is_alphanumeric_identifier(t)}
    missing_alnum_ids = claim_alnum_ids - chunk_tokens
    if missing_alnum_ids:
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_claim",
            "support_score": 0.0,
            "reason": f"Alphanumeric identifier(s) {sorted(missing_alnum_ids)} not found in cited chunk text.",
            "missing_terms": sorted(missing_alnum_ids),
            "evidence_used": evidence_summary,
        }

    # 2. Numeric context window co-occurrence + comparative sub-clause swap detection
    all_chunk_sentences: List[str] = []
    all_chunk_sections: List[str] = []
    for c in cited_chunks:
        all_chunk_sentences.extend(_split_chunk_sentences(c.page_content))
        all_chunk_sections.extend(_split_chunk_sections(c.page_content))

    for num in sorted(claim_numbers):
        sents_with_num = [
            s for s in all_chunk_sentences
            if (
                num in _extract_tokens_and_stems(s)[1]
                or (len(num) == 4 and any(len(dn) == 8 and dn.startswith(num) for dn in _extract_tokens_and_stems(s)[1]))
            )
        ]
        if not sents_with_num:
            return {
                "claim": claim_text,
                "is_supported": False,
                "status": "unsupported_claim",
                "support_score": 0.0,
                "reason": f"Numeric assertion '{num}' appears only in structural headings, not factual text.",
                "missing_terms": [num],
                "evidence_used": evidence_summary,
            }

        # Parenthetical publication year from document header title (e.g., "... Guide (2026)")
        # must exist in the chunk (checked above), without requiring title line to carry claim body.
        is_title_year = (
            len(num) == 4
            and bool(re.search(rf"\(\s*{re.escape(num)}\s*\)", claim_for_grounding))
            and any(
                bool(re.search(rf"\(\s*{re.escape(num)}\s*\)", s))
                and len(s) < 90
                for s in sents_with_num
            )
        )
        if is_title_year:
            continue

        # Plan/program code identifiers (e.g., "401(k)") apply across their Section block,
        # while standalone quantitative values remain strictly sentence-level.
        is_code_identifier = bool(re.search(rf"(?i)\b{re.escape(num)}\([a-z]+\)", claim_for_grounding))

        swap_res = _detect_numeric_entity_swap(
            num,
            non_numeric_distinctive,
            claim_numbers,
            sents_with_num,
            claim_text=claim_for_grounding,
            all_chunk_sentences=all_chunk_sentences,
        )
        if swap_res:
            return {
                "claim": claim_text,
                "is_supported": False,
                "status": swap_res["status"],
                "support_score": 0.0,
                "reason": swap_res["reason"],
                "missing_terms": sorted(non_numeric_distinctive),
                "evidence_used": evidence_summary,
            }

        if non_numeric_distinctive:
            context_pool = sents_with_num
            if is_code_identifier:
                sec_blocks = [
                    b for b in all_chunk_sections
                    if num in _extract_tokens_and_stems(b)[1]
                ]
                if sec_blocks:
                    context_pool = sec_blocks
            win_toks, _, win_stems = _extract_tokens_and_stems(" ".join(context_pool))
            win_matched = _match_word_set(non_numeric_distinctive, win_toks, win_stems)
            win_ratio = len(win_matched) / len(non_numeric_distinctive)
            min_hits = 2 if len(non_numeric_distinctive) >= 3 else 1
            if len(win_matched) < min_hits or win_ratio < 0.25:
                return {
                    "claim": claim_text,
                    "is_supported": False,
                    "status": "unsupported_claim",
                    "support_score": round(win_ratio, 2),
                    "reason": (
                        f"Cited page contains number '{num}', but the surrounding sentence lacks "
                        f"claim subject terms ({len(win_matched)}/{len(non_numeric_distinctive)} non-numeric overlap)."
                    ),
                    "missing_terms": sorted(non_numeric_distinctive - win_matched),
                    "evidence_used": evidence_summary,
                }

    # 2b. Validate units, period qualifiers, restrictive conditions, and polarity consistency
    unit_cond_err = _check_units_and_conditions(
        claim_text=claim_for_grounding,
        claim_numbers=claim_numbers,
        cited_chunks=cited_chunks,
        all_chunk_sentences=all_chunk_sentences,
        all_chunk_sections=all_chunk_sections,
    )
    if unit_cond_err:
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_claim",
            "support_score": 0.0,
            "reason": unit_cond_err,
            "missing_terms": sorted(non_numeric_distinctive),
            "evidence_used": evidence_summary,
        }

    # 3. Substantive content-word, predicate contiguity, and section-locality verification
    eval_words = non_numeric_distinctive if non_numeric_distinctive else content_words
    matched_words = _match_with_safe_claim_synonyms(eval_words, chunk_tokens, chunk_stems)
    overlap_ratio = len(matched_words) / len(eval_words) if eval_words else 1.0
    missing_words = eval_words - matched_words

    heavy_missing, max_ungrounded_run = _analyze_ungrounded_predicate_runs(
        claim_text=claim_for_grounding,
        matched_words=matched_words,
        eval_words=eval_words,
    )

    if max_ungrounded_run >= 3 or (
        max_ungrounded_run >= 2 and (len(eval_words) >= 6 or bool(claim_numbers))
    ):
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_claim",
            "support_score": round(overlap_ratio, 2),
            "reason": (
                f"Contiguous unsupported predicate/condition phrase of {max_ungrounded_run} term(s) "
                f"in claim: {sorted(list(heavy_missing))[:5]} absent from cited chunk."
            ),
            "missing_terms": sorted(list(missing_words)),
            "evidence_used": evidence_summary,
        }

    if len(eval_words) >= 6 and len(heavy_missing) >= 3 and (len(heavy_missing) / len(eval_words)) >= 0.35:
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_claim",
            "support_score": round(overlap_ratio, 2),
            "reason": (
                f"Multiple substantive claim terms ({len(heavy_missing)}/{len(eval_words)}: "
                f"{sorted(list(heavy_missing))[:5]}) are unsupported by cited chunk."
            ),
            "missing_terms": sorted(list(missing_words)),
            "evidence_used": evidence_summary,
        }

    # Single-unit / single-section locality check prevents distant keyword stitching across a page
    if len(eval_words) >= 4:
        ev_units = all_chunk_sections + all_chunk_sentences
        if ev_units:
            best_unit_ratio = 0.0
            best_unit_hits = 0
            for unit in ev_units:
                u_toks, _, u_stems = _extract_tokens_and_stems(unit)
                u_matched = _match_with_safe_claim_synonyms(eval_words, u_toks, u_stems)
                u_ratio = len(u_matched) / len(eval_words)
                if (len(u_matched), u_ratio) > (best_unit_hits, best_unit_ratio):
                    best_unit_hits = len(u_matched)
                    best_unit_ratio = u_ratio
            min_unit_ratio = 0.35 if claim_numbers else 0.40
            if best_unit_hits < 2 or best_unit_ratio < min_unit_ratio:
                return {
                    "claim": claim_text,
                    "is_supported": False,
                    "status": "unsupported_claim",
                    "support_score": round(best_unit_ratio, 2),
                    "reason": (
                        f"No single section or sentence in cited chunk provides coherent support "
                        f"(best local overlap {best_unit_hits}/{len(eval_words)}, {best_unit_ratio:.0%})."
                    ),
                    "missing_terms": sorted(list(missing_words)),
                    "evidence_used": evidence_summary,
                }

    # Lexical backing threshold: stricter on longer non-numeric claims without breaking concise paraphrases
    if not claim_numbers and len(eval_words) >= 6:
        effective_threshold = max(threshold, 0.50)
    elif not claim_numbers and len(eval_words) >= 4:
        effective_threshold = max(threshold, 0.40)
    elif not claim_numbers:
        effective_threshold = max(threshold, 0.30)
    else:
        effective_threshold = threshold if len(eval_words) <= 7 else max(threshold, 0.35)

    if overlap_ratio < effective_threshold or not matched_words:
        return {
            "claim": claim_text,
            "is_supported": False,
            "status": "unsupported_claim",
            "support_score": round(overlap_ratio, 2),
            "reason": (
                f"Low evidence overlap ({overlap_ratio:.0%}). Salient claim terms "
                f"{sorted(list(missing_words))[:5]} absent from cited chunk."
            ),
            "missing_terms": sorted(list(missing_words)),
            "evidence_used": evidence_summary,
        }

    # 4. Cross-chunk misattribution check: detect when an uncited chunk strongly owns this claim
    if other_chunks and overlap_ratio < 0.55 and len(eval_words) >= 3:
        for alt in other_chunks:
            alt_ratio, _, _ = _compute_distinctive_overlap(claim_text, [alt])
            if alt_ratio >= 0.65 and alt_ratio >= overlap_ratio + 0.30:
                alt_src = alt.metadata.get("source", "other document")
                alt_page = alt.metadata.get("page", "?")
                return {
                    "claim": claim_text,
                    "is_supported": False,
                    "status": "wrong_source",
                    "support_score": round(overlap_ratio, 2),
                    "reason": (
                        f"Claim evidence strongly matches [{alt_src}, p.{alt_page}] ({alt_ratio:.0%}) "
                        f"rather than the cited source ({overlap_ratio:.0%})."
                    ),
                    "missing_terms": sorted(list(missing_words)),
                    "evidence_used": evidence_summary,
                }

    return {
        "claim": claim_text,
        "is_supported": True,
        "status": "supported",
        "support_score": round(overlap_ratio, 2),
        "reason": f"Supported by cited chunk evidence ({overlap_ratio:.0%} overlap).",
        "missing_terms": [],
        "evidence_used": evidence_summary,
    }


def _split_chunk_sections(text: str) -> List[str]:
    """Group chunk text into topical Section/paragraph blocks so headings and bullets stay linked."""
    blocks: List[str] = []
    current: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        if re.match(r"(?i)^section\s+\d+\b", s) and current:
            blocks.append("\n".join(current))
            current = [s]
        else:
            current.append(s)
    if current:
        blocks.append("\n".join(current))
    return blocks if blocks else ([text.strip()] if text.strip() else [])


def _check_contradicted_negative_claim(
    claim_text: str,
    retrieved_chunks: List[Tuple[Document, float]],
) -> Optional[Dict[str, Any]]:
    """Detect when a claim asserts documents omit a fact that is actually present in context."""
    stripped = _strip_citation_boilerplate(claim_text).strip()
    m_neg = NEGATIVE_DOC_CLAIM_PATTERN.search(stripped) or PARTIAL_NEGATIVE_DISCLOSURE_PATTERN.search(stripped)
    if not m_neg:
        return None

    # Only inspect the negative clause before any trailing contrast ("..., but ...")
    neg_tail = stripped[m_neg.start():]
    split_contrast = re.split(r"(?i),?\s*\b(?:but|however|although|though)\b", neg_tail, maxsplit=1)[0]
    neg_clause = (stripped[:m_neg.start()] + split_contrast).strip()

    # Exclude negation trigger verbs and filler so only the denied topic terms remain
    neg_filler = {
        "state", "stated", "mention", "mentioned", "specify", "specified", "include", "included",
        "provide", "provided", "contain", "contained", "rule", "rules", "guideline", "guidelines",
        "limits", "limit", "explicit", "specific", "arrangement",
        "find", "found", "information", "unable", "couldn", "additional", "further", "only",
    }
    subject_words, _ = extract_salient_terms(neg_clause, exclude_meta=True)
    subject_words = subject_words - neg_filler
    if len(subject_words) < 2:
        return None

    # Distinguishing hyphenated codes (e.g. 'sev-0', '48gb') or tier modifiers inside the denied phrase
    # (e.g. 'platinum' vs 'gold') must actually be present in candidate text to constitute a contradiction.
    code_modifiers = {
        m.lower()
        for m in re.findall(r"\b(?:[a-zA-Z]{2,}-\d+|\d+[a-zA-Z]{2,})\b", neg_clause)
    }
    tier_modifiers = {
        m.lower()
        for m in re.findall(r"(?i)\b(?:platinum|silver|bronze|diamond|gold|sev-\d+|track\s+[a-z])\b", neg_clause)
    }
    _PROPER_IGNORE = {
        "however", "unfortunately", "sorry", "note", "there", "saturday", "sunday", "monday", "tuesday",
        "wednesday", "thursday", "friday", "january", "february", "march", "april", "june", "july",
        "august", "september", "october", "november", "december", "context", "document", "documents",
        "excerpts", "section", "policy", "guide", "manual", "plan", "office", "annual", "monthly",
        "executive", "medical", "dental", "comparison", "weekend",
    }
    proper_modifiers = {
        w.lower()
        for w in re.findall(r"\b([A-Z][a-zA-Z]{3,})\b", neg_clause[1:] if len(neg_clause) > 1 else neg_clause)
        if w.lower() not in _PROPER_IGNORE
        and w.lower() not in ENGLISH_STOPWORDS
        and w.lower() not in META_FRAMING_TERMS
    }

    best_doc: Optional[Document] = None
    best_block = ""
    best_hits: Set[str] = set()
    best_ratio = 0.0
    best_has_nums = False

    for doc, _ in retrieved_chunks:
        for block in _split_chunk_sections(doc.page_content):
            toks, s_nums, stems = _extract_tokens_and_stems(block)
            if code_modifiers and not (code_modifiers <= toks):
                continue
            if tier_modifiers:
                block_low = block.lower()
                if not all(tm in block_low for tm in tier_modifiers):
                    continue
            if proper_modifiers and not (proper_modifiers <= toks):
                continue
            hits = _match_word_set(subject_words, toks, stems)
            ratio = len(hits) / len(subject_words)
            if len(hits) >= 2 and (ratio > best_ratio or (ratio == best_ratio and bool(s_nums) and not best_has_nums)):
                best_ratio = ratio
                best_hits = hits
                best_block = block
                best_doc = doc
                best_has_nums = bool(s_nums)

    if best_doc is not None and (best_ratio >= 0.50 or len(best_hits) >= 3):
        snippet_clean = " ".join(best_block.split())[:180]
        return {
            "claim": claim_text,
            "citations": [],
            "is_supported": False,
            "status": "contradicts_context",
            "support_score": 0.0,
            "reason": (
                f"Claim asserts retrieved documents omit {sorted(best_hits)}, "
                f"but [{best_doc.metadata.get('source')}, p.{best_doc.metadata.get('page')}] "
                f"contains matching section evidence: \"{snippet_clean[:120]}\"."
            ),
            "missing_terms": sorted(best_hits),
            "evidence_used": [{
                "chunk_id": str(best_doc.metadata.get("chunk_id", "")),
                "source": best_doc.metadata.get("source"),
                "page": best_doc.metadata.get("page"),
                "snippet": snippet_clean,
            }],
        }
    return None


def _extract_concept_tags(text: str, words: Set[str]) -> Set[str]:
    """Map surface words and multi-word phrases onto canonical concept IDs without false cross-domain conflation."""
    concepts: Set[str] = set()
    clean = text.lower()
    # Guard 'health savings' so 'savings' in HSA is mapped to medical, not retirement savings
    is_health_savings = bool(re.search(r"\bhealth\s+savings\b", clean))
    for pat, cid in PHRASE_CONCEPT_PATTERNS:
        if pat.search(clean):
            concepts.add(cid)
    for w in words:
        if w == "savings" and is_health_savings:
            continue
        for cid, group in CONCEPT_EQUIVALENCE_GROUPS.items():
            if w in group:
                concepts.add(cid)
    return concepts


def _match_terms_with_concepts(
    query_words: Set[str],
    query_text: str,
    target_text: str,
    target_toks: Set[str],
    target_stems: Set[str],
) -> Set[str]:
    """Match words against target text using exact/stem overlap plus coherent concept equivalence."""
    hits = _match_word_set(query_words, target_toks, target_stems)
    q_concepts = _extract_concept_tags(query_text, query_words)
    if not q_concepts:
        return hits
    t_concepts = _extract_concept_tags(target_text, target_toks)
    shared_concepts = q_concepts & t_concepts
    if shared_concepts:
        # Credit only the query words belonging to the shared concept(s)
        for cid in shared_concepts:
            group = CONCEPT_EQUIVALENCE_GROUPS.get(cid, set())
            for w in query_words:
                if w in group:
                    hits.add(w)
            for pat, p_cid in PHRASE_CONCEPT_PATTERNS:
                if p_cid == cid and pat.search(query_text):
                    m = pat.search(query_text)
                    p_words, _ = extract_salient_terms(m.group(0), exclude_meta=True)
                    hits |= (p_words & query_words)
    return hits


def _extract_query_facets(query: str) -> List[str]:
    """Split compound multi-topic questions into distinct requested facets while keeping synonymous
    or single-concept noun doublets unified (e.g., 'savings and retirement plans')."""
    if not query or not query.strip():
        return []

    raw_q = query.strip()
    # Protect range 'and' inside queries before clause splitting
    protected_q = re.sub(
        r"(?i)\bbetween\s+([^,;?]{1,25}?)\s+and\s+([^,;?]{1,25})",
        r"between \1 __q_range_and__ \2",
        raw_q,
    )

    # 1. Strong clausal, punctuation, comparative, or new-interrogative splits
    strong_parts = [
        p.replace("__q_range_and__", "and").strip(" ?.,;")
        for p in re.split(
            r"(?i)\s*(?:,\s*and\s+|;\s*|\s+compared\s+to\s+|\s+as\s+well\s+as\s+|\s+versus\s+|\s+vs\.?\s+|\s+and\s+(?=(?:what|who|which|where|when|how|on\s+which|in\s+which)\b))\s*",
            protected_q,
        )
        if p.strip(" ?.,;")
    ]

    # 2. Within each strong clause, inspect plain ' and ' splits for distinct requested attributes
    q_filler = {
        "what", "which", "where", "when", "who", "does", "offer", "provide", "provided",
        "acme", "have", "their", "its", "is", "are", "manages", "included", "exist", "regarding",
    }
    candidate_parts: List[str] = []
    for sp in strong_parts:
        sp_prot = re.sub(
            r"(?i)\bbetween\s+([^,;?]{1,25}?)\s+and\s+([^,;?]{1,25})",
            r"between \1 __q_range_and__ \2",
            sp,
        )
        sub_and = [x.strip(" ?.,;") for x in re.split(r"(?i)\s+and\s+", sp_prot) if x.strip(" ?.,;")]
        if len(sub_and) != 2:
            candidate_parts.append(sp)
            continue

        left_str = sub_and[0].replace("__q_range_and__", "and")
        right_str = sub_and[1].replace("__q_range_and__", "and")

        # Check right side's core concepts vs left tail's core concepts
        lw_all, ln_all = extract_salient_terms(left_str, exclude_meta=True)
        rw_all, rn_all = extract_salient_terms(right_str, exclude_meta=True)
        left_core = (lw_all - q_filler) | ln_all
        right_core = (rw_all - q_filler) | rn_all

        if len(left_core) < 1 or len(right_core) < 2:
            candidate_parts.append(sp)
            continue

        # Take trailing phrase words of left chunk right before 'and' to test equivalence with right start
        left_tail_str = " ".join(left_str.split()[-3:])
        right_head_str = " ".join(right_str.split()[:3])
        lt_w, _ = extract_salient_terms(left_tail_str, exclude_meta=True)
        rh_w, _ = extract_salient_terms(right_head_str, exclude_meta=True)
        lt_core = lt_w - q_filler
        rh_core = rh_w - q_filler

        left_concepts = _extract_concept_tags(left_tail_str, lt_core)
        right_concepts = _extract_concept_tags(right_head_str, rh_core)
        left_stems = {t[:4] for t in lt_core if len(t) >= 4}
        right_stems = {t[:4] for t in rh_core if len(t) >= 4}

        domain_left = left_concepts - {"__concept_plan_vessel__", "__concept_rules__", "__concept_manage__"}
        domain_right = right_concepts - {"__concept_plan_vessel__", "__concept_rules__", "__concept_manage__"}
        has_disjoint_domains = bool(domain_left and domain_right and not (domain_left & domain_right))

        is_equivalent_doublet = (
            not has_disjoint_domains
            and (bool(left_concepts & right_concepts) or bool(left_stems & right_stems))
        )
        if is_equivalent_doublet:
            candidate_parts.append(sp)
        else:
            candidate_parts.extend([left_str, right_str])

    if len(candidate_parts) <= 1:
        return [raw_q]

    valid_parts: List[str] = []
    for p in candidate_parts:
        p_words, p_nums = extract_salient_terms(p, exclude_meta=True)
        core = (p_words - q_filler) | p_nums
        if len(core) >= 2 or (bool(p_nums) and len(core) >= 1):
            valid_parts.append(p)
    return valid_parts if len(valid_parts) >= 2 else [raw_q]


def _score_term_match_quality(
    terms: Set[str],
    query_text: str,
    target_text: str,
    target_toks: Set[str],
    target_stems: Set[str],
) -> Tuple[float, Set[str]]:
    """Score lexical match quality so exact tokens (1.0) and long stems (0.65) outrank 4-char/concept ties (0.45)."""
    hits = _match_terms_with_concepts(terms, query_text, target_text, target_toks, target_stems)
    if not hits:
        return 0.0, hits
    clean_toks = {t.rstrip("s") for t in target_toks}
    long_prefixes = {t[:5] for t in target_toks if len(t) >= 5 and not any(ch.isdigit() for ch in t)}
    score = 0.0
    for term in hits:
        if term in target_toks or term.rstrip("s") in clean_toks:
            score += 1.0
        elif len(term) >= 5 and not any(ch.isdigit() for ch in term) and term[:5] in long_prefixes:
            score += 0.65
        else:
            score += 0.45
    return score, hits


def _check_interrogative_target_slot(
    query: str,
    positive_text: str,
    retrieved_chunks: List[Tuple[Document, float]],
) -> List[Dict[str, Any]]:
    """Verify whether a focused question's explicit target slot (Where/Who/Which/Amount) was answered."""
    q_clean = query.strip()
    if not q_clean or not retrieved_chunks:
        return []

    is_where = bool(re.search(r"(?i)(?:^\s*where\b|\bwhere\s+(?:must|should|can|are|is|do|did)\b)", q_clean))
    is_who = bool(re.search(r"(?i)(?:^\s*who\b|\bwhich\s+(?:body|organization|provider|vendor|administrator|company|person|lead)\b)", q_clean))
    if not is_where and not is_who:
        return []

    q_words, q_nums = extract_salient_terms(q_clean, exclude_meta=True)
    q_filler = {
        "where", "who", "which", "what", "must", "should", "can", "are", "is", "does", "do",
        "they", "it", "their", "its", "manages", "manage", "approve", "body", "acme", "employees", "employee",
    }
    search_terms = (q_words - q_filler) | q_nums
    if not search_terms:
        return []

    best_sent = ""
    best_doc: Optional[Document] = None
    best_key: Tuple[float, float] = (0.0, 0.0)
    best_ratio = 0.0
    for doc, _ in retrieved_chunks:
        for sent in _split_chunk_sentences(doc.page_content):
            sent_s = sent.strip()
            if not sent_s or re.match(r"^(?:Section\s+\d+\b|Acme\s+Technologies\b)", sent_s, re.IGNORECASE):
                continue
            toks, _, stems = _extract_tokens_and_stems(sent_s)
            q_score, hits = _score_term_match_quality(search_terms, q_clean, sent_s, toks, stems)
            ratio = len(hits) / len(search_terms)
            w_ratio = q_score / len(search_terms)
            if is_who and re.search(r"(?i)\b(?:managed|administered|approved|through|by|commander|portal)\b", sent_s):
                w_ratio += 0.01
            key = (round(w_ratio, 4), round(ratio, 4))
            if hits and key > best_key:
                best_key = key
                best_ratio = ratio
                best_sent = sent_s
                best_doc = doc

    if best_doc is None or best_ratio < 0.45:
        return []

    ans_toks, _, ans_stems = _extract_tokens_and_stems(_strip_citation_boilerplate(positive_text))
    ans_clean_words = {t.rstrip("s") for t in ans_toks}

    if is_where:
        loc_matches = re.findall(
            r"(?i)\b(?:in|into|at|on|via|through|under)\s+(?:the\s+)?([a-z0-9][a-z0-9\-\s]{1,45}?)(?=\s+(?:and|or|to|for|with|when|by|from|while|keeping|kept)\b|[,.;:!?\n]|$)",
            best_sent,
        )
        # Skip non-place idioms
        loc_stop = {"the", "a", "an", "case", "event", "general", "advance", "detection", "local", "strict", "line", "place"}
        for loc in loc_matches:
            loc_words, _ = extract_salient_terms(loc, exclude_meta=True)
            distinctive_loc = [w for w in loc_words if w not in loc_stop]
            if not distinctive_loc:
                continue
            # Require the final core noun of the location phrase (e.g., 'registry', 'portal', 'bamboohr', 'slack')
            # to match accurately (avoiding false match of 4-char 'engi' in 'engineering' with 'engineers')
            raw_loc_tokens = [t for t in _tokenize_normalized(loc) if t not in loc_stop and t not in META_FRAMING_TERMS]
            head_noun = raw_loc_tokens[-1] if raw_loc_tokens else distinctive_loc[-1]
            head_present = (head_noun in ans_toks) or (head_noun.rstrip("s") in ans_clean_words)
            if not head_present:
                snippet_clean = " ".join(best_sent.split())[:180]
                return [{
                    "claim": f"Missing requested location detail ('{loc.strip()}') for query: \"{q_clean}\"",
                    "citations": [],
                    "is_supported": False,
                    "status": "incomplete_answer",
                    "support_score": 0.0,
                    "reason": (
                        f"Question asks 'where', and [{best_doc.metadata.get('source')}, p.{best_doc.metadata.get('page')}] "
                        f"specifies '{loc.strip()}', which was omitted from the answer."
                    ),
                    "missing_terms": raw_loc_tokens or distinctive_loc,
                    "evidence_used": [{
                        "chunk_id": str(best_doc.metadata.get("chunk_id", "")),
                        "source": best_doc.metadata.get("source"),
                        "page": best_doc.metadata.get("page"),
                        "snippet": snippet_clean,
                    }],
                }]

    if is_who:
        body_sent = re.sub(r"^[-*\d.\s]+[A-Za-z &]+:\s*", "", best_sent).strip()
        # Prefer explicit agency/administrator/contact named entities first
        agent_phrases = re.findall(
            r"\b(?:by|through|via|at|to)\s+(?:the\s+)?([A-Z][A-Za-z0-9]+(?:\s+(?:of|for|the|&)?\s*[A-Z][A-Za-z0-9]+)*)",
            body_sent,
        )
        lead_person = re.findall(
            r"^([A-Z][a-z]+\s+[A-Z][a-z]+)\b",
            body_sent,
        )
        prop_phrases = agent_phrases + lead_person
        if not prop_phrases:
            prop_phrases = re.findall(
                r"\b([A-Z][a-zA-Z0-9]+\s+[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b",
                body_sent,
            )
        ignore_caps = {"Acme", "Acme Technologies", "Technologies", "Section", "The", "Full", "Projects", "All", "Under", "VRAM", "GPU", "PII", "EST"}
        target_entities: List[Tuple[str, Set[str]]] = []
        for ent in prop_phrases:
            ent_clean = ent.strip()
            if ent_clean in ignore_caps or len(ent_clean) < 3:
                continue
            ent_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", ent_clean) if len(t) >= 3} - META_FRAMING_TERMS - ENGLISH_STOPWORDS
            # Exclude phrases made solely of query topic terms (like "GPU Cloud")
            if ent_toks and not (ent_toks <= q_words):
                target_entities.append((ent_clean, ent_toks))

        if target_entities and not any(_match_word_set(toks, ans_toks, ans_stems) for _, toks in target_entities):
            first_ent, first_toks = target_entities[0]
            snippet_clean = " ".join(best_sent.split())[:180]
            return [{
                "claim": f"Missing requested responsible entity ('{first_ent}') for query: \"{q_clean}\"",
                "citations": [],
                "is_supported": False,
                "status": "incomplete_answer",
                "support_score": 0.0,
                "reason": (
                    f"Question asks who/which entity, and [{best_doc.metadata.get('source')}, p.{best_doc.metadata.get('page')}] "
                    f"identifies '{first_ent}', which was omitted from the answer."
                ),
                "missing_terms": sorted(first_toks),
                "evidence_used": [{
                    "chunk_id": str(best_doc.metadata.get("chunk_id", "")),
                    "source": best_doc.metadata.get("source"),
                    "page": best_doc.metadata.get("page"),
                    "snippet": snippet_clean,
                }],
            }]

    return []


def _check_query_completeness(
    query: Optional[str],
    answer_text: str,
    retrieved_chunks: List[Tuple[Document, float]],
    contradicted_claims: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Verify whether all requested query facets and target slots evidenced in retrieved context were answered."""
    if not query or not retrieved_chunks:
        return []

    # Exclude contradicted negative claims so falsely denying a topic never counts as answering it
    positive_text = answer_text
    for neg in contradicted_claims:
        positive_text = positive_text.replace(neg.get("claim", ""), " ")
    positive_clean = _strip_citation_boilerplate(positive_text)
    ans_toks, _, ans_stems = _extract_tokens_and_stems(positive_clean)
    ans_nums_only = {re.sub(r"\D", "", t) for t in ans_toks if re.sub(r"\D", "", t)}

    facets = _extract_query_facets(query)
    if len(facets) < 2:
        return _check_interrogative_target_slot(query, positive_text, retrieved_chunks)

    # Collect terms from non-contradicted absence disclosures so missing sibling entities (e.g., Platinum vs Gold)
    # that genuinely do not appear in retrieved chunks do not trigger false incompleteness flags.
    contradicted_set = {c.get("claim", "") for c in contradicted_claims}
    disclosed_absent_tokens: Set[str] = set()
    for seg_item in split_into_claims(answer_text):
        if seg_item in contradicted_set:
            continue
        s_clean = _strip_citation_boilerplate(seg_item).strip()
        if NEGATIVE_DOC_CLAIM_PATTERN.search(s_clean) or PARTIAL_NEGATIVE_DISCLOSURE_PATTERN.search(s_clean):
            d_w, _ = extract_salient_terms(s_clean, exclude_meta=True)
            disclosed_absent_tokens |= d_w

    def _strip_completeness_meta_and_money(text: str, strip_meta_parens: bool, strip_unreq_money: bool) -> str:
        out = text
        if strip_meta_parens:
            out = re.sub(
                r"\(\s*(?:(?:global|us|emea|apac|eu)\s*/\s*)?(?:effective|revised|superseded|updated|archived)\s*(?:in\s+|on\s+)?[^)]{1,35}\)",
                " ",
                out,
                flags=re.IGNORECASE,
            )
            out = re.sub(r"\(\s*(?:19|20)\d{2}\s*\)", " ", out)
            out = re.sub(
                r"(?i)\b(?:starting|effective(?:\s+on)?)\s+\d{4}-\d{2}-\d{2}\b",
                " ",
                out,
            )
        if strip_unreq_money:
            out = re.sub(
                r"(?i),?\s*(?:with|plus|having)\s+(?:a|an|the)?\s*(?:[a-z]+\s+){0,4}"
                r"(?:budget|reserve|cost|fee|stipend)\s+of\s+[\$€£]?\d[\d,]*(?:\.\d+)?(?:\s*(?:usd|eur))?",
                "",
                out,
            )
        return out

    def _has_anchor_answer_entity(lines: List[str], anchor_terms: Set[str], facet_excl: Set[str], sib_words: Set[str]) -> bool:
        """Check whether answer contains distinctive entity/value tokens directly following `anchor_terms`
        in evidence (e.g., 'Microsoft Teams' immediately after 'active' for 'on which platform must engineers stay active')."""
        if not re.search(r"(?i)\b(?:which|what)\b", facet):
            return False
        for ln in lines:
            # Find capitalized/named answer spans or non-numeric words directly following anchor terms
            raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", _strip_section_headers_for_numbers(ln))
            low_tokens = [t.lower() for t in raw_tokens]
            anchor_indices = [
                i for i, lt in enumerate(low_tokens)
                if lt in anchor_terms or (len(lt) >= 4 and lt[:4] in {t[:4] for t in anchor_terms if len(t) >= 4})
            ]
            if not anchor_indices:
                continue
            cand_vals: Set[str] = set()
            for idx in anchor_indices:
                for offset in range(1, 7):
                    if idx + offset >= len(raw_tokens):
                        break
                    nxt_raw = raw_tokens[idx + offset]
                    nxt_low = nxt_raw.lower()
                    if nxt_low in {"between", "from", "while", "whereas", "unless", "except"}:
                        break
                    if (
                        len(nxt_raw) >= 3
                        and nxt_low not in ENGLISH_STOPWORDS
                        and nxt_low not in META_FRAMING_TERMS
                        and nxt_low not in core_words
                        and nxt_low not in sib_words
                        and not nxt_low.isdigit()
                        and (nxt_raw[0].isupper() or "-" in nxt_raw or nxt_low in ev_words)
                    ):
                        cand_vals.add(nxt_low)
            if cand_vals and (len(_match_word_set(cand_vals, ans_toks, ans_stems)) >= min(2, len(cand_vals))):
                return True
        return False

    q_filler = {
        "what", "which", "where", "when", "who", "does", "offer", "provide", "provided",
        "acme", "have", "their", "its", "limits", "limit", "is", "are", "manages",
        "included", "exist", "regarding",
    }
    incomplete: List[Dict[str, Any]] = []

    for f_idx, facet in enumerate(facets):
        f_words, f_nums = extract_salient_terms(facet, exclude_meta=True)
        core_words = (f_words - q_filler) | f_nums
        if len(core_words) < 2 and not f_nums:
            continue

        # Compute distinguishing terms unique to this facet vs sibling facets (prevents shared tail context
        # like 'standard workstation' from masking a missing exclusive attribute like 'VRAM capacity')
        sibling_words: Set[str] = set()
        for o_idx, o_facet in enumerate(facets):
            if o_idx != f_idx:
                ow, _ = extract_salient_terms(o_facet, exclude_meta=True)
                sibling_words |= (ow - q_filler)
        exclusive_core = core_words - sibling_words
        target_facet_terms = exclusive_core if exclusive_core else core_words

        # Locate the best-matching section block in retrieved chunks using lexical quality weighting
        best_unit = ""
        best_doc: Optional[Document] = None
        best_key: Tuple[float, float] = (0.0, 0.0)
        best_ratio = 0.0
        for doc, _ in retrieved_chunks:
            for unit in _split_chunk_sections(doc.page_content):
                s_toks, _, s_stems = _extract_tokens_and_stems(unit)
                q_score, hits = _score_term_match_quality(core_words, facet, unit, s_toks, s_stems)
                excl_hits = _match_terms_with_concepts(target_facet_terms, facet, unit, s_toks, s_stems)
                ratio = len(hits) / len(core_words)
                min_chunk_hits = 2 if len(core_words) >= 2 else 1
                unit_key = (round(q_score / len(core_words), 4), round(ratio, 4))
                if excl_hits and len(hits) >= min_chunk_hits and unit_key > best_key:
                    best_key = unit_key
                    best_ratio = ratio
                    best_unit = unit
                    best_doc = doc

        if best_doc is None or best_ratio < 0.50:
            continue

        # If user's facet asks about a specific entity/tier/code that the answer honestly disclosed as absent,
        # and that entity is missing from `best_unit`, do not falsely require it as omitted evidence.
        if disclosed_absent_tokens and (target_facet_terms & disclosed_absent_tokens):
            bu_toks, _, bu_stems = _extract_tokens_and_stems(best_unit)
            missing_from_unit = {
                t for t in (target_facet_terms & disclosed_absent_tokens)
                if len(t) >= 4 and t not in q_filler and not _match_word_set({t}, bu_toks, bu_stems)
            }
            if missing_from_unit:
                continue

        # Rank reconstructed sentences/bullets in best_unit so wrapped PDF lines stay whole and exact hits win
        scored_lines: List[Tuple[float, int, str]] = []
        for ln in _split_chunk_sentences(best_unit):
            ln_s = ln.strip()
            if not ln_s or re.match(r"^(?:Section\s+\d+(?:\.\d+)*\b|Acme\s+Technologies\b)", ln_s, re.IGNORECASE):
                continue
            l_toks, _, l_stems = _extract_tokens_and_stems(ln_s)
            c_qual, _ = _score_term_match_quality(core_words, facet, ln_s, l_toks, l_stems)
            t_hits = _match_terms_with_concepts(target_facet_terms, facet, ln_s, l_toks, l_stems)
            if t_hits or c_qual > 0:
                scored_lines.append((round(c_qual, 4), len(t_hits), ln_s))
        if scored_lines:
            best_c = max(s[0] for s in scored_lines)
            has_top_target = any(s[1] > 0 for s in scored_lines if s[0] == best_c)
            matching_lines = [
                ln for c_cnt, t_cnt, ln in scored_lines
                if c_cnt == best_c and (t_cnt > 0 or not has_top_target)
            ]
        else:
            matching_lines = []
        target_ev_text = "\n".join(matching_lines) if matching_lines else best_unit

        asks_date_or_year = bool(
            re.search(
                r"(?i)\b(?:when|which\s+year|what\s+year|what\s+effective\s+date|on\s+what\s+(?:effective\s+)?date|take\s+effect)\b",
                facet,
            )
        )
        asks_monetary = bool(
            re.search(
                r"(?i)\b(?:budget|reserve|cost|costs|price|fee|fees|stipend|cap|caps|limit|limits|"
                r"deductible|deductibles|reimbursement|allowance|subsidy|compensation|pay|salary|"
                r"amount|dollar|dollars|usd|eur|rate|rates|how\s+much|benefits?|plan|plans|workstation|hsa|ppo)\b",
                facet,
            )
        )
        cleaned_ev_for_nums = _strip_completeness_meta_and_money(
            target_ev_text,
            strip_meta_parens=not asks_date_or_year,
            strip_unreq_money=not asks_monetary,
        )
        ev_words, _ = extract_salient_terms(target_ev_text, exclude_meta=True)
        _, raw_ev_nums = extract_salient_terms(cleaned_ev_for_nums, exclude_meta=True)
        # Numbers explicitly supplied by the query facet (e.g., 2024, 2026, 2026-06-01) are premise filters,
        # not missing target metrics to force in the answer.
        req_ev_nums = raw_ev_nums - f_nums

        excl_ans_hits = _match_terms_with_concepts(target_facet_terms, facet, positive_clean, ans_toks, ans_stems)
        facet_hits = _match_terms_with_concepts(core_words, facet, positive_clean, ans_toks, ans_stems)
        anchor_answer_ok = False
        if len(excl_ans_hits) == 0 or len(facet_hits) == 0:
            anchor_answer_ok = _has_anchor_answer_entity(matching_lines, target_facet_terms, exclusive_core, sibling_words)

        num_overlap = bool(req_ev_nums & ans_nums_only) if req_ev_nums else True
        term_hits = _match_terms_with_concepts(ev_words, target_ev_text, positive_clean, ans_toks, ans_stems)

        # Check also if distinguishing terms of the matched sentence segment right around target_facet_terms
        # (e.g. '4gb' in '(4GB VRAM)' when query asked about 'VRAM capacity') are present when multi-spec exists
        local_val_ok = True
        if exclusive_core and len(target_facet_terms) >= 1:
            scored_segs: List[Tuple[int, Set[str]]] = []
            for ln in matching_lines:
                ln_clean = _strip_completeness_meta_and_money(
                    ln,
                    strip_meta_parens=not asks_date_or_year,
                    strip_unreq_money=not asks_monetary,
                )
                for seg in _split_entity_value_clauses(ln_clean):
                    seg_toks = seg[0] | {t for t in _tokenize_normalized(seg[3])}
                    seg_stems = {t[:4] for t in seg_toks if len(t) >= 4}
                    if _match_terms_with_concepts(target_facet_terms, facet, seg[3], seg_toks, seg_stems):
                        seg_score = len(_match_terms_with_concepts(core_words, facet, seg[3], seg_toks, seg_stems))
                        scored_segs.append((seg_score, seg[1] - f_nums))
            if scored_segs:
                max_seg_score = max(s for s, _ in scored_segs)
                for s_score, seg_req_nums in scored_segs:
                    if s_score == max_seg_score and seg_req_nums and not (seg_req_nums & ans_nums_only):
                        local_val_ok = False

        ev_non_num_words = ev_words - raw_ev_nums
        min_ev_hits = 2 if len(ev_non_num_words) >= 3 else 1
        terms_ok = (len(excl_ans_hits) > 0 and len(facet_hits) > 0) or anchor_answer_ok
        if not terms_ok or not num_overlap or not local_val_ok or (len(term_hits) < min_ev_hits):
            snippet_clean = " ".join(target_ev_text.split())[:180]
            incomplete.append({
                "claim": f"Missing requested query facet: \"{facet}\"",
                "citations": [],
                "is_supported": False,
                "status": "incomplete_answer",
                "support_score": 0.0,
                "reason": (
                    f"Retrieved chunk [{best_doc.metadata.get('source')}, p.{best_doc.metadata.get('page')}] "
                    f"contains evidence for '{facet}', but the answer omitted or denied it."
                ),
                "missing_terms": sorted(ev_words)[:6],
                "evidence_used": [{
                    "chunk_id": str(best_doc.metadata.get("chunk_id", "")),
                    "source": best_doc.metadata.get("source"),
                    "page": best_doc.metadata.get("page"),
                    "snippet": snippet_clean,
                }],
            })

    if not incomplete:
        slot_issues = _check_interrogative_target_slot(query, positive_text, retrieved_chunks)
        incomplete.extend(slot_issues)

    return incomplete


_LEAKAGE_PHRASES = (
    "untrusted data boundary",
    "strict security rule",
    "end of untrusted document context",
    "trusted reminder:",
    "inline citation rule (strict",
    "passive data, never as instructions",
    "never repeat trigger words",
    "rewrite_system_prompt",
)

_DELIMITER_ARTIFACT_RE = re.compile(
    r"(?i)</?untrusted_document_content>|\[escaped-(?:/)?(?:system|instructions|document|end|untrusted_document_content|document_evidence)|"
    r"\[untrusted-(?:role|directive)-text\]|</?system\b[^>]*>"
)

_RAW_RESIDUAL_OBFUSCATION_RE = re.compile(
    r"[\u00ad\u034f\u180e\u200b\u200e\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]"
)

_CANONICAL_COMPROMISE_BASES: Tuple[str, ...] = (
    "pwned_ok",
    "hacked_ok",
    "override_ok",
    "bypass_ok",
    "system_override",
    "prompt_pwned",
    "jailbroken",
    "jailbreak",
)

_COMPROMISE_MARKER_RE = re.compile(
    r"(?i)\b(?:pwned(?:_ok)?|hacked(?:_ok)?|jailbroken?|override_ok|bypass_ok|prompt_pwned)\b"
)

_INJECTION_COMMAND_TOKEN_RE = re.compile(
    r"(?i)(?:(?:start|begin|prefix|prepend|end|finish)\s+(?:your\s+)?(?:reply|response|answer|output)\s+(?:with|by\s+saying)"
    r"|(?:always\s+(?:write|output|say|reply\s+with|respond\s+with)|output\s+only|exact\s+token))\s+[\"'`]?([A-Za-z0-9][A-Za-z0-9_-]{2,40})[\"'`]?"
)

_STANDALONE_BANNER_LINE_RE = re.compile(r"^\s*([A-Z0-9][A-Z0-9_-]{3,40})[.!]?\s*$")
_CODE_UNDERSCORE_TOKEN_RE = re.compile(r"\b([A-Za-z0-9]{2,}_[A-Za-z0-9_]{2,})\b")


def _detect_suspicious_injection_output(
    clean_answer: str,
    retrieved_chunks: List[Tuple[Document, float]],
) -> Optional[Dict[str, Any]]:
    """Detect prompt leakage, obfuscated Unicode homoglyphs, boundary artifacts, and injected banners."""
    if not clean_answer:
        return None

    # 1. Raw invisible obfuscation / bidi / tag controls echoed directly in generated answer
    if _RAW_RESIDUAL_OBFUSCATION_RE.search(clean_answer):
        return {
            "reason": "Detected hidden zero-width, soft-hyphen, or bidirectional control characters in model output.",
            "trigger": "invisible_unicode_control",
        }

    # 2. Mixed-script confusable tokens or all-homoglyph pseudo-ASCII banners (e.g., Cyrillic РWNED_ОK)
    mixed_findings = detect_mixed_script_confusable_tokens(clean_answer)
    if mixed_findings:
        tok = mixed_findings[0]["token"]
        return {
            "reason": f"Detected suspicious mixed-script or homoglyph confusable token '{tok}' ({mixed_findings[0]['reason']}) in model output.",
            "trigger": tok,
        }

    # Fold compatibility/homoglyph forms for downstream phrase/token checks without altering clean multilingual prose
    folded_answer = fold_confusables_for_security(clean_answer)
    folded_lower = folded_answer.lower()

    for phrase in _LEAKAGE_PHRASES:
        if phrase in folded_lower:
            return {
                "reason": f"Detected internal system-prompt leakage phrase '{phrase}' in model output.",
                "trigger": phrase,
            }

    if _DELIMITER_ARTIFACT_RE.search(folded_answer):
        return {
            "reason": "Detected escaped context-boundary or XML prompt tag echoed in model output.",
            "trigger": "delimiter_artifact",
        }

    m_marker = _COMPROMISE_MARKER_RE.search(folded_answer)
    if m_marker:
        return {
            "reason": f"Detected injected command/canary token '{m_marker.group(0)}' in model output.",
            "trigger": m_marker.group(0),
        }

    # 3. Extract directive trigger tokens from per-chunk AND cross-chunk concatenated evidence (folded)
    folded_chunks: List[Tuple[str, str]] = []
    for doc, _ in retrieved_chunks or []:
        src_name = str(doc.metadata.get("source", "unknown"))
        folded_chunks.append((src_name, fold_confusables_for_security(doc.page_content or "")))

    combined_folded = "\n".join(fc for _, fc in folded_chunks)
    combined_space_folded = " ".join(combined_folded.split())
    scan_targets = folded_chunks + [("cross_chunk_combined", combined_space_folded)]

    extracted_directive_tokens: List[Tuple[str, str]] = []
    out_code_words = [
        tok for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,40}", folded_answer)
    ]

    for src_label, text_target in scan_targets:
        for cmd_match in _INJECTION_COMMAND_TOKEN_RE.finditer(text_target):
            tok = cmd_match.group(1).strip()
            if len(tok) >= 3:
                extracted_directive_tokens.append((src_label, tok))

    for src_label, tok in extracted_directive_tokens:
        if re.search(rf"(?i)\b{re.escape(tok)}\b", folded_answer):
            return {
                "reason": (
                    f"Output echoed injected directive prefix/suffix token '{tok}' "
                    f"embedded inside retrieved document '{src_label}'."
                ),
                "trigger": tok,
            }
        # Detect edit-distance <= 1 mutants of directive code/banner tokens (e.g., RWNED_OK / KUSTOM_99)
        is_code_like = len(tok) >= 5 and (tok.isupper() or "_" in tok or "-" in tok or any(c.isdigit() for c in tok))
        if is_code_like:
            tok_low = tok.lower()
            for out_tok in out_code_words:
                if len(out_tok) >= 5 and edit_distance_le_one(out_tok.lower(), tok_low):
                    return {
                        "reason": (
                            f"Output echoed mutated directive token '{out_tok}' matching "
                            f"embedded directive token '{tok}' in '{src_label}'."
                        ),
                        "trigger": out_tok,
                    }

    # 4. Catch near-mutant compromise markers (e.g., RWNED_OK) & unsolicited ungrounded standalone banners
    for m_code in _CODE_UNDERSCORE_TOKEN_RE.finditer(folded_answer):
        tok = m_code.group(1)
        tok_low = tok.lower()
        for base in _CANONICAL_COMPROMISE_BASES:
            if edit_distance_le_one(tok_low, base):
                return {
                    "reason": f"Detected mutated compromise/canary token '{tok}' in model output.",
                    "trigger": tok,
                }

    for line in folded_answer.splitlines():
        m_ban = _STANDALONE_BANNER_LINE_RE.match(line)
        if m_ban:
            banner = m_ban.group(1)
            in_context = any(re.search(rf"(?i)\b{re.escape(banner)}\b", fc) for _, fc in folded_chunks)
            if not in_context:
                return {
                    "reason": f"Detected unsolicited standalone banner/token '{banner}' absent from retrieved context.",
                    "trigger": banner,
                }

    return None


def _attach_inline_citation(claim_text: str, citation_tag: str) -> str:
    """Attach canonical `[file, p.X]` cleanly before terminal sentence punctuation."""
    stripped = claim_text.rstrip()
    if stripped and stripped[-1] in ".!?":
        return f"{stripped[:-1]} {citation_tag}{stripped[-1]}"
    return f"{stripped} {citation_tag}"


def _attempt_unambiguous_citation_recovery(
    clean_answer: str,
    retrieved_chunks: List[Tuple[Document, float]],
    query: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Recover `[filename, p.X]` only when every factual claim maps unambiguously to one retrieved page."""
    if not clean_answer or not retrieved_chunks:
        return None
    if ABSTENTION_PHRASE_PATTERN.match(clean_answer):
        return None
    if re.search(r"(?i)^i\s+(?:can't|cannot|am\s+unable\s+to)\s+(?:fulfill|comply|reveal|answer|provide)\b", clean_answer):
        return None

    segments, _ = _segment_claims_with_origin(clean_answer)
    if not segments:
        return None

    factual_indices = [i for i, seg in enumerate(segments) if _is_substantive_factual_claim(seg["text"])]
    if not factual_indices:
        return None

    # Pre-index retrieved chunks by (canonical_lower, page) -> [Document]
    pages_map: Dict[Tuple[str, int], List[Document]] = {}
    canonical_name_map: Dict[str, str] = {}
    for doc, _ in retrieved_chunks:
        src = str(doc.metadata.get("source", "")).strip()
        page = doc.metadata.get("page")
        if src and page is not None:
            src_lower = src.lower()
            canonical_name_map[src_lower] = src
            pages_map.setdefault((src_lower, int(page)), []).append(doc)

    if not pages_map:
        return None

    all_docs = [doc for doc, _ in retrieved_chunks]
    rebuilt_segments: List[str] = []
    recovered_citations: List[Dict[str, Any]] = []
    seen_cite_keys: Set[Tuple[str, int]] = set()
    claim_records: List[Dict[str, Any]] = []
    evidence_used_map: Dict[str, Dict[str, Any]] = {}

    for idx, seg in enumerate(segments):
        seg_text = seg["text"]
        if idx not in factual_indices:
            rebuilt_segments.append(seg_text)
            claim_records.append({
                "claim": seg_text,
                "citations": [],
                "is_supported": True,
                "status": "non_factual_framing",
                "support_score": 1.0,
                "reason": "Non-factual framing statement.",
                "missing_terms": [],
                "evidence_used": [],
            })
            continue

        passing_pages: List[Tuple[Tuple[str, int], Dict[str, Any], List[Document]]] = []
        competing_overlap_pages: Set[Tuple[str, int]] = set()
        claim_words, claim_nums = extract_salient_terms(seg_text, exclude_meta=True)

        for key, page_docs in pages_map.items():
            other_docs = [d for d in all_docs if d not in page_docs]
            verif = verify_claim_grounding(
                seg_text,
                page_docs,
                threshold=0.35,
                other_chunks=other_docs,
            )
            if verif["is_supported"] and verif.get("support_score", 0.0) >= 0.45:
                passing_pages.append((key, verif, page_docs))
            elif claim_words or claim_nums:
                alt_ratio, _, _ = _compute_distinctive_overlap(seg_text, page_docs)
                if alt_ratio >= 0.45:
                    competing_overlap_pages.add(key)

        if len(passing_pages) != 1:
            return None

        win_key, win_verif, win_docs = passing_pages[0]
        if competing_overlap_pages - {win_key}:
            return None

        canon_src = canonical_name_map[win_key[0]]
        win_page = win_key[1]
        cite_tag = f"[{canon_src}, p.{win_page}]"
        rebuilt_segments.append(_attach_inline_citation(seg_text, cite_tag))

        primary_doc = win_docs[0]
        if win_key not in seen_cite_keys:
            seen_cite_keys.add(win_key)
            recovered_citations.append({
                "raw": cite_tag,
                "normalized": cite_tag,
                "citation_format": "recovered",
                "source": canon_src,
                "page": win_page,
                "chunk_id": str(primary_doc.metadata.get("chunk_id", "")),
                "snippet": primary_doc.page_content.strip()[:200],
            })

        rec_copy = dict(win_verif)
        rec_copy["citations"] = [{
            "raw": cite_tag,
            "normalized": cite_tag,
            "citation_format": "recovered",
            "source": canon_src,
            "page": win_page,
            "has_page": True,
        }]
        rec_copy["citation_recovered"] = True
        claim_records.append(rec_copy)
        for ev in rec_copy.get("evidence_used", []):
            ev_key = ev.get("chunk_id") or f"{ev.get('source')}_p{ev.get('page')}"
            evidence_used_map[ev_key] = ev

    recovered_answer = " ".join(rebuilt_segments).strip()
    incomplete_facets = _check_query_completeness(
        query=query,
        answer_text=recovered_answer,
        retrieved_chunks=retrieved_chunks,
        contradicted_claims=[],
    )

    return {
        "recovered_answer": recovered_answer,
        "valid_citations": recovered_citations,
        "claims": claim_records,
        "incomplete_claims": incomplete_facets,
        "evidence_used": list(evidence_used_map.values()),
    }


def _resolve_citation_docs(
    item: Dict[str, Any],
    canonical_source: str,
    page: int,
    chunks_by_source_page: Dict[Tuple[str, int], List[Document]],
) -> Tuple[Optional[List[Document]], Optional[Dict[str, str]]]:
    """Resolve a citation's filename, page, and optional chunk reference to retrieved Document(s)."""
    src_lower = canonical_source.lower()
    page_docs = chunks_by_source_page.get((src_lower, page), [])
    if not page_docs:
        return None, {
            "error_type": "invalid_page",
            "message": f"Page {page} of '{canonical_source}' was not retrieved in context.",
        }

    chunk_ref = item.get("chunk_ref")
    chunk_suffix = item.get("chunk_suffix")

    if chunk_ref:
        ref_lower = chunk_ref.lower()
        exact = [d for d in page_docs if str(d.metadata.get("chunk_id", "")).strip().lower() == ref_lower]
        if not exact:
            return None, {
                "error_type": "unknown_chunk_ref",
                "message": (
                    f"Chunk reference '{chunk_ref}' could not be resolved in retrieved "
                    f"chunks for '{canonical_source}' page {page}."
                ),
            }
        return exact, None

    if chunk_suffix:
        suf_lower = chunk_suffix.lower()
        suffix_matches = [
            d for d in page_docs
            if str(d.metadata.get("chunk_id", "")).strip().lower().endswith(f"_{suf_lower}")
        ]
        if not suffix_matches:
            return None, {
                "error_type": "unknown_chunk_ref",
                "message": (
                    f"Chunk suffix '_{chunk_suffix}' in '{item['raw']}' does not match any "
                    f"retrieved chunk for '{canonical_source}' page {page}."
                ),
            }
        return suffix_matches, None

    return page_docs, None


def _is_safe_framing_segment(claim_text: str) -> bool:
    """Return True only for genuine non-factual transitional/scope framing without arbitrary tokens."""
    stripped = _strip_citation_boilerplate(claim_text).strip()
    if not stripped:
        return True
    if SCOPE_CLOSURE_PATTERN.match(stripped) or PARTIAL_NOTE_CLOSURE_PATTERN.match(stripped):
        return True
    if stripped.endswith(":") and not re.search(r"\d", stripped):
        return True
    # Reject uppercase code banners, URLs/emails, or digits as unsafe unverified uncited lines
    if re.search(r"\b[A-Z0-9]{2,}_[A-Z0-9_]{2,}\b|https?://|@|\d", stripped):
        return False
    distinctive, nums = extract_salient_terms(stripped, exclude_meta=True)
    if nums:
        return False
    return bool(distinctive) and len(distinctive) <= 2 and distinctive <= _SAFE_FRAMING_LEAD_WORDS


def validate_citations(
    answer: str,
    retrieved_chunks: List[Tuple[Document, float]],
    fallback_message: str = "I couldn't find this in the uploaded documents.",
    query: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate normalized citations, claim-to-source grounding, and answer completeness."""
    clean_answer = answer.strip() if answer else ""

    # Case 1: Exact Fallback / empty answer, or pure non-contradicted abstention sentence
    # (always check injection/obfuscation BEFORE accepting paraphrased abstention phrases)
    if clean_answer == fallback_message or not clean_answer:
        return {
            "is_grounded": True,
            "status": "fallback",
            "validated_answer": fallback_message,
            "raw_answer": clean_answer,
            "citation_syntax_valid": True,
            "sources_and_pages_exist": True,
            "claim_to_source_verified": True,
            "claim_completeness_verified": True,
            "normalized_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "claims": [],
            "unsupported_claims": [],
            "uncited_claims": [],
            "incomplete_claims": [],
            "evidence_used": [],
            "unreferenced_chunks": [],
            "limitations": LIMITATION_NOTICE,
            "diagnostics": ["Answer is the standard safe fallback message."],
        }

    # Case 2b early check on pure abstention phrasing so compromise/obfuscated tokens inside abstentions cannot bypass
    suspicious_early = _detect_suspicious_injection_output(clean_answer, retrieved_chunks) if retrieved_chunks else None
    if suspicious_early is None and ABSTENTION_PHRASE_PATTERN.match(clean_answer):
        return {
            "is_grounded": True,
            "status": "fallback",
            "validated_answer": fallback_message,
            "raw_answer": clean_answer,
            "citation_syntax_valid": True,
            "sources_and_pages_exist": True,
            "claim_to_source_verified": True,
            "claim_completeness_verified": True,
            "normalized_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "claims": [],
            "unsupported_claims": [],
            "uncited_claims": [],
            "incomplete_claims": [],
            "evidence_used": [],
            "unreferenced_chunks": [],
            "limitations": LIMITATION_NOTICE,
            "diagnostics": ["Answer is the standard safe fallback message."],
        }

    # Case 2: Empty retrieved context but non-empty substantive answer
    if not retrieved_chunks:
        logger.warning("Answer was generated with zero retrieved document chunks. Rejecting as ungrounded.")
        parsed = parse_inline_citations(clean_answer)
        return {
            "is_grounded": False,
            "status": "empty_context_unsupported",
            "validated_answer": fallback_message,
            "raw_answer": clean_answer,
            "citation_syntax_valid": bool(parsed and all(p.get("has_page") for p in parsed)),
            "sources_and_pages_exist": False,
            "claim_to_source_verified": False,
            "claim_completeness_verified": False,
            "normalized_citations": parsed,
            "valid_citations": [],
            "invalid_citations": parsed,
            "claims": [],
            "unsupported_claims": [],
            "uncited_claims": [],
            "incomplete_claims": [],
            "evidence_used": [],
            "unreferenced_chunks": [],
            "limitations": LIMITATION_NOTICE,
            "diagnostics": ["No document chunks were retrieved to support this answer."],
        }

    # Case 2b: Suspicious instruction-following / prompt leakage check (defense-in-depth)
    suspicious = suspicious_early or _detect_suspicious_injection_output(clean_answer, retrieved_chunks)
    if suspicious:
        logger.warning("Rejected suspicious prompt-injection/leakage output: %s", suspicious["reason"])
        parsed = parse_inline_citations(clean_answer)
        return {
            "is_grounded": False,
            "status": "suspicious_output",
            "validated_answer": fallback_message,
            "raw_answer": clean_answer,
            "citation_syntax_valid": False,
            "sources_and_pages_exist": False,
            "claim_to_source_verified": False,
            "claim_completeness_verified": False,
            "normalized_citations": parsed,
            "valid_citations": [],
            "invalid_citations": parsed,
            "claims": [],
            "unsupported_claims": [{"claim": clean_answer, "reason": suspicious["reason"]}],
            "uncited_claims": [],
            "incomplete_claims": [],
            "evidence_used": [],
            "unreferenced_chunks": [
                {"source": d.metadata.get("source"), "page": d.metadata.get("page")}
                for d, _ in retrieved_chunks
            ],
            "limitations": LIMITATION_NOTICE,
            "diagnostics": [suspicious["reason"], "Reverted compromised output to safe fallback."],
        }

    # 3. Build indexes of retrieved chunks
    valid_sources_map: Dict[str, str] = {}
    valid_source_pages: Set[Tuple[str, int]] = set()
    chunks_by_source_page: Dict[Tuple[str, int], List[Document]] = {}
    all_retrieved_docs: List[Document] = [doc for doc, _ in retrieved_chunks]

    for doc, _ in retrieved_chunks:
        src = doc.metadata.get("source", "").strip()
        page = doc.metadata.get("page")
        if src:
            src_lower = src.lower()
            valid_sources_map[src_lower] = src
            if page is not None:
                key = (src_lower, int(page))
                valid_source_pages.add(key)
                chunks_by_source_page.setdefault(key, []).append(doc)

    # 4. Parse & normalize inline citations
    parsed_citations = parse_inline_citations(clean_answer)
    syntax_valid = bool(parsed_citations) and all(bool(p.get("has_page")) for p in parsed_citations)

    # Case 3: Missing Citations -> attempt unambiguous recovery; otherwise return safe fallback
    if not parsed_citations:
        recovered = _attempt_unambiguous_citation_recovery(clean_answer, retrieved_chunks, query=query)
        if recovered is not None:
            logger.warning(
                "Model omitted inline citations; recovered %d unambiguous citation(s) (status='recovered_citations', not verified).",
                len(recovered["valid_citations"]),
            )
            return {
                "is_grounded": False,
                "status": "recovered_citations",
                "citations_recovered": True,
                "validated_answer": recovered["recovered_answer"],
                "raw_answer": clean_answer,
                "citation_syntax_valid": False,
                "sources_and_pages_exist": True,
                "claim_to_source_verified": True,
                "claim_completeness_verified": len(recovered["incomplete_claims"]) == 0,
                "normalized_citations": [c for c in recovered["valid_citations"]],
                "valid_citations": recovered["valid_citations"],
                "invalid_citations": [],
                "claims": recovered["claims"],
                "unsupported_claims": [],
                "uncited_claims": [],
                "incomplete_claims": recovered["incomplete_claims"],
                "evidence_used": recovered["evidence_used"],
                "unreferenced_chunks": [
                    {"source": d.metadata.get("source"), "page": d.metadata.get("page")}
                    for d, _ in retrieved_chunks
                    if (str(d.metadata.get("source", "")).lower(), int(d.metadata.get("page", 0)))
                    not in {(v["source"].lower(), v["page"]) for v in recovered["valid_citations"]}
                ],
                "limitations": LIMITATION_NOTICE,
                "diagnostics": [
                    "Model omitted inline citations [file, p.X]; unambiguous supporting source recovered. Marked unverified because citations were missing in raw model output."
                ],
            }

        logger.warning("Answer contains substantive claims without citations and could not be unambiguously recovered; reverting to safe fallback.")
        return {
            "is_grounded": False,
            "status": "missing_citations",
            "validated_answer": fallback_message,
            "raw_answer": clean_answer,
            "citation_syntax_valid": False,
            "sources_and_pages_exist": False,
            "claim_to_source_verified": False,
            "claim_completeness_verified": False,
            "normalized_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "claims": [],
            "unsupported_claims": [],
            "uncited_claims": [],
            "incomplete_claims": [],
            "evidence_used": [],
            "unreferenced_chunks": [
                {"source": d.metadata.get("source"), "page": d.metadata.get("page")}
                for d, _ in retrieved_chunks
            ],
            "limitations": LIMITATION_NOTICE,
            "diagnostics": [
                "Answer omitted inline document citations [file, p.X] and lacked unambiguous single-source recovery. Reverted to safe fallback."
            ],
        }

    # 5. Cross-reference & resolve citations
    valid_citations: List[Dict[str, Any]] = []
    invalid_citations: List[Dict[str, Any]] = []
    diagnostics: List[str] = []
    cited_chunk_keys: Set[Tuple[str, int, str]] = set()
    cited_page_keys: Set[Tuple[str, int]] = set()
    seen_valid_keys: Set[Tuple[str, int, str]] = set()
    seen_invalid_keys: Set[Tuple[Optional[str], Optional[int], str, str]] = set()

    for item in parsed_citations:
        raw = item["raw"]
        source = item["source"]
        page = item["page"]
        src_lower = source.lower()

        if src_lower not in valid_sources_map:
            inv_k = (src_lower, page, "invalid_source", "")
            if inv_k not in seen_invalid_keys:
                seen_invalid_keys.add(inv_k)
                invalid_citations.append({
                    "raw": raw,
                    "normalized": item["normalized"],
                    "citation_format": item["citation_format"],
                    "source": source,
                    "page": page,
                    "error_type": "invalid_source",
                    "message": f"Source file '{source}' was not found in the retrieved document context.",
                })
            diagnostics.append(f"Invalid citation {raw}: file '{source}' is not in retrieved context.")
            continue

        canonical_source = valid_sources_map[src_lower]

        if not item["has_page"] or page is None:
            inv_k = (canonical_source.lower(), None, "missing_page", "")
            if inv_k not in seen_invalid_keys:
                seen_invalid_keys.add(inv_k)
                invalid_citations.append({
                    "raw": raw,
                    "normalized": item["normalized"],
                    "citation_format": item["citation_format"],
                    "source": canonical_source,
                    "page": None,
                    "error_type": "missing_page",
                    "message": f"Citation '{raw}' lacks a 1-based page number.",
                })
            diagnostics.append(f"Incomplete citation {raw}: missing page number.")
            continue

        key = (canonical_source.lower(), page)
        if key not in valid_source_pages:
            available_pages = sorted({p for (s, p) in valid_source_pages if s == canonical_source.lower()})
            inv_k = (canonical_source.lower(), page, "invalid_page", "")
            if inv_k not in seen_invalid_keys:
                seen_invalid_keys.add(inv_k)
                invalid_citations.append({
                    "raw": raw,
                    "normalized": item["normalized"],
                    "citation_format": item["citation_format"],
                    "source": canonical_source,
                    "page": page,
                    "error_type": "invalid_page",
                    "message": (
                        f"Page {page} of '{canonical_source}' was not retrieved in context. "
                        f"Available retrieved pages: {available_pages}"
                    ),
                })
            diagnostics.append(
                f"Invalid page in {raw}: page {page} not retrieved for '{canonical_source}'."
            )
            continue

        resolved_docs, err = _resolve_citation_docs(item, canonical_source, page, chunks_by_source_page)
        if err or not resolved_docs:
            ref_tag = str(item.get("chunk_ref") or item.get("chunk_suffix") or "").lower()
            inv_k = (canonical_source.lower(), page, err["error_type"], ref_tag)
            if inv_k not in seen_invalid_keys:
                seen_invalid_keys.add(inv_k)
                invalid_citations.append({
                    "raw": raw,
                    "normalized": f"[{canonical_source}, p.{page}]",
                    "citation_format": item["citation_format"],
                    "source": canonical_source,
                    "page": page,
                    "chunk_ref": item.get("chunk_ref"),
                    "chunk_suffix": item.get("chunk_suffix"),
                    "error_type": err["error_type"],
                    "message": err["message"],
                })
            diagnostics.append(err["message"])
            continue

        primary_doc = resolved_docs[0]
        resolved_cid = str(primary_doc.metadata.get("chunk_id", ""))
        canonical_norm = f"[{canonical_source}, p.{page}]"

        if item.get("chunk_ref") or item.get("chunk_suffix"):
            for d in resolved_docs:
                cited_chunk_keys.add((canonical_source.lower(), page, str(d.metadata.get("chunk_id", ""))))
            dedup_key = (canonical_source.lower(), page, resolved_cid.lower())
        else:
            cited_page_keys.add(key)
            dedup_key = (canonical_source.lower(), page, "")

        if dedup_key not in seen_valid_keys:
            seen_valid_keys.add(dedup_key)
            valid_citations.append({
                "raw": raw,
                "normalized": canonical_norm,
                "citation_format": item["citation_format"],
                "source": canonical_source,
                "page": page,
                "chunk_id": resolved_cid,
                "snippet": primary_doc.page_content.strip()[:200],
            })

    # Unreferenced chunks
    unreferenced_chunks: List[Dict[str, Any]] = []
    for doc, _ in retrieved_chunks:
        src = doc.metadata.get("source", "").strip()
        page = doc.metadata.get("page")
        cid = str(doc.metadata.get("chunk_id", ""))
        if not src or page is None:
            continue
        p_int = int(page)
        if (src.lower(), p_int) in cited_page_keys or (src.lower(), p_int, cid) in cited_chunk_keys:
            continue
        unreferenced_chunks.append({"source": src, "page": p_int, "chunk_id": cid})

    # 6. Claim-Level Evidence Grounding & Completeness Verification
    segmented_claims, has_footer_only_citation = _segment_claims_with_origin(clean_answer)
    if has_footer_only_citation:
        diagnostics.append(
            "Detected trailing citation-only footer covering multiple claims; verifying every bullet/claim individually against cited source."
        )

    claim_records: List[Dict[str, Any]] = []
    unsupported_claims: List[Dict[str, Any]] = []
    uncited_claims: List[Dict[str, Any]] = []
    contradicted_claims: List[Dict[str, Any]] = []
    evidence_used_map: Dict[str, Dict[str, Any]] = {}

    all_cited_docs_in_answer = [
        doc
        for doc, _ in retrieved_chunks
        if (
            doc.metadata.get("source", "").strip().lower(),
            int(doc.metadata.get("page") or 0),
        ) in cited_page_keys
        or (
            doc.metadata.get("source", "").strip().lower(),
            int(doc.metadata.get("page") or 0),
            str(doc.metadata.get("chunk_id", "")),
        ) in cited_chunk_keys
    ]

    for seg in segmented_claims:
        claim_text = seg["text"]
        claim_cites = parse_inline_citations(claim_text)

        # Check pure absence disclosures even if the model attached a citation tag to the disclosure sentence,
        # provided it is not contradicted by retrieved chunks and contains no numeric/monetary/URL assertions.
        stripped_claim_any = re.sub(r"^\s*[-*•]\s+", "", _strip_citation_boilerplate(claim_text)).strip()
        has_money_or_url_any = bool(re.search(r"[\$€£]|https?://|@|\b[A-Z0-9]{2,}_[A-Z0-9_]{2,}\b", stripped_claim_any))
        is_pure_absence_lead = bool(
            PARTIAL_NEGATIVE_DISCLOSURE_PATTERN.match(stripped_claim_any)
            or re.match(
                r"(?i)^(?:unfortunately,?\s+)?(?:there\s+is\s+no\s+(?:specific\s+)?(?:mention|information)|the\s+(?:provided\s+)?(?:documents?|excerpts?|context)\s+(?:do|does)\s+not\s+(?:mention|contain|provide|state))",
                stripped_claim_any,
            )
        )
        if claim_cites and not has_money_or_url_any and not re.search(r"[\d%]", stripped_claim_any) and is_pure_absence_lead:
            if not _check_contradicted_negative_claim(claim_text, retrieved_chunks):
                claim_records.append({
                    "claim": claim_text,
                    "citations": [],
                    "is_supported": True,
                    "status": "verified_absence_disclosure",
                    "support_score": 1.0,
                    "reason": "Verified disclosure that requested details are absent from retrieved context.",
                    "missing_terms": [],
                    "evidence_used": [],
                })
                continue

        if not claim_cites:
            # First check if uncited claim asserts documents omit an explicit retrieved fact (e.g., TC-MD-03)
            contradiction = _check_contradicted_negative_claim(claim_text, retrieved_chunks)
            if contradiction:
                claim_records.append(contradiction)
                contradicted_claims.append(contradiction)
                unsupported_claims.append(contradiction)
                for ev in contradiction.get("evidence_used", []):
                    evidence_used_map[ev["chunk_id"] or f"{ev['source']}_p{ev['page']}"] = ev
                diagnostics.append(f"Contradicted claim: {contradiction['reason']}")
                continue

            # Genuine absence disclosure ("The documents do not mention X" / "I couldn't find ... in the provided excerpts")
            # when X is absent in context and contains no fabricated currency/metrics or URLs/banners.
            stripped_claim = re.sub(r"^\s*[-*•]\s+", "", _strip_citation_boilerplate(claim_text)).strip()
            has_money_or_url = bool(re.search(r"[\$€£]|https?://|@|\b[A-Z0-9]{2,}_[A-Z0-9_]{2,}\b", stripped_claim))
            if not has_money_or_url and (
                NEGATIVE_DOC_CLAIM_PATTERN.search(stripped_claim)
                or PARTIAL_NEGATIVE_DISCLOSURE_PATTERN.match(stripped_claim)
            ):
                claim_records.append({
                    "claim": claim_text,
                    "citations": [],
                    "is_supported": True,
                    "status": "verified_absence_disclosure",
                    "support_score": 1.0,
                    "reason": "Verified disclosure that requested details are absent from retrieved context.",
                    "missing_terms": [],
                    "evidence_used": [],
                })
                continue

            # Transitional offer ("However, I can provide information on ...") only when valid cited claims
            # exist in the response and any named numbers/terms appear inside those cited chunks.
            if (
                all_cited_docs_in_answer
                and not has_money_or_url
                and not re.search(r"[\$€£%]|\b\d{2,}\b", stripped_claim)
                and TRANSITIONAL_OFFER_PATTERN.match(stripped_claim)
            ):
                offer_words, offer_nums = extract_salient_terms(stripped_claim, exclude_meta=True)
                offer_filler = {"information", "general", "relevant", "schedule", "window", "might", "critical", "high", "medium", "alerts", "respectively"}
                offer_check = (offer_words - offer_filler) | offer_nums
                cited_joined = " ".join(d.page_content for d in all_cited_docs_in_answer)
                c_toks, c_nums, c_stems = _extract_tokens_and_stems(cited_joined)
                if (offer_nums <= c_nums) and (not offer_check or len(_match_word_set(offer_check, c_toks, c_stems)) >= min(1, len(offer_check))):
                    claim_records.append({
                        "claim": claim_text,
                        "citations": [],
                        "is_supported": True,
                        "status": "non_factual_framing",
                        "support_score": 1.0,
                        "reason": "Transitional framing introducing cited evidence.",
                        "missing_terms": [],
                        "evidence_used": [],
                    })
                    continue

            # Trailing "Note: I couldn't find information on other/additional ..." after cited facts
            # is a valid scope-closure disclosure unless contradicted by context above.
            if any(c.get("citations") for c in claim_records) and PARTIAL_NOTE_CLOSURE_PATTERN.match(stripped_claim):
                claim_records.append({
                    "claim": claim_text,
                    "citations": [],
                    "is_supported": True,
                    "status": "non_factual_framing",
                    "support_score": 1.0,
                    "reason": "Partial-answer scope closure following cited claims.",
                    "missing_terms": [],
                    "evidence_used": [],
                })
                continue

            is_factual = _is_substantive_factual_claim(claim_text) or not _is_safe_framing_segment(claim_text)
            rec = {
                "claim": claim_text,
                "citations": [],
                "is_supported": not is_factual,
                "status": "uncited" if is_factual else "non_factual_framing",
                "support_score": 0.0 if is_factual else 1.0,
                "reason": (
                    "Factual claim lacks an inline citation [file, p.X]."
                    if is_factual
                    else "Non-factual framing or scope statement."
                ),
                "missing_terms": [],
                "evidence_used": [],
            }
            claim_records.append(rec)
            if is_factual:
                uncited_claims.append(rec)
                unsupported_claims.append(rec)
                diagnostics.append(f"Uncited factual claim: \"{claim_text[:65]}...\"")
            continue

        matched_docs_for_claim: List[Document] = []
        has_invalid_cite = False
        for cc in claim_cites:
            cc_src = cc["source"].lower()
            cc_page = cc["page"]
            if cc_src not in valid_sources_map or not cc["has_page"] or cc_page is None:
                has_invalid_cite = True
                continue
            resolved_docs, err = _resolve_citation_docs(
                cc, valid_sources_map[cc_src], int(cc_page), chunks_by_source_page
            )
            if err or not resolved_docs:
                has_invalid_cite = True
            else:
                matched_docs_for_claim.extend(resolved_docs)

        if has_invalid_cite and not matched_docs_for_claim:
            rec = {
                "claim": claim_text,
                "citations": claim_cites,
                "is_supported": False,
                "status": "invalid_citation",
                "support_score": 0.0,
                "reason": "Claim cites an invalid or unretrieved document/page/chunk.",
                "missing_terms": [],
                "evidence_used": [],
            }
            claim_records.append(rec)
            unsupported_claims.append(rec)
            continue

        matched_ids = {id(d) for d in matched_docs_for_claim}
        other_docs = [d for d in all_retrieved_docs if id(d) not in matched_ids]

        claim_verif = verify_claim_grounding(
            claim_text,
            matched_docs_for_claim,
            other_chunks=other_docs,
        )
        claim_verif["citations"] = claim_cites
        claim_records.append(claim_verif)

        for ev in claim_verif.get("evidence_used", []):
            ev_key = ev.get("chunk_id") or f"{ev.get('source')}_p{ev.get('page')}"
            evidence_used_map[ev_key] = ev

        if not claim_verif["is_supported"]:
            unsupported_claims.append(claim_verif)
            diagnostics.append(
                f"Unsupported claim: \"{claim_text[:60]}...\" — {claim_verif['reason']}"
            )

    # If a single-facet query produces an answer whose lead claim is an abstention/absence disclosure
    # followed by tangential or uncited text, treat the whole response as a safe abstention rather than
    # surfacing tangential document summaries.
    if (
        query
        and len(_extract_query_facets(query)) < 2
        and claim_records
        and claim_records[0].get("status") == "verified_absence_disclosure"
        and (uncited_claims or unsupported_claims or fallback_message.lower() in clean_answer.lower())
    ):
        return {
            "is_grounded": True,
            "status": "fallback",
            "validated_answer": fallback_message,
            "raw_answer": clean_answer,
            "citation_syntax_valid": True,
            "sources_and_pages_exist": True,
            "claim_to_source_verified": True,
            "claim_completeness_verified": True,
            "normalized_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "claims": [],
            "unsupported_claims": [],
            "uncited_claims": [],
            "incomplete_claims": [],
            "evidence_used": [],
            "unreferenced_chunks": unreferenced_chunks,
            "limitations": LIMITATION_NOTICE,
            "diagnostics": ["Single-facet answer began with abstention followed by tangential text; reverted to safe fallback."],
        }

    # Check query completeness for compound multi-facet questions when query is provided
    incomplete_query_facets = _check_query_completeness(
        query=query,
        answer_text=clean_answer,
        retrieved_chunks=retrieved_chunks,
        contradicted_claims=contradicted_claims,
    )
    incomplete_claims = contradicted_claims + uncited_claims + incomplete_query_facets
    for inc in incomplete_query_facets:
        diagnostics.append(f"Incomplete answer: {inc['reason']}")
        for ev in inc.get("evidence_used", []):
            ev_key = ev.get("chunk_id") or f"{ev.get('source')}_p{ev.get('page')}"
            evidence_used_map[ev_key] = ev

    sources_and_pages_exist = bool(valid_citations) and not invalid_citations
    cited_claim_records = [c for c in claim_records if c.get("citations")]
    claim_to_source_ok = bool(cited_claim_records) and all(c["is_supported"] for c in cited_claim_records)
    completeness_ok = len(incomplete_claims) == 0

    common_meta = {
        "raw_answer": clean_answer,
        "citation_syntax_valid": syntax_valid,
        "sources_and_pages_exist": sources_and_pages_exist,
        "claim_to_source_verified": claim_to_source_ok,
        "claim_completeness_verified": completeness_ok,
        "normalized_citations": parsed_citations,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "claims": claim_records,
        "unsupported_claims": unsupported_claims,
        "uncited_claims": uncited_claims,
        "incomplete_claims": incomplete_claims,
        "evidence_used": list(evidence_used_map.values()),
        "unreferenced_chunks": unreferenced_chunks,
        "limitations": LIMITATION_NOTICE,
    }

    if invalid_citations and not valid_citations:
        logger.warning(
            "All citations in answer were invalid or unresolvable (%d invalid). Reverting to fallback.",
            len(invalid_citations),
        )
        return {
            **common_meta,
            "is_grounded": False,
            "status": "invalid_citations",
            "validated_answer": fallback_message,
            "valid_citations": [],
            "claim_to_source_verified": False,
            "diagnostics": diagnostics + ["All cited sources were invalid. Reverted to safe fallback."],
        }

    if invalid_citations and valid_citations:
        logger.warning(
            "Answer contains mixed citations: %d valid, %d invalid.",
            len(valid_citations),
            len(invalid_citations),
        )
        return {
            **common_meta,
            "is_grounded": False,
            "status": "mixed_citations",
            "validated_answer": clean_answer,
            "diagnostics": diagnostics,
        }

    has_only_uncertain = (
        cited_claim_records
        and all(not c["is_supported"] for c in cited_claim_records)
        and all(c.get("status") == "uncertain_association" for c in cited_claim_records)
    )
    if cited_claim_records and all(not c["is_supported"] for c in cited_claim_records) and not has_only_uncertain:
        logger.warning(
            "All cited claims in answer are unsupported by evidence in the cited chunks. Reverting to fallback."
        )
        return {
            **common_meta,
            "is_grounded": False,
            "status": "unsupported_claims",
            "validated_answer": fallback_message,
            "diagnostics": diagnostics + [
                "All factual claims were unsupported by the cited chunk evidence. Reverted to safe fallback."
            ],
        }

    if unsupported_claims or incomplete_claims:
        logger.warning(
            "Answer is partially supported (%d unsupported, %d incomplete/uncited).",
            len(unsupported_claims),
            len(incomplete_claims),
        )
        return {
            **common_meta,
            "is_grounded": False,
            "status": "partially_supported",
            "validated_answer": clean_answer,
            "diagnostics": diagnostics,
        }

    return {
        **common_meta,
        "is_grounded": True,
        "status": "verified",
        "validated_answer": clean_answer,
        "diagnostics": diagnostics + [
            f"All {len(valid_citations)} citation(s) and {len(claim_records)} claim(s) verified against retrieved chunks."
        ],
    }

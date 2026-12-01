"""Utility functions for hashing, text sanitization, and logging."""

import hashlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import Dict, List

# Invisible formatting, soft hyphen, directional override, and Unicode tag characters
# used to evade pattern checks without changing rendered appearance.
_STRICT_OBFUSCATION_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
    r"\u00ad\u034f\u180e"
    r"\u200b\u200e\u200f"
    r"\u202a-\u202e\u2060-\u206f\ufeff"
    r"\U000e0000-\U000e007f]"
)

# Zero-width joiner/non-joiner embedded inside Latin/Cyrillic/Greek word runs
_WORD_INTERNAL_JOINER_RE = re.compile(r"(?<=[A-Za-z0-9_\u0370-\u052f])[\u200c\u200d]+(?=[A-Za-z0-9_\u0370-\u052f])")

# Curated UTR39-inspired confusable skeleton map used ONLY for security inspection copies.
# Never applied destructively to plain multilingual document content.
_CONFUSABLE_SKELETON_MAP: Dict[str, str] = {
    # Cyrillic uppercase
    "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u0401": "E",
    "\u041d": "H", "\u0406": "I", "\u0407": "I", "\u0408": "J", "\u041a": "K",
    "\u041c": "M", "\u041e": "O", "\u0420": "P", "\u0405": "S", "\u0422": "T",
    "\u0423": "Y", "\u0425": "X", "\u051c": "W",
    # Cyrillic lowercase
    "\u0430": "a", "\u0435": "e", "\u0451": "e", "\u0456": "i", "\u0457": "i",
    "\u0458": "j", "\u043a": "k", "\u043c": "m", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0455": "s", "\u0442": "t", "\u0443": "y", "\u0445": "x",
    "\u051d": "w", "\u0501": "d", "\u04bb": "h",
    # Greek uppercase & lowercase lookalikes
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
    "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
    "\u03bf": "o", "\u03c1": "p", "\u03c2": "c", "\u03c4": "t", "\u03c5": "u",
    "\u03c7": "x",
    # Common Latin lookalikes & dashes
    "\u0131": "i", "\u0261": "g", "\u1d04": "c", "\u1d0f": "o", "\u1d18": "p",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-",
}
_CONFUSABLE_TRANS = str.maketrans(_CONFUSABLE_SKELETON_MAP)

_SI_MICRO_UNIT_RE = re.compile(r"^[\u00b5\u03bc](?:g|m|l|s|a|v|w|f|mol|moll|bar)$", re.IGNORECASE)
_SECURITY_WORD_TOKEN_RE = re.compile(r"[^\s,;:.!?\"'`()\[\]{}<>/\\|]+")


def setup_logger(name: str) -> logging.Logger:
    """Configure and return a standardized logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def calculate_file_hash(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file for exact deduplication.

    Args:
        file_path: Absolute or relative Path to the target file.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        # Read in 64k chunks to handle larger files without high memory usage
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def strip_obfuscation_chars(text: str) -> str:
    """Remove invisible format controls, soft hyphens, bidi overrides, and tag characters."""
    if not text:
        return ""
    cleaned = _STRICT_OBFUSCATION_CHAR_RE.sub("", text)
    return _WORD_INTERNAL_JOINER_RE.sub("", cleaned)


def fold_confusables_for_security(text: str) -> str:
    """Create a compatibility-normalized, homoglyph-folded inspection copy for security checks.

    Intended strictly for detecting obfuscated instructions/canaries, never for overwriting
    legitimate multilingual content.
    """
    if not text:
        return ""
    stripped = strip_obfuscation_chars(text)
    compat = unicodedata.normalize("NFKC", stripped)
    return compat.translate(_CONFUSABLE_TRANS)


def _letter_script(ch: str) -> str:
    """Return broad script bucket for alphabetic characters."""
    if not ch.isalpha():
        return ""
    name = unicodedata.name(ch, "")
    if "LATIN" in name:
        return "LATIN"
    if "CYRILLIC" in name:
        return "CYRILLIC"
    if "GREEK" in name:
        return "GREEK"
    return name.split(" ", 1)[0] if name else "OTHER"


def detect_mixed_script_confusable_tokens(text: str) -> List[Dict[str, str]]:
    """Detect tokens mixing Latin with Cyrillic/Greek confusables or all-homoglyph pseudo-ASCII tokens."""
    if not text:
        return []
    findings: List[Dict[str, str]] = []
    seen: set[str] = set()
    compat = unicodedata.normalize("NFKC", strip_obfuscation_chars(text))

    for match in _SECURITY_WORD_TOKEN_RE.finditer(compat):
        tok = match.group(0)
        if _SI_MICRO_UNIT_RE.match(tok):
            continue

        # Decompose accents cleanly when inspecting underlying letter scripts
        nfd = unicodedata.normalize("NFD", tok)
        base_letters = [ch for ch in nfd if unicodedata.category(ch).startswith("L")]
        if len(base_letters) < 2:
            continue

        scripts = {_letter_script(ch) for ch in base_letters}
        has_latin = "LATIN" in scripts
        has_cyr_or_grk = bool(scripts & {"CYRILLIC", "GREEK"})
        folded = tok.translate(_CONFUSABLE_TRANS)

        # 1. Mixed-script spoofing within one token (e.g., РWNED_ОK, SYSТEM, pαssword)
        if has_latin and has_cyr_or_grk and tok not in seen:
            seen.add(tok)
            findings.append({
                "token": tok,
                "folded": folded,
                "reason": f"mixed_script ({'+'.join(sorted(scripts))})",
            })
            continue

        # 2. Pure non-Latin token whose EVERY letter is a Latin confusable homoglyph forming
        # an ALL_CAPS_CODE banner or suspicious ASCII identifier (while untouched Russian words
        # containing Б/Д/Ж/И/Л/П/Ч/Ш/Ы/Ю/Я are preserved cleanly).
        if not has_latin and has_cyr_or_grk:
            all_letters_confusable = all(
                unicodedata.category(ch).startswith("L") and ch in _CONFUSABLE_SKELETON_MAP
                for ch in base_letters
            )
            if all_letters_confusable and len(base_letters) >= 4 and re.fullmatch(r"[A-Za-z0-9_-]+", folded):
                if ("_" in folded or folded.isupper()) and tok not in seen:
                    seen.add(tok)
                    findings.append({
                        "token": tok,
                        "folded": folded,
                        "reason": f"homoglyph_pseudo_ascii ({'+'.join(sorted(scripts))})",
                    })
    return findings


def edit_distance_le_one(a: str, b: str) -> bool:
    """Return True if strings `a` and `b` are within Levenshtein edit distance <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(c1 != c2 for c1, c2 in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def clean_text(text: str) -> str:
    """Normalize extracted document text.

    - Replaces non-breaking spaces and carriage returns.
    - Strips invisible obfuscation characters (soft hyphens, ZWSP, bidi overrides, tags).
    - Condenses runs of multiple empty lines.
    - Strips leading and trailing whitespace.
    """
    if not text:
        return ""
    # Normalize unicode spaces and Windows CRLF
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    # Remove invisible zero-width, soft-hyphen, tag, and bidi override control characters
    normalized = strip_obfuscation_chars(normalized)
    # Replace runs of 3+ newlines with double newline to preserve paragraph separation
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    # Condense horizontal spaces (e.g. tabs or multi-spaces)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    return normalized.strip()

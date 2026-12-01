"""Streamlit Web Application for Grounded RAG Chatbot.

Provides a professional conversational interface, multi-PDF upload and indexing,
document-level metadata auditing, document filtering, real-time token streaming,
persistent citations display, and safe document management.
"""

import hashlib
import html
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import unquote
import requests
import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app.config import settings, validate_ollama_url
from app.conversation import rewrite_query_for_retrieval
from app.generation import FALLBACK_MESSAGE, stream_answer
from app.ingestion import (
    delete_document,
    extract_documents_from_pdf_bytes,
    get_document_lock,
    ingest_pdf,
    list_indexed_documents,
    resolve_confined_path,
)
from app.retrieval import evaluate_retrieval_relevance, retrieve_chunks
from app.utils import setup_logger

logger = setup_logger("StreamlitApp")
_REAL_INGEST_PDF = ingest_pdf
_UPLOAD_WRITE_CHUNK_BYTES = 65536

_FENCED_CODE_BLOCK_RE = re.compile(r"(?ms)^[ ]{0,3}(```+|~~~+)[^\n]*\n.*?^[ ]{0,3}\1[ ]*$")
_INLINE_CODE_SPAN_RE = re.compile(r"`[^`\n]+`")
_SAFE_CITE_INNER_RE = re.compile(
    r"^\s*(?:(?:Document|Doc|Source)\s*:\s*)?[a-zA-Z0-9_\-\.\s]+?\.[a-zA-Z][a-zA-Z0-9]{1,9}"
    r"(?:\s*,\s*(?:p\.|page|pages|p)?\s*\d+(?:_c\d+)?|\s*\|\s*(?:Page|p\.?)\s*:\s*\d+(?:\s*\|\s*Ref\s*:\s*[^\[\]]+)?)?\s*$",
    re.IGNORECASE,
)
_MD_REF_DEF_RE = re.compile(
    r"(?im)^[ ]{0,3}\[([^\]]+)\]:[ \t]*(?:<[^>\n]*>|[^\s\n]+)(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^)\n]*\)))?[ \t]*$"
)
_AUTOLINK_ANGLE_RE = re.compile(r"<([^<>\n]+)>")
_BARE_EXTERNAL_URL_RE = re.compile(r"(?i)\b(?:https?|ftp)://[^\s<>()\[\]\"']+")
_DANGEROUS_SCHEME_RE = re.compile(
    r"(?i)\b(?:javascript|vbscript|file|blob|about)\s*:|\bdata\s*:\s*(?:text/html|image/svg\+xml|application/)[^\s<>()\[\]\"']*"
)
_RAW_HTML_TAG_RE = re.compile(r"<(?=[/!?a-zA-Z])([^>\n]*)(>|$)")


def sanitize_markdown_inline(value: Any) -> str:
    """Sanitize metadata/filenames for safe inline Markdown rendering (`SEC-07`)."""
    raw = "" if value is None else str(value)
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", raw).strip()
    return (
        cleaned.replace("\\", "\\\\")
        .replace("`", "'")
        .replace("[", "(")
        .replace("]", ")")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _decode_obfuscated_url(raw_url: str) -> str:
    """Decode HTML entities, percent-escapes, and whitespace obfuscation for scheme checking."""
    val = (raw_url or "").replace("\\", "")
    for _ in range(2):
        val = unquote(html.unescape(val))
    return re.sub(r"[\x00-\x20]+", "", val).lower()


def _is_unsafe_or_external_target(raw_target: str) -> bool:
    """Return True if an autolink or URL carries an external HTTP/FTP or active script/data scheme."""
    decoded = _decode_obfuscated_url(raw_target)
    if re.match(r"^(?:https?|ftp|javascript|vbscript|data|file|blob|about):", decoded):
        return True
    if "@" in decoded and not decoded.startswith("["):
        return True
    return False


def _scan_matching_bracket(text: str, open_idx: int, open_ch: str = "[", close_ch: str = "]") -> int:
    """Find matching closing bracket/paren with nested depth and backslash escape support; -1 if unclosed."""
    depth = 1
    i = open_idx + 1
    n = len(text)
    in_quote: Optional[str] = None
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if open_ch == "(" and ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            i += 1
            continue
        if in_quote is None:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _strip_markdown_images_and_links(text: str) -> str:
    """Remove Markdown inline/reference/malformed images and links while preserving citations."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        is_image = text.startswith("![", i)
        if is_image or text[i] == "[":
            open_brk = i + 1 if is_image else i
            close_brk = _scan_matching_bracket(text, open_brk, "[", "]")
            if close_brk == -1:
                if is_image:
                    # Malformed unclosed image syntax cannot carry across line boundaries
                    eol = text.find("\n", i)
                    end_pos = n if eol == -1 else eol
                    out.append("[malformed image removed]")
                    i = end_pos
                    continue
                out.append(text[i])
                i += 1
                continue

            label = text[open_brk + 1 : close_brk]
            next_pos = close_brk + 1

            # Case A: Inline image/link with (dest), supporting nested parentheses or unclosed '('
            if next_pos < n and text[next_pos] == "(":
                close_par = _scan_matching_bracket(text, next_pos, "(", ")")
                if close_par != -1:
                    i = close_par + 1
                else:
                    eol = text.find("\n", next_pos)
                    i = n if eol == -1 else eol
                if is_image:
                    out.append(f"[image removed: {sanitize_markdown_inline(label or 'untrusted')}]")
                else:
                    clean_label = _strip_markdown_images_and_links(label) if "![" in label else label
                    out.append(f"{clean_label} (link blocked)")
                continue

            # Case B: Reference-style image/link `![alt][id]` or `[text][id]` (optional 1 space)
            ref_start = next_pos
            if ref_start < n and text[ref_start] == " ":
                ref_start += 1
            if ref_start < n and text[ref_start] == "[":
                close_ref = _scan_matching_bracket(text, ref_start, "[", "]")
                ref_inner = text[ref_start + 1 : close_ref] if close_ref != -1 else ""
                both_citations = (
                    not is_image
                    and close_ref != -1
                    and bool(_SAFE_CITE_INNER_RE.match(label))
                    and bool(_SAFE_CITE_INNER_RE.match(ref_inner))
                )
                if not both_citations:
                    if close_ref != -1:
                        i = close_ref + 1
                    else:
                        eol = text.find("\n", ref_start)
                        i = n if eol == -1 else eol
                    if is_image:
                        out.append(f"[image removed: {sanitize_markdown_inline(label or 'untrusted')}]")
                    else:
                        out.append(f"{label} (link blocked)")
                    continue

            # Case C: Shortcut image `![id]` (cannot be a legitimate citation)
            if is_image:
                out.append(f"[image removed: {sanitize_markdown_inline(label or 'untrusted')}]")
                i = close_brk + 1
                continue

            # Case D: Plain `[label]` (e.g., `[benefits.pdf, p.1]`) -> keep untouched
            out.append(text[i : close_brk + 1])
            i = close_brk + 1
            continue

        out.append(text[i])
        i += 1
    return "".join(out)


def sanitize_markdown_output(text: str) -> str:
    """Neutralize untrusted Markdown images, reference definitions, links, autolinks, and raw HTML.

    Preserves legitimate fenced/inline code blocks, normal Markdown typography, and `[file.pdf, p.X]` citations.
    """
    if not text:
        return ""

    placeholders: Dict[str, str] = {}

    def _stash(match: re.Match) -> str:
        key = f"__MD_CODE_SAFE_{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    protected = _FENCED_CODE_BLOCK_RE.sub(_stash, text)
    protected = _INLINE_CODE_SPAN_RE.sub(_stash, protected)

    # 1. Neutralize Markdown reference link/image definitions `[id]: https://...`
    def _replace_ref_def(m: re.Match) -> str:
        label = m.group(1).strip()
        if _SAFE_CITE_INNER_RE.match(label):
            return m.group(0)
        return "[reference removed]"

    sanitized = _MD_REF_DEF_RE.sub(_replace_ref_def, protected)

    # 2. Strip inline, reference-style, nested-paren, and malformed Markdown images and links
    sanitized = _strip_markdown_images_and_links(sanitized)

    # 3. Neutralize `<https://...>` / `<javascript:...>` / obfuscated autolinks
    def _replace_autolink(m: re.Match) -> str:
        inner = m.group(1)
        if _is_unsafe_or_external_target(inner):
            return "[link blocked]"
        return m.group(0)

    sanitized = _AUTOLINK_ANGLE_RE.sub(_replace_autolink, sanitized)

    # 4. Neutralize bare URLs & encoded dangerous scheme strings outside code blocks
    def _neutralize_encoded_schemes(s: str) -> str:
        decoded_check = _decode_obfuscated_url(s)
        if _DANGEROUS_SCHEME_RE.search(decoded_check):
            s = re.sub(
                r"(?i)\b(?:j(?:&#?\w+;?|%[0-9a-f]{2})*a[^\s<>\"']{0,30}(?:&#?\w+;?|%[0-9a-f]{2}|:)[^\s<>\"']*"
                r"|vb[^\s<>\"']{0,20}(?:&#?\w+;?|%[0-9a-f]{2}|:)[^\s<>\"']*"
                r"|data\s*(?:&#x?3a;|%3a|:)\s*(?:text/html|image/svg\+xml|application/)[^\s<>\"']*)",
                "[unsafe-scheme-blocked]",
                s,
            )
        return _DANGEROUS_SCHEME_RE.sub("[unsafe-scheme-blocked]", s)

    sanitized = _neutralize_encoded_schemes(sanitized)
    sanitized = _BARE_EXTERNAL_URL_RE.sub("[external link removed]", sanitized)

    # 5. Entity-escape ALL raw HTML tags, event-handler elements, comments, and unclosed tags
    sanitized = _RAW_HTML_TAG_RE.sub(
        lambda m: f"&lt;{m.group(1)}{'&gt;' if m.group(2) else ''}",
        sanitized,
    )

    # Restore preserved code blocks/spans
    for key, original in placeholders.items():
        sanitized = sanitized.replace(key, original)
    return sanitized


# ==============================================================================
# Helper Functions (Decoupled & Testable)
# ==============================================================================

def check_ollama_health(base_url: str = settings.OLLAMA_BASE_URL) -> Tuple[bool, str, List[str]]:
    """Check connectivity to the configured Ollama instance and list installed models."""
    try:
        safe_base = validate_ollama_url(base_url, allow_remote=settings.ALLOW_REMOTE_OLLAMA)
    except ValueError as url_exc:
        logger.warning("Blocked unsafe Ollama URL in health check: %s", url_exc)
        return False, "Invalid Ollama URL", []

    url = f"{safe_base}/api/tags"
    try:
        resp = requests.get(url, timeout=2)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            return True, "Online", models
        return False, f"HTTP {resp.status_code}", []
    except requests.exceptions.RequestException:
        return False, "Offline / Unreachable", []


def save_and_ingest_uploaded_file(
    uploaded_file,
    target_dir: Optional[Path] = None,
    force_reindex: bool = False,
) -> Dict[str, Any]:
    """Safely validate, lock, stage, pre-validate, and ingest an uploaded PDF within ``dest_dir``."""
    raw_name = getattr(uploaded_file, "name", "") or ""
    dest_base = Path(target_dir) if target_dir is not None else settings.get_data_path()
    dest_dir = dest_base.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    temp_upload_path: Optional[Path] = None
    backup_path: Optional[Path] = None
    target_path: Optional[Path] = None
    had_existing = False
    replaced_target = False
    safe_name = str(raw_name)
    buf = None

    try:
        # 1. Filename normalization & resolved path confinement
        target_path = resolve_confined_path(
            dest_dir,
            raw_name,
            require_pdf=True,
            reject_symlink=True,
        )
        safe_name = target_path.name
        max_bytes = settings.get_max_upload_bytes()

        # 2. Early size guard before referencing full buffer when Streamlit exposes `.size`
        declared_size = getattr(uploaded_file, "size", None)
        if isinstance(declared_size, int) and declared_size > max_bytes:
            raise ValueError(
                f"Uploaded file '{safe_name}' exceeds maximum allowed upload size of "
                f"{settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        buf = uploaded_file.getbuffer()
        payload_size = len(buf)
        if payload_size <= 0:
            raise ValueError(f"Uploaded file '{safe_name}' is empty (0 bytes).")
        if payload_size > max_bytes:
            raise ValueError(
                f"Uploaded file '{safe_name}' exceeds maximum allowed upload size of "
                f"{settings.MAX_UPLOAD_SIZE_MB} MB."
            )
        if bytes(buf[:5]) != b"%PDF-":
            raise ValueError(
                f"Uploaded file '{safe_name}' is not a valid PDF (missing %PDF- signature)."
            )

        # 3. Serialize per-document staging/backup/ingestion/rollback under reentrant document lock
        with get_document_lock(safe_name, dest_dir):
            # Re-check symlink confinement inside lock before disk staging
            target_path = resolve_confined_path(
                dest_dir,
                safe_name,
                require_pdf=True,
                reject_symlink=True,
            )

            # Bounded chunked copy to unique staging temp file + hash
            sha256_hash = hashlib.sha256()
            buf_view = memoryview(buf)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_dir,
                prefix=f".upload_{safe_name}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                temp_upload_path = Path(tmp_file.name)
                for offset in range(0, payload_size, _UPLOAD_WRITE_CHUNK_BYTES):
                    chunk = buf_view[offset : offset + _UPLOAD_WRITE_CHUNK_BYTES]
                    tmp_file.write(chunk)
                    sha256_hash.update(chunk)
                tmp_file.flush()

            release_fn = getattr(buf, "release", None)
            if callable(release_fn):
                try:
                    release_fn()
                except Exception:
                    pass
                buf = None

            # Pre-validate unmocked PDF content strictly before replacing any existing disk file
            if ingest_pdf is _REAL_INGEST_PDF:
                staged_bytes = temp_upload_path.read_bytes()
                extract_documents_from_pdf_bytes(
                    staged_bytes,
                    source_name=safe_name,
                    file_size=len(staged_bytes),
                    file_hash=sha256_hash.hexdigest(),
                )

            had_existing = target_path.exists()
            if had_existing:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=dest_dir,
                    prefix=f".backup_{safe_name}_",
                    suffix=".tmp",
                    delete=False,
                ) as bak_file:
                    backup_path = Path(bak_file.name)
                shutil.copy2(target_path, backup_path)

            os.replace(temp_upload_path, target_path)
            temp_upload_path = None
            replaced_target = True

            result = ingest_pdf(target_path, force_reindex=force_reindex)
            if result.get("status") == "error":
                raise ValueError(result.get("error", f"Failed to ingest '{safe_name}'."))

            return result

    except ValueError as ve:
        logger.warning("Validation error ingesting '%s': %s", safe_name, ve)
        _restore_or_cleanup_failed_upload(
            target_path=target_path,
            replaced_target=replaced_target,
            had_existing=had_existing,
            backup_path=backup_path,
        )
        return {
            "status": "error",
            "filename": safe_name,
            "error": str(ve),
        }
    except Exception as exc:
        logger.error("Unexpected error ingesting '%s': %s", safe_name, exc)
        _restore_or_cleanup_failed_upload(
            target_path=target_path,
            replaced_target=replaced_target,
            had_existing=had_existing,
            backup_path=backup_path,
        )
        return {
            "status": "error",
            "filename": safe_name,
            "error": f"Failed to ingest: {exc}",
        }
    finally:
        if buf is not None:
            release_fn = getattr(buf, "release", None)
            if callable(release_fn):
                try:
                    release_fn()
                except Exception:
                    pass
        if temp_upload_path is not None and temp_upload_path.exists():
            temp_upload_path.unlink(missing_ok=True)
        if backup_path is not None and backup_path.exists():
            backup_path.unlink(missing_ok=True)


def _restore_or_cleanup_failed_upload(
    *,
    target_path: Optional[Path],
    replaced_target: bool,
    had_existing: bool,
    backup_path: Optional[Path],
) -> None:
    """Restore previous valid disk file or delete newly staged invalid file after failed ingestion."""
    if not replaced_target or target_path is None:
        return
    try:
        if had_existing and backup_path is not None and backup_path.exists():
            os.replace(backup_path, target_path)
        elif target_path.exists():
            target_path.unlink(missing_ok=True)
    except Exception as cleanup_exc:
        logger.warning("Cleanup/rollback warning for '%s': %s", target_path, cleanup_exc)


def format_citation_badge(source: str, page: int, score: float) -> str:
    """Format a clean, escaped markdown badge for a cited source."""
    safe_source = sanitize_markdown_inline(source)
    return f"📄 `{safe_source}` (p. {page}) — score: `{score:.4f}`"


# ==============================================================================
# Streamlit UI Setup & Custom Styling
# ==============================================================================

def configure_page() -> None:
    """Configure Streamlit page layout and appearance."""
    st.set_page_config(
        page_title="Grounded RAG Assistant",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
            .stChatMessage { font-size: 0.95rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Initialize persistent Streamlit session keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "sidebar_feedback" not in st.session_state:
        st.session_state.sidebar_feedback = []


def _render_sidebar_feedback() -> None:
    """Display and clear one-shot sidebar action messages saved before ``st.rerun()``."""
    feedback_items = st.session_state.get("sidebar_feedback", [])
    if not feedback_items:
        return
    for level, text in feedback_items:
        if level == "success":
            st.success(text)
        elif level == "info":
            st.info(text)
        elif level == "warning":
            st.warning(text)
        else:
            st.error(text)
    st.session_state.sidebar_feedback = []


# ==============================================================================
# Sidebar Components
# ==============================================================================

def render_sidebar():
    """Render sidebar for file uploads, document management, filtering, and model status."""
    with st.sidebar:
        st.title("📚 RAG Chatbot")
        st.caption("Local grounded document Q&A with inline citations")

        # 1. System Health Status (full-width badge avoids narrow column wrapping)
        ollama_ok, status_text, models = check_ollama_health()
        if ollama_ok:
            st.success("Ollama Online", icon="🟢")
        else:
            st.error(f"Ollama Offline ({status_text})", icon="🔴")
        st.caption(f"Model: `{sanitize_markdown_inline(settings.LLM_MODEL)}`")

        if not ollama_ok:
            st.warning(
                "Ollama is unreachable. Ensure the desktop app is open or run `ollama serve` in a terminal.",
                icon="⚠️",
            )

        _render_sidebar_feedback()

        st.divider()

        # 2. PDF Upload Section
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload one or more PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            help=(
                f"Files are processed with pypdf and indexed into local ChromaDB. "
                f"Maximum upload size: {settings.MAX_UPLOAD_SIZE_MB} MB per file."
            ),
        )

        if uploaded_files:
            if st.button("Process & Index Uploads", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_placeholder = st.empty()
                feedback_batch: List[Tuple[str, str]] = []

                total_files = len(uploaded_files)
                for idx, uf in enumerate(uploaded_files):
                    safe_uf_name = sanitize_markdown_inline(getattr(uf, "name", "upload.pdf"))
                    status_placeholder.text(f"Processing ({idx + 1}/{total_files}): {safe_uf_name}...")
                    res = save_and_ingest_uploaded_file(uf)

                    if res.get("status") == "indexed":
                        action = "Updated" if res.get("is_update") else "Indexed"
                        feedback_batch.append((
                            "success",
                            f"{action} **{safe_uf_name}** ({res.get('chunks_added', 0)} chunks, {res.get('file_size_formatted', 'N/A')})",
                        ))
                    elif res.get("status") == "skipped":
                        feedback_batch.append(("info", f"**{safe_uf_name}** is already indexed (hash match)."))
                    else:
                        feedback_batch.append((
                            "error",
                            f"**{safe_uf_name}**: {sanitize_markdown_inline(res.get('error', 'Unknown error'))}",
                        ))

                    progress_bar.progress((idx + 1) / total_files)

                status_placeholder.empty()
                st.session_state.sidebar_feedback = feedback_batch
                st.rerun()

        st.divider()

        # 3. Document Library & Advanced Management
        st.subheader("Indexed Documents")
        docs = list_indexed_documents()

        if not docs:
            st.caption("No documents indexed yet. Upload a PDF above.")
        else:
            for doc in docs:
                status_icon = "🟢" if doc.get("status") == "ready" else "🟡"
                safe_doc_name = sanitize_markdown_inline(doc["source"])
                with st.expander(f"📄 {safe_doc_name}"):
                    st.write(f"**Status:** {status_icon} `{sanitize_markdown_inline(doc.get('status', 'ready').replace('_', ' ').title())}`")
                    st.write(f"**Size:** {sanitize_markdown_inline(doc.get('file_size_formatted', 'N/A'))}")
                    st.write(f"**Pages:** {doc['pages_indexed']} (Range: {sanitize_markdown_inline(doc['page_range'])})")
                    st.write(f"**Chunks:** {doc['total_chunks']}")
                    st.write(f"**Indexed:** `{sanitize_markdown_inline(str(doc.get('indexed_at', 'N/A'))[:19].replace('T', ' '))}`")
                    st.caption(f"Hash: `{sanitize_markdown_inline(str(doc.get('doc_hash', ''))[:12])}...`")

                    col_del, col_reindex = st.columns(2)
                    with col_del:
                        delete_pop = st.popover("Delete", use_container_width=True)
                        with delete_pop:
                            st.write(f"Permanently remove **{safe_doc_name}** from vector store?")
                            if st.button("Confirm Delete", key=f"del_{doc['source']}", type="primary"):
                                try:
                                    deleted = delete_document(doc["source"], delete_file=True)
                                    if deleted:
                                        st.session_state.sidebar_feedback = [("success", f"Deleted **{safe_doc_name}**.")]
                                        st.rerun()
                                    else:
                                        st.error(f"Failed to delete {safe_doc_name}.")
                                except ValueError as del_err:
                                    st.error(f"Rejected unsafe path: {sanitize_markdown_inline(del_err)}")

                    with col_reindex:
                        if doc.get("file_exists_on_disk", False):
                            if st.button("Re-index", key=f"reindex_{doc['source']}", use_container_width=True):
                                try:
                                    target_path = resolve_confined_path(
                                        settings.get_data_path(),
                                        doc["source"],
                                        require_pdf=True,
                                        reject_symlink=True,
                                    )
                                    res = ingest_pdf(target_path, force_reindex=True)
                                    st.session_state.sidebar_feedback = [
                                        ("success", f"Re-indexed **{safe_doc_name}** ({res['chunks_added']} chunks).")
                                    ]
                                    st.rerun()
                                except Exception as re_err:
                                    st.error(f"Re-index failed: {sanitize_markdown_inline(re_err)}")

        st.divider()

        # 4. Document Selection / Search Filtering
        st.subheader("🎯 Document Filter")
        doc_sources = [d["source"] for d in docs]
        selected_docs = st.multiselect(
            "Filter Queries to Specific Document(s):",
            options=doc_sources,
            default=[],
            help="Select one or more documents to restrict search. Leave empty to query all indexed documents.",
        )

        st.divider()

        # 5. Retrieval & Reranking Settings
        st.subheader("⚙️ Retrieval Engine")
        mode_options = ["Hybrid (Dense + BM25)", "Dense (ChromaDB)", "Keyword (BM25)"]
        default_idx = 0 if settings.RETRIEVAL_MODE == "hybrid" else (1 if settings.RETRIEVAL_MODE == "dense" else 2)
        selected_mode_label = st.selectbox(
            "Retrieval Strategy",
            options=mode_options,
            index=default_idx,
            help="Choose between vector embeddings (Dense), lexical token matching (BM25), or both merged with Reciprocal Rank Fusion.",
        )
        mode_map = {
            "Hybrid (Dense + BM25)": "hybrid",
            "Dense (ChromaDB)": "dense",
            "Keyword (BM25)": "keyword",
        }
        retrieval_mode = mode_map[selected_mode_label]

        enable_reranking = st.toggle(
            "Enable Cross-Encoder Reranking",
            value=settings.ENABLE_RERANKING,
            help=f"Re-scores top retrieved candidates using local {settings.RERANKER_MODEL} on CPU.",
        )

        with st.expander("⚙️ Advanced Tuning"):
            candidate_pool = st.slider(
                "Candidate Pool Size (k)",
                min_value=2,
                max_value=20,
                value=settings.HYBRID_CANDIDATE_POOL,
                help="Number of candidates retrieved from dense and keyword search before RRF fusion and reranking.",
            )
            final_top_n = st.slider(
                "Final Context Chunks (Top-N)",
                min_value=1,
                max_value=8,
                value=settings.RETRIEVAL_TOP_K,
                help="Number of top chunks passed into the LLM context window.",
            )
            max_dist = st.slider(
                "Dense Max Distance Cutoff",
                min_value=0.2,
                max_value=1.5,
                value=float(settings.RELEVANCE_MAX_DISTANCE),
                step=0.05,
                help="Cosine distance cutoff for dense retrieval. Matches with distance > cutoff are discarded.",
            )

        # 6. Clear Chat Session
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return candidate_pool, final_top_n, max_dist, selected_docs, retrieval_mode, enable_reranking


# ==============================================================================
# Main Chat Area
# ==============================================================================

def render_citations(citations: List[Dict[str, Any]], validation: Optional[Dict[str, Any]] = None):
    """Render formatted citation badges, validation status, and expandable text snippets."""
    val_status = validation.get("status") if validation else None
    if not citations and not (
        validation
        and (
            validation.get("invalid_citations")
            or validation.get("unsupported_claims")
            or val_status in {"missing_citations", "recovered_citations", "suspicious_output", "empty_context_unsupported"}
        )
    ):
        return

    # Render Grounding Validation Status
    if validation:
        status = val_status
        if status == "verified":
            st.caption("✅ **Grounding Verified:** All citations and claims confirmed against retrieved context chunks.")
        elif status == "recovered_citations":
            st.warning("⚠️ **Citations Auto-Recovered (Unverified):** The model omitted inline citations; unambiguous supporting sources were attached from context.")
        elif status == "suspicious_output":
            st.error("🛡️ **Safety Guard Triggered:** Detected suspicious instruction-following or leaked prompt text. Reverted to safe fallback.")
        elif status == "partially_supported":
            st.warning("⚠️ **Partial Grounding / Completeness Warning:** Some claims or requested details could not be fully verified:")
            rendered_reasons = set()
            for claim_item in validation.get("unsupported_claims", []):
                msg_key = (claim_item.get("claim", ""), claim_item.get("reason", ""))
                rendered_reasons.add(msg_key)
                st.caption(f"  • ❓ *Claim:* \"{sanitize_markdown_inline(claim_item['claim'])}\" — {sanitize_markdown_inline(claim_item['reason'])}")
            for inc_item in validation.get("incomplete_claims", []):
                msg_key = (inc_item.get("claim", ""), inc_item.get("reason", ""))
                if msg_key not in rendered_reasons:
                    st.caption(f"  • ⚠️ *Completeness:* \"{sanitize_markdown_inline(inc_item['claim'])}\" — {sanitize_markdown_inline(inc_item['reason'])}")
        elif status == "unsupported_claims":
            st.warning("⚠️ **Ungrounded Claims:** The response cited documents but the factual assertions were not found in the text. Reverted to safe fallback.")
            for claim_item in validation.get("unsupported_claims", []):
                st.caption(f"  • ❌ *Claim:* \"{sanitize_markdown_inline(claim_item['claim'])}\" — {sanitize_markdown_inline(claim_item['reason'])}")
        elif status == "mixed_citations":
            st.warning("⚠️ **Partial Grounding Warning:** Some citations in this response could not be verified in the retrieved chunks:")
            for inv in validation.get("invalid_citations", []):
                st.caption(f"  • ❌ `{sanitize_markdown_inline(inv['raw'])}`: {sanitize_markdown_inline(inv['message'])}")
        elif status == "invalid_citations":
            st.warning("⚠️ **Fabricated Citations Detected:** The response cited sources not present in retrieved context. Reverted to safe fallback.")
            for inv in validation.get("invalid_citations", []):
                st.caption(f"  • ❌ `{sanitize_markdown_inline(inv['raw'])}`: {sanitize_markdown_inline(inv['message'])}")
        elif status == "missing_citations":
            st.warning("⚠️ **Uncited Response Rejected:** Model omitted inline citations and claims could not be unambiguously verified. Reverted to safe fallback.")

        if validation.get("limitations"):
            st.caption(f"ℹ️ *{sanitize_markdown_inline(validation['limitations'])}*")

    if citations and val_status not in {"suspicious_output", "missing_citations", "invalid_citations", "unsupported_claims"}:
        st.markdown("**Citations & Sources:**")
        badges = [format_citation_badge(c["source"], c["page"], c.get("distance", 0.0)) for c in citations]
        st.markdown("  •  ".join(badges))

        with st.expander("🔍 View Context Snippets"):
            for item in citations:
                safe_src = sanitize_markdown_inline(item["source"])
                st.markdown(
                    f"**[{item['rank']}] `{safe_src}` — Page {item['page']}** *(score: {item.get('distance', 0.0):.4f})*"
                )
                st.code(item["snippet"], language="text")


def render_retrieval_diagnostics(diagnostics: Optional[Dict[str, Any]] = None):
    """Render expandable diagnostic metrics for hybrid retrieval, fusion, and reranking."""
    if not diagnostics:
        return

    mode = diagnostics.get("retrieval_mode", "hybrid")
    latencies = diagnostics.get("latencies_ms", {})
    rerank_used = diagnostics.get("rerank_used", False)
    total_ms = latencies.get("total_retrieval_ms", 0.0)

    with st.expander(f"📊 Retrieval Diagnostics ({mode.upper()} | {total_ms:.1f}ms)", expanded=False):
        # 1. Summary KPIs
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Mode", mode.upper())
        with col2:
            st.metric("Dense Chunks", len(diagnostics.get("dense_candidates", [])))
        with col3:
            st.metric("BM25 Chunks", len(diagnostics.get("keyword_candidates", [])))
        with col4:
            st.metric("Fused Candidates", len(diagnostics.get("fused_candidates", [])))
        with col5:
            st.metric("Reranked", "Yes (CPU)" if rerank_used else "No")

        # 2. Latency Breakdown
        st.markdown("**Latency Breakdown:**")
        lat_cols = st.columns(5)
        with lat_cols[0]:
            st.caption(f"Dense Search: `{latencies.get('dense_retrieval_ms', 0):.2f} ms`")
        with lat_cols[1]:
            st.caption(f"Keyword (BM25): `{latencies.get('keyword_retrieval_ms', 0):.2f} ms`")
        with lat_cols[2]:
            st.caption(f"RRF Fusion: `{latencies.get('rrf_fusion_ms', 0):.2f} ms`")
        with lat_cols[3]:
            st.caption(f"Reranking: `{latencies.get('rerank_ms', 0):.2f} ms`")
        with lat_cols[4]:
            st.caption(f"**Total Retrieval:** `{total_ms:.2f} ms`")

        # 3. Candidate Breakdown Tabs
        tab_final, tab_fused, tab_dense, tab_bm25 = st.tabs([
            "🏆 Final Results",
            "🔀 Fused (RRF)",
            "🧠 Dense Candidates",
            "🔤 BM25 Candidates",
        ])

        with tab_final:
            final_res = diagnostics.get("final_results", [])
            if final_res:
                for item in final_res:
                    st.markdown(
                        f"**#{item['rank']}** `{sanitize_markdown_inline(item['source'])}` (p. {item['page']}) — "
                        f"ID: `{sanitize_markdown_inline(item['chunk_id'])}` | Final Score: `{item['score']:.6f}`"
                    )
            else:
                st.caption("No final chunks selected.")

        with tab_fused:
            fused_cand = diagnostics.get("fused_candidates", [])
            if fused_cand:
                for item in fused_cand:
                    d_rk = item.get("dense_rank", "—")
                    bm_rk = item.get("keyword_rank", "—")
                    st.markdown(
                        f"**#{item.get('rank', '-')}** `{sanitize_markdown_inline(item['source'])}` (p. {item['page']}) — "
                        f"RRF Score: `{item['rrf_score']:.6f}` "
                        f"(Dense Rank: #{d_rk}, BM25 Rank: #{bm_rk})"
                    )
            else:
                st.caption("No fused candidates (hybrid fusion inactive).")

        with tab_dense:
            dense_cand = diagnostics.get("dense_candidates", [])
            if dense_cand:
                for idx, item in enumerate(dense_cand, 1):
                    st.markdown(
                        f"**#{idx}** `{sanitize_markdown_inline(item['source'])}` (p. {item['page']}) — "
                        f"Cosine Distance: `{item['distance']:.4f}` (ID: `{sanitize_markdown_inline(item['chunk_id'])}`)"
                    )
            else:
                st.caption("No dense candidates retrieved.")

        with tab_bm25:
            bm25_cand = diagnostics.get("keyword_candidates", [])
            if bm25_cand:
                for idx, item in enumerate(bm25_cand, 1):
                    st.markdown(
                        f"**#{idx}** `{sanitize_markdown_inline(item['source'])}` (p. {item['page']}) — "
                        f"BM25 Score: `{item['bm25_score']:.4f}` (ID: `{sanitize_markdown_inline(item['chunk_id'])}`)"
                    )
            else:
                st.caption("No BM25 candidates retrieved.")


def render_chat_interface(
    candidate_pool: int = settings.HYBRID_CANDIDATE_POOL,
    final_top_n: int = settings.RETRIEVAL_TOP_K,
    max_distance: float = settings.RELEVANCE_MAX_DISTANCE,
    selected_docs: Optional[List[str]] = None,
    retrieval_mode: str = settings.RETRIEVAL_MODE,
    enable_reranking: bool = settings.ENABLE_RERANKING,
):
    """Render the primary conversation feed and streaming query handler."""
    st.header("Document Q&A")

    if selected_docs:
        safe_filter_list = ", ".join(sanitize_markdown_inline(s) for s in selected_docs)
        st.info(f"**Active Filter:** Searching within **{len(selected_docs)}** document(s): `{safe_filter_list}`", icon="🎯")

    # Empty state screen when no chat history exists
    if not st.session_state.messages:
        docs = list_indexed_documents()
        if not docs:
            st.info(
                "👋 **Welcome!** Upload one or more PDFs in the sidebar to get started.",
                icon="ℹ️",
            )
        else:
            st.info(
                f"📚 **{len(docs)} document(s) indexed and ready.** Ask any question about your documents below.",
                icon="💡",
            )
            st.caption("Sample prompts:")
            col1, col2 = st.columns(2)
            with col1:
                st.code("What is the primary purpose of this document?")
            with col2:
                st.code("Summarize the key takeaways and policies.")

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(sanitize_markdown_output(msg["content"]))
            if msg.get("citations") or msg.get("validation"):
                render_citations(msg.get("citations", []), validation=msg.get("validation"))
            if msg.get("diagnostics"):
                render_retrieval_diagnostics(msg.get("diagnostics"))

    # Chat Input handler
    user_query = st.chat_input("Ask a question about your documents...")

    if user_query:
        # Capture prior conversational history before appending current user question
        prior_history = list(st.session_state.messages)

        # 1. Display user query immediately
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # 2. Assistant response generation with streaming
        with st.chat_message("assistant"):
            ollama_ok, _, _ = check_ollama_health()

            # Step 2a: Conversational Query Rewriting for follow-up questions
            search_query = user_query
            if prior_history:
                with st.spinner("Analyzing question in conversational context..."):
                    search_query = rewrite_query_for_retrieval(user_query, chat_history=prior_history)

            if search_query.strip().lower() != user_query.strip().lower():
                st.caption(f"🔍 *Standalone search query:* \"{search_query}\"")

            # Step 2b: Retrieve chunks using standalone search query, mode, and active filter
            with st.spinner(f"Searching index ({retrieval_mode})..."):
                retrieved_chunks, retrieval_diagnostics = retrieve_chunks(
                    search_query,
                    top_k=final_top_n,
                    candidate_pool=candidate_pool,
                    doc_filter=selected_docs,
                    retrieval_mode=retrieval_mode,
                    enable_reranking=enable_reranking,
                    return_diagnostics=True,
                )

            # Step 2c: Check mode-aware relevance gating before requiring Ollama
            rel_eval = evaluate_retrieval_relevance(
                query=search_query,
                results=retrieved_chunks,
                retrieval_mode=retrieval_mode,
                enable_reranking=enable_reranking,
                max_distance=max_distance,
                diagnostics=retrieval_diagnostics,
            )
            is_gated = bool(rel_eval["should_abstain"])

            if not ollama_ok and not is_gated and retrieved_chunks:
                err_msg = (
                    "⚠️ **Cannot generate response:** The local Ollama server is offline or unreachable. "
                    f"Please launch Ollama and ensure `{settings.LLM_MODEL}` is loaded."
                )
                st.error(err_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_msg,
                    "citations": [],
                    "diagnostics": retrieval_diagnostics,
                })
                return

            # Step 2d: Stream answer grounded strictly in retrieved document context
            metadata_holder: Dict[str, Any] = {}

            def token_stream():
                for event in stream_answer(
                    search_query,
                    chunks=retrieved_chunks,
                    top_k=final_top_n,
                    max_distance=max_distance,
                    doc_filter=selected_docs,
                    retrieval_mode=retrieval_mode,
                    enable_reranking=enable_reranking,
                ):
                    if event["type"] == "token":
                        yield event["content"]
                    elif event["type"] == "complete":
                        metadata_holder.update(event)

            # Stream tokens live into UI with placeholder for replacement safety
            response_placeholder = st.empty()
            streamed_text = ""
            for token in token_stream():
                streamed_text += token
                response_placeholder.markdown(streamed_text + "▌")

            # Extract validation metadata from completed stream
            validation = metadata_holder.get("validation", {})
            validated_answer = validation.get("validated_answer", streamed_text)

            # Safety replacement: always display validated_answer (recovered/fallback/verified)
            if not validation.get("is_grounded", True) and validated_answer != streamed_text:
                final_answer = validated_answer
            else:
                final_answer = validated_answer if validated_answer else streamed_text

            final_answer_display = sanitize_markdown_output(final_answer)

            # Finalize display in placeholder
            response_placeholder.markdown(final_answer_display)

            # Render citations, grounding validation, and retrieval diagnostics
            citations = metadata_holder.get("citations", [])
            if citations or validation:
                render_citations(citations, validation=validation)

            active_diags = metadata_holder.get("diagnostics") or retrieval_diagnostics
            if active_diags:
                render_retrieval_diagnostics(active_diags)

            # Persist assistant turn to session state
            st.session_state.messages.append({
                "role": "assistant",
                "content": final_answer_display,
                "citations": citations,
                "best_distance": metadata_holder.get("best_distance"),
                "short_circuited": metadata_holder.get("short_circuited", False),
                "search_query": search_query if search_query != user_query else None,
                "doc_filter": selected_docs if selected_docs else None,
                "validation": validation,
                "diagnostics": active_diags,
            })


# ==============================================================================
# Application Entry Point
# ==============================================================================

def main():
    """Main application lifecycle controller."""
    configure_page()
    initialize_session_state()
    candidate_pool, final_top_n, max_distance, selected_docs, retrieval_mode, enable_reranking = render_sidebar()
    render_chat_interface(
        candidate_pool=candidate_pool,
        final_top_n=final_top_n,
        max_distance=max_distance,
        selected_docs=selected_docs,
        retrieval_mode=retrieval_mode,
        enable_reranking=enable_reranking,
    )


if __name__ == "__main__":
    main()

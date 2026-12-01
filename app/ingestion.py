"""Document ingestion pipeline for the RAG Chatbot.

Handles PDF loading via pypdf, text sanitization, recursive chunking
with overlap, metadata tracking (source, 1-based page, chunk_id, file hash,
file size, indexing timestamp), deduplication, lazy embedding loading, and
persistent vector storage in ChromaDB.
"""

from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import threading
from typing import Any, Dict, List, Optional, Tuple
import pypdf
from pypdf.errors import DependencyError as PypdfDependencyError
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from app.config import settings
from app.utils import clean_text, setup_logger
from app.version_registry import VersionStatus, get_commit_registry
from app.bm25 import invalidate_bm25_cache

logger = setup_logger("Ingestion")

# Module-level cached embedding model instance & thread locks
_CACHED_EMBEDDINGS = None
_EMBEDDINGS_LOCK = threading.Lock()
_DOC_LOCKS_GUARD = threading.Lock()
_DOC_LOCKS: Dict[Tuple[str, str], threading.RLock] = {}

_PDF_MAGIC_HEADER = b"%PDF-"
_WIN_RESERVED_DEVICE_RE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$", re.IGNORECASE)


def get_document_lock(source_name: str, base_dir: Optional[Path] = None) -> threading.RLock:
    """Return a reentrant lock serializing operations for a specific document in a directory."""
    resolved_base = str((Path(base_dir) if base_dir is not None else settings.get_data_path()).resolve()).lower()
    norm_name = str(source_name).strip().lower()
    key = (resolved_base, norm_name)
    with _DOC_LOCKS_GUARD:
        lock = _DOC_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DOC_LOCKS[key] = lock
        return lock


def validate_safe_filename(raw_name: str, *, require_pdf: bool = True) -> str:
    """Validate and normalize a document filename to a strict single basename.

    Rejects empty names, control/null characters, drive letters, path separators,
    and traversal sequences before returning the normalized filename.
    """
    if not isinstance(raw_name, str):
        raise ValueError("Document filename must be a string.")
    if any(ord(ch) < 32 for ch in raw_name):
        raise ValueError("Document filename contains invalid control characters.")

    cleaned = raw_name.strip()
    if not cleaned:
        raise ValueError("Document filename cannot be empty.")

    if "/" in cleaned or "\\" in cleaned or ":" in cleaned:
        raise ValueError(
            f"Unsafe document filename '{raw_name}': directory separators and drive prefixes are not permitted."
        )
    if cleaned in {".", ".."} or cleaned.startswith("..") or cleaned.startswith(".") or cleaned.endswith("."):
        raise ValueError(f"Unsafe document filename '{raw_name}': traversal or hidden filenames are not permitted.")

    if PurePosixPath(cleaned).name != cleaned or PureWindowsPath(cleaned).name != cleaned:
        raise ValueError(f"Unsafe document filename '{raw_name}': invalid basename.")

    first_stem = cleaned.split(".", 1)[0].rstrip(". ").strip()
    full_stem = Path(cleaned).stem.rstrip(". ").strip()
    if (
        _WIN_RESERVED_DEVICE_RE.match(cleaned)
        or _WIN_RESERVED_DEVICE_RE.match(first_stem)
        or _WIN_RESERVED_DEVICE_RE.match(full_stem)
    ):
        raise ValueError(
            f"Unsafe document filename '{raw_name}': Windows reserved device names are not permitted."
        )

    if require_pdf:
        parsed = Path(cleaned)
        if parsed.suffix.lower() != ".pdf" or not parsed.stem or parsed.stem.strip(". ") == "":
            raise ValueError(f"Invalid filename '{cleaned}': only non-empty .pdf files are permitted.")

    return cleaned


def resolve_confined_path(
    base_dir: Path,
    filename: str,
    *,
    require_pdf: bool = True,
    reject_symlink: bool = True,
) -> Path:
    """Resolve a validated filename strictly inside ``base_dir``.

    Verifies single-component filename safety, rejects symlinks inside the
    confined directory when requested, and checks resolved containment.
    """
    resolved_base = Path(base_dir).resolve()
    safe_name = validate_safe_filename(filename, require_pdf=require_pdf)

    raw_candidate = Path(base_dir) / safe_name
    resolved_candidate = resolved_base / safe_name
    if reject_symlink and (raw_candidate.is_symlink() or resolved_candidate.is_symlink()):
        raise ValueError(f"Symbolic link paths are not permitted for document '{safe_name}'.")

    resolved_target = resolved_candidate.resolve()
    if not resolved_target.is_relative_to(resolved_base) or resolved_target.parent != resolved_base:
        raise ValueError(f"Document path '{filename}' escapes the configured data directory.")

    return resolved_target


def read_pdf_bytes_safely(pdf_path: Path) -> Tuple[bytes, int, str, Path]:
    """Read, validate, and hash a regular PDF from a single file descriptor to minimize TOCTOU."""
    raw_path = Path(pdf_path)
    if raw_path.is_symlink():
        raise ValueError(f"Symbolic link PDFs are not permitted: '{raw_path.name}'.")
    if not raw_path.exists():
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    resolved_path = raw_path.resolve()
    if not resolved_path.is_file():
        raise ValueError(f"PDF path '{resolved_path.name}' is not a regular file.")
    if resolved_path.suffix.lower() != ".pdf":
        raise ValueError(f"File '{resolved_path.name}' is not a PDF.")

    max_bytes = settings.get_max_upload_bytes()
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        try:
            fd = os.open(resolved_path, flags)
        except OSError as os_exc:
            if raw_path.is_symlink():
                raise ValueError(f"Symbolic link PDFs are not permitted: '{raw_path.name}'.") from os_exc
            raise ValueError(f"Unable to open PDF '{resolved_path.name}': {os_exc}") from os_exc

        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"PDF path '{resolved_path.name}' is not a regular file.")
        if st.st_size <= 0:
            raise ValueError(f"PDF file '{resolved_path.name}' is empty (0 bytes).")
        if st.st_size > max_bytes:
            raise ValueError(
                f"PDF file '{resolved_path.name}' ({format_file_size(st.st_size)}) exceeds the maximum "
                f"allowed limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        with os.fdopen(fd, "rb") as stream:
            fd = -1
            pdf_bytes = stream.read(max_bytes + 1)
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass

    if raw_path.is_symlink():
        raise ValueError(f"Symbolic link PDFs are not permitted: '{raw_path.name}'.")

    actual_size = len(pdf_bytes)
    if actual_size <= 0:
        raise ValueError(f"PDF file '{resolved_path.name}' is empty (0 bytes).")
    if actual_size > max_bytes:
        raise ValueError(
            f"PDF file '{resolved_path.name}' ({format_file_size(actual_size)}) exceeds the maximum "
            f"allowed limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )
    if pdf_bytes[: len(_PDF_MAGIC_HEADER)] != _PDF_MAGIC_HEADER:
        raise ValueError(
            f"File '{resolved_path.name}' is not a valid PDF (invalid %PDF- file header)."
        )

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    return pdf_bytes, actual_size, file_hash, resolved_path


def validate_pdf_header_and_size(pdf_path: Path) -> int:
    """Verify PDF extension, regular file status, byte size bounds, and %PDF- signature."""
    _, file_size, _, _ = read_pdf_bytes_safely(pdf_path)
    return file_size


def format_file_size(size_bytes: Optional[int]) -> str:
    """Format file size in bytes to a human-readable string (B, KB, MB)."""
    if size_bytes is None or size_bytes < 0:
        return "N/A"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"


def get_embedding_model():
    """Instantiate and return the configured embedding model lazily and thread-safely.

    Sets HF_HUB_OFFLINE if HF_OFFLINE is True before loading models,
    preventing network certificate retries.
    Prefers langchain-huggingface with fallback to langchain-community.
    """
    global _CACHED_EMBEDDINGS
    with _EMBEDDINGS_LOCK:
        if _CACHED_EMBEDDINGS is not None:
            return _CACHED_EMBEDDINGS

        # Apply offline environment variables prior to importing/loading HF packages
        if settings.HF_OFFLINE:
            logger.info("HF_OFFLINE is True: Setting HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        if settings.EMBEDDING_PROVIDER == "huggingface":
            logger.info(
                "Loading HuggingFace embeddings: '%s' on device '%s' (HF_OFFLINE=%s)",
                settings.EMBEDDING_MODEL,
                settings.EMBEDDING_DEVICE,
                settings.HF_OFFLINE,
            )
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings

            _CACHED_EMBEDDINGS = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={"device": settings.EMBEDDING_DEVICE},
                encode_kwargs={"normalize_embeddings": True},
            )
            return _CACHED_EMBEDDINGS

        elif settings.EMBEDDING_PROVIDER == "ollama":
            logger.info(
                "Using Ollama embeddings: '%s' via %s",
                settings.EMBEDDING_MODEL,
                settings.OLLAMA_BASE_URL,
            )
            from langchain_ollama import OllamaEmbeddings

            _CACHED_EMBEDDINGS = OllamaEmbeddings(
                model=settings.EMBEDDING_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
            )
            return _CACHED_EMBEDDINGS
        else:
            raise ValueError(f"Unsupported EMBEDDING_PROVIDER: '{settings.EMBEDDING_PROVIDER}'")


def get_vector_store(require_embeddings: bool = True) -> Chroma:
    """Initialize or load the persistent ChromaDB vector store.

    Args:
        require_embeddings: If False, initializes Chroma without loading
            the embedding model (ideal for fast metadata lookups, listing,
            or deletion).
    """
    chroma_dir = settings.get_chroma_path()
    embedding_fn = get_embedding_model() if require_embeddings else None

    return Chroma(
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_function=embedding_fn,
        persist_directory=str(chroma_dir),
    )


def extract_documents_from_pdf_bytes(
    pdf_bytes: bytes,
    *,
    source_name: str,
    file_size: int,
    file_hash: str,
) -> List[Document]:
    """Parse validated PDF bytes in memory using pypdf without re-opening the disk file.

    Omits absolute host filesystem paths from persisted metadata (`SEC-07`).
    """
    indexed_at = datetime.now(timezone.utc).isoformat()
    documents: List[Document] = []
    total_text_length = 0
    total_pages = 0

    try:
        with io.BytesIO(pdf_bytes) as stream:
            try:
                reader = pypdf.PdfReader(stream, strict=False)
            except PypdfDependencyError as exc:
                raise ValueError(
                    f"Document '{source_name}' is encrypted or password-protected and cannot be ingested."
                ) from exc

            if getattr(reader, "is_encrypted", False):
                raise ValueError(
                    f"Document '{source_name}' is encrypted or password-protected and cannot be ingested."
                )

            total_pages = len(reader.pages)
            if total_pages <= 0:
                raise ValueError(f"Document '{source_name}' contains no pages.")
            if total_pages > settings.MAX_PDF_PAGES:
                raise ValueError(
                    f"Document '{source_name}' has {total_pages} pages, exceeding the maximum allowed limit of {settings.MAX_PDF_PAGES} pages."
                )

            for page_idx, page in enumerate(reader.pages):
                raw_text = page.extract_text() or ""
                sanitized = clean_text(raw_text)

                if not sanitized:
                    logger.debug("Page %d of '%s' yielded no extractable text.", page_idx + 1, source_name)
                    continue

                total_text_length += len(sanitized)
                doc_obj = Document(
                    page_content=sanitized,
                    metadata={
                        "source": source_name,
                        "page": page_idx + 1,  # 1-based human-readable page number
                        "total_pages": total_pages,
                        "doc_hash": file_hash,
                        "file_size": file_size,
                        "indexed_at": indexed_at,
                    },
                )
                documents.append(doc_obj)
    except ValueError:
        raise
    except Exception as exc:
        logger.error("Failed to read PDF '%s': %s", source_name, exc)
        raise ValueError(f"Corrupted or unreadable PDF '{source_name}': {exc}") from exc

    if total_text_length == 0 or not documents:
        raise ValueError(
            f"Document '{source_name}' contains no readable text. "
            "It may be an image-only, scanned PDF, or corrupted file."
        )

    logger.info(
        "Extracted %d non-empty page(s) from '%s' (%d total pages, %s).",
        len(documents),
        source_name,
        total_pages,
        format_file_size(file_size),
    )
    return documents


def load_pdf(pdf_path: Path) -> List[Document]:
    """Extract text from a PDF file safely from one opened handle using pypdf."""
    pdf_bytes, file_size, file_hash, resolved_pdf = read_pdf_bytes_safely(pdf_path)
    return extract_documents_from_pdf_bytes(
        pdf_bytes,
        source_name=resolved_pdf.name,
        file_size=file_size,
        file_hash=file_hash,
    )


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks with persistent metadata.

    Chunk indices are generated independently per page (p1_c0, p1_c1, p2_c0...)
    to maintain deterministic, predictable citations across document updates.

    Args:
        documents: List of Document objects (typically one per page).

    Returns:
        List of chunked Document objects with unique chunk_id identifiers.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Track chunk index per page independently
    page_chunk_counters: Dict[int, int] = {}
    for chunk in chunks:
        page_num = chunk.metadata.get("page", 1)
        source = chunk.metadata.get("source", "doc")
        chunk_idx = page_chunk_counters.get(page_num, 0)
        page_chunk_counters[page_num] = chunk_idx + 1

        chunk_id = f"{source}_p{page_num}_c{chunk_idx}"
        chunk.metadata["chunk_id"] = chunk_id

    logger.info("Created %d chunk(s) across %d page(s).", len(chunks), len(documents))
    return chunks


def is_document_indexed(file_hash: str, vector_store: Optional[Chroma] = None) -> bool:
    """Check if any chunks matching this file hash are already stored in ChromaDB.

    Uses vector store without loading the embedding model.
    """
    vs = vector_store or get_vector_store(require_embeddings=False)
    try:
        existing = vs.get(where={"doc_hash": file_hash}, limit=1)
        return bool(existing and existing.get("ids"))
    except Exception as exc:
        logger.warning("Could not verify indexing status for hash %s: %s", file_hash, exc)
        return False


def reconcile_document_versions(
    source_filename: Optional[str] = None,
    vector_store: Optional[Chroma] = None,
) -> int:
    """Reconcile document versions with commit safety and crash recovery.

    Ensures that:
    - The last known COMMITTED version is preserved.
    - INCOMPLETE or uncommitted STAGING versions are safely purged.
    - Incomplete versions are NEVER automatically promoted to active.
    - If no committed version exists, the document is flagged as requiring recovery ('needs_recovery').
    - Unrelated documents remain completely untouched.
    - Safe and idempotent to run repeatedly.

    Args:
        source_filename: Specific document filename to reconcile, or None to check all documents.
        vector_store: Optional active Chroma vector store instance.

    Returns:
        Number of obsolete or uncommitted staging chunks purged.
    """
    vs = vector_store or get_vector_store(require_embeddings=False)
    registry = get_commit_registry(vs)
    where_filter = {"source": source_filename} if source_filename else None

    try:
        if where_filter:
            records = vs.get(where=where_filter, include=["metadatas"])
        else:
            records = vs.get(include=["metadatas"])

        ids = records.get("ids", []) or []
        metadatas = records.get("metadatas", []) or []

        # Group chunk IDs and metadatas by source
        by_source: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for cid, meta in zip(ids, metadatas):
            if not meta:
                continue
            src = meta.get("source", "Unknown")
            if src not in by_source:
                by_source[src] = []
            by_source[src].append((cid, meta))

        # Check all sources present in vector store or registry
        all_sources = set(by_source.keys())
        if source_filename:
            all_sources.add(source_filename)
        else:
            all_sources.update(registry.list_all_commits().keys())

        total_purged = 0

        for src in sorted(all_sources):
            chunk_items = by_source.get(src, [])
            committed_info = registry.get_committed_version(src)

            # Case 1: An explicit COMMITTED version exists in the registry
            if committed_info:
                active_version = committed_info.get("doc_version") or "legacy"

                obsolete_or_staged_ids = []
                for cid, meta in chunk_items:
                    c_version = meta.get("doc_version") or "legacy"
                    # If chunk does not match active committed version, it is either
                    # an uncommitted staging chunk from a crash or an obsolete old chunk
                    if c_version != active_version:
                        obsolete_or_staged_ids.append(cid)

                if obsolete_or_staged_ids:
                    logger.info(
                        "Reconciliation for '%s': preserving committed version '%s', "
                        "purging %d obsolete/staging chunk(s)...",
                        src,
                        active_version,
                        len(obsolete_or_staged_ids),
                    )
                    try:
                        vs.delete(ids=obsolete_or_staged_ids)
                        total_purged += len(obsolete_or_staged_ids)
                    except Exception as del_exc:
                        logger.error("Failed to purge chunks during reconciliation for '%s': %s", src, del_exc)

                # Clear any lingering in-flight staging marker
                registry.clear_staging(src)
                continue

            # Case 2: NO committed version exists in registry, but chunks exist in database
            if chunk_items:
                staging_chunks = [
                    (cid, meta) for cid, meta in chunk_items
                    if meta.get("version_status") == VersionStatus.STAGING
                ]
                non_staging_chunks = [
                    (cid, meta) for cid, meta in chunk_items
                    if meta.get("version_status") != VersionStatus.STAGING
                ]

                # Scenario 2A: All chunks are staging (e.g. initial upload crashed before commit)
                if staging_chunks and not non_staging_chunks:
                    purge_ids = [cid for cid, _ in staging_chunks]
                    logger.warning(
                        "Reconciliation for '%s': no committed version exists and all chunks are uncommitted staging. "
                        "Purging %d chunk(s) and marking as needs_recovery.",
                        src,
                        len(purge_ids),
                    )
                    try:
                        vs.delete(ids=purge_ids)
                        total_purged += len(purge_ids)
                    except Exception as del_exc:
                        logger.error("Failed to purge uncommitted staging chunks for '%s': %s", src, del_exc)

                    registry.mark_recovery_needed(
                        src,
                        "Initial upload interrupted before commit; re-indexing required.",
                    )
                    continue

                # Scenario 2B: Both non-staging and staging chunks exist (crashed replacement before commit)
                if staging_chunks and non_staging_chunks:
                    purge_ids = [cid for cid, _ in staging_chunks]
                    logger.info(
                        "Reconciliation for '%s': purging %d uncommitted staging chunk(s) and preserving "
                        "prior valid chunks...",
                        src,
                        len(purge_ids),
                    )
                    try:
                        vs.delete(ids=purge_ids)
                        total_purged += len(purge_ids)
                    except Exception as del_exc:
                        logger.error("Failed to purge uncommitted staging chunks for '%s': %s", src, del_exc)

                    # Register the preserved non-staging version as committed
                    first_meta = non_staging_chunks[0][1]
                    baseline_version = first_meta.get("doc_version") or "legacy"
                    baseline_hash = first_meta.get("doc_hash") or "unknown"
                    registry.commit_version(
                        source=src,
                        doc_version=baseline_version,
                        doc_hash=baseline_hash,
                        chunk_count=len(non_staging_chunks),
                        storage_ids=[cid for cid, _ in non_staging_chunks],
                        file_size=first_meta.get("file_size"),
                        indexed_at=first_meta.get("indexed_at"),
                    )
                    continue

                # Scenario 2C: Only non-staging chunks exist (legacy multi-version or single version)
                by_version: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
                for cid, meta in chunk_items:
                    v_key = meta.get("doc_version") or meta.get("doc_hash") or meta.get("indexed_at") or "legacy"
                    if v_key not in by_version:
                        by_version[v_key] = []
                    by_version[v_key].append((cid, meta))

                if len(by_version) == 1:
                    first_meta = chunk_items[0][1]
                    baseline_version = first_meta.get("doc_version") or "legacy"
                    baseline_hash = first_meta.get("doc_hash") or "unknown"
                    registry.commit_version(
                        source=src,
                        doc_version=baseline_version,
                        doc_hash=baseline_hash,
                        chunk_count=len(chunk_items),
                        storage_ids=[cid for cid, _ in chunk_items],
                        file_size=first_meta.get("file_size"),
                        indexed_at=first_meta.get("indexed_at"),
                    )
                else:
                    def legacy_sort_key(item):
                        chunks_list = item[1]
                        meta0 = chunks_list[0][1]
                        return (meta0.get("indexed_at") or "", meta0.get("doc_version") or "", item[0])

                    sorted_versions = sorted(by_version.items(), key=legacy_sort_key)
                    newest_key, newest_chunks = sorted_versions[-1]

                    obsolete_ids = []
                    for v_k, v_chunks in sorted_versions[:-1]:
                        obsolete_ids.extend([cid for cid, _ in v_chunks])

                    if obsolete_ids:
                        try:
                            vs.delete(ids=obsolete_ids)
                            total_purged += len(obsolete_ids)
                        except Exception as del_exc:
                            logger.error("Failed to purge legacy chunks for '%s': %s", src, del_exc)

                    first_meta = newest_chunks[0][1]
                    registry.commit_version(
                        source=src,
                        doc_version=first_meta.get("doc_version") or "legacy",
                        doc_hash=first_meta.get("doc_hash") or "unknown",
                        chunk_count=len(newest_chunks),
                        storage_ids=[cid for cid, _ in newest_chunks],
                        file_size=first_meta.get("file_size"),
                        indexed_at=first_meta.get("indexed_at"),
                    )

        if total_purged > 0:
            invalidate_bm25_cache()
        return total_purged
    except Exception as exc:
        logger.error("Error during version reconciliation: %s", exc)
        return 0


def _inspect_confined_disk_file(
    data_dir: Path,
    source_name: str,
) -> Tuple[bool, Optional[Path], Optional[str]]:
    """Safely check whether a document file exists inside ``data_dir`` without escaping confinement."""
    try:
        confined = resolve_confined_path(
            data_dir,
            source_name,
            require_pdf=False,
            reject_symlink=True,
        )
    except ValueError as exc:
        return False, None, str(exc)

    if confined.exists() and confined.is_file():
        return True, confined, None
    return False, None, None


def delete_document(
    source_filename: str,
    delete_file: bool = False,
    vector_store: Optional[Chroma] = None,
) -> bool:
    """Delete all indexed chunks for a given confined source filename.

    Args:
        source_filename: Safe document filename (e.g. 'document.pdf') to delete.
        delete_file: If True, also removes the associated file inside the data directory if present.
        vector_store: Optional active Chroma vector store instance.

    Returns:
        True if deleted or none found, False on database error.

    Raises:
        ValueError: If ``source_filename`` attempts path traversal, uses an unsafe/absolute path,
            or points to a symbolic link.
    """
    data_dir = settings.get_data_path()
    try:
        confined_disk_path = resolve_confined_path(
            data_dir,
            source_filename,
            require_pdf=False,
            reject_symlink=True,
        )
        safe_source = confined_disk_path.name
    except ValueError as path_exc:
        logger.error("Rejected unsafe document path in delete_document('%s'): %s", source_filename, path_exc)
        raise

    vs = vector_store or get_vector_store(require_embeddings=False)
    registry = get_commit_registry(vs)
    with get_document_lock(safe_source, data_dir):
        try:
            existing = vs.get(where={"source": safe_source})
            ids_to_delete = existing.get("ids", [])
            if ids_to_delete:
                vs.delete(ids=ids_to_delete)
                logger.info("Deleted %d chunk(s) for document '%s'.", len(ids_to_delete), safe_source)
            else:
                logger.info("No chunks found in database for document '%s'.", safe_source)

            # Remove from commit registry
            registry.remove_document(safe_source)
            invalidate_bm25_cache()

            if delete_file:
                try:
                    # Re-verify confinement and non-symlink regular file right before unlink (TOCTOU guard)
                    reverified = resolve_confined_path(
                        data_dir,
                        safe_source,
                        require_pdf=False,
                        reject_symlink=True,
                    )
                    if reverified.exists():
                        st_lstat = reverified.lstat()
                        if stat.S_ISLNK(st_lstat.st_mode) or not stat.S_ISREG(st_lstat.st_mode):
                            raise ValueError(
                                f"Refusing unsafe unlink of non-regular or symbolic link path '{safe_source}'."
                            )
                        reverified.unlink()
                        logger.info("Deleted associated file on disk: %s", reverified)
                    else:
                        logger.info(
                            "Associated disk file '%s' is missing inside data directory; database cleanup completed.",
                            safe_source,
                        )
                except ValueError:
                    raise
                except Exception as file_exc:
                    logger.warning("Failed to delete file on disk '%s': %s", safe_source, file_exc)

            return True
        except ValueError:
            raise
        except Exception as exc:
            logger.error("Failed to delete document '%s': %s", safe_source, exc)
            return False


def list_indexed_documents(vector_store: Optional[Chroma] = None) -> List[Dict[str, Any]]:
    """List summary details of all unique documents currently stored in ChromaDB.

    Retrieves metadata without loading the embedding model and audits disk presence.
    Automatically self-heals by reconciling orphaned versions if an interrupted
    re-indexing process left multiple versions. Reports uncommitted crashed documents
    as 'needs_recovery'.

    Returns:
        List of document dictionaries containing:
            - source (str): Document filename.
            - total_chunks (int): Number of indexed chunks in the active version.
            - pages_indexed (int): Number of distinct indexed pages.
            - page_range (str): E.g. '1 - 3'.
            - doc_hash (str): Full SHA256 file hash.
            - doc_version (str): Staged version tag.
            - file_size (int or None): File size in bytes.
            - file_size_formatted (str): Formatted size string (e.g. '120.4 KB').
            - indexed_at (str): ISO timestamp of indexing.
            - file_exists_on_disk (bool): Whether the PDF is present in data directory.
            - status (str): 'ready' if present on disk, 'missing_on_disk', or 'needs_recovery'.
    """
    vs = vector_store or get_vector_store(require_embeddings=False)
    registry = get_commit_registry(vs)
    try:
        # 1. Attempt self-healing version reconciliation if obsolete or staging chunks exist
        try:
            reconcile_document_versions(vector_store=vs)
        except Exception as recon_exc:
            logger.debug("Automatic version reconciliation in list_indexed_documents: %s", recon_exc)

        records = vs.get(include=["metadatas"])
        metadatas = records.get("metadatas", []) or []

        # Group by source and version_key to guarantee active version selection
        by_source_version: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for meta in metadatas:
            if not meta:
                continue
            src = meta.get("source", "Unknown")
            v_key = meta.get("doc_version") or meta.get("doc_hash") or meta.get("indexed_at") or "v0"
            if src not in by_source_version:
                by_source_version[src] = {}
            if v_key not in by_source_version[src]:
                by_source_version[src][v_key] = {
                    "source": src,
                    "pages": set(),
                    "total_chunks": 0,
                    "doc_hash": meta.get("doc_hash", ""),
                    "doc_version": meta.get("doc_version", ""),
                    "file_size": meta.get("file_size"),
                    "indexed_at": meta.get("indexed_at"),
                }
            v_data = by_source_version[src][v_key]
            v_data["total_chunks"] += 1
            if "page" in meta:
                v_data["pages"].add(meta["page"])
            if not v_data["doc_hash"] and meta.get("doc_hash"):
                v_data["doc_hash"] = meta.get("doc_hash")
            if v_data["file_size"] is None and meta.get("file_size") is not None:
                v_data["file_size"] = meta.get("file_size")
            if not v_data["indexed_at"] and meta.get("indexed_at"):
                v_data["indexed_at"] = meta.get("indexed_at")

        summary: List[Dict[str, Any]] = []
        data_dir = settings.get_data_path()
        seen_sources = set()

        for src, versions in sorted(by_source_version.items()):
            seen_sources.add(src)
            committed_info = registry.get_committed_version(src)
            if committed_info and committed_info.get("doc_version") in versions:
                data = versions[committed_info["doc_version"]]
            else:
                def sort_v(item):
                    v = item[1]
                    return (v["indexed_at"] or "", v["doc_version"] or "", item[0])

                sorted_v = sorted(versions.items(), key=sort_v)
                _, data = sorted_v[-1]

            file_exists, disk_file, path_error = _inspect_confined_disk_file(data_dir, src)
            if path_error:
                logger.warning("Invalid or unconfined document path '%s' in index: %s", src, path_error)

            file_size = data["file_size"]
            if file_size is None and file_exists and disk_file is not None:
                try:
                    file_size = disk_file.stat().st_size
                except Exception:
                    file_size = None

            indexed_at = data["indexed_at"]
            if not indexed_at and file_exists and disk_file is not None:
                try:
                    mtime = disk_file.stat().st_mtime
                    indexed_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
                except Exception:
                    indexed_at = "N/A"

            if path_error:
                doc_status = "invalid_path"
            elif file_exists:
                doc_status = "ready"
            else:
                doc_status = "missing_on_disk"

            summary.append({
                "source": src,
                "total_chunks": data["total_chunks"],
                "pages_indexed": len(data["pages"]),
                "page_range": f"{min(data['pages'])} - {max(data['pages'])}" if data["pages"] else "N/A",
                "doc_hash": data["doc_hash"],
                "doc_version": data.get("doc_version", ""),
                "file_size": file_size,
                "file_size_formatted": format_file_size(file_size),
                "indexed_at": indexed_at or "N/A",
                "file_exists_on_disk": file_exists,
                "status": doc_status,
                **({"error": path_error} if path_error else {}),
            })

        # Append documents requiring recovery
        for src, rec_info in sorted(registry._recovery_needed.items()):
            if src not in seen_sources:
                file_exists, disk_file, path_error = _inspect_confined_disk_file(data_dir, src)
                if path_error:
                    logger.warning("Invalid or unconfined recovery path '%s': %s", src, path_error)
                file_size = None
                if file_exists and disk_file is not None:
                    try:
                        file_size = disk_file.stat().st_size
                    except Exception:
                        pass
                summary.append({
                    "source": src,
                    "total_chunks": 0,
                    "pages_indexed": 0,
                    "page_range": "N/A",
                    "doc_hash": "N/A",
                    "doc_version": "N/A",
                    "file_size": file_size,
                    "file_size_formatted": format_file_size(file_size),
                    "indexed_at": "N/A",
                    "file_exists_on_disk": file_exists,
                    "status": "invalid_path" if path_error else "needs_recovery",
                    "error": path_error or rec_info.get("reason", "Incomplete upload; re-indexing required"),
                })

        return summary
    except Exception as exc:
        logger.error("Failed to list indexed documents: %s", exc)
        return []


def ingest_pdf(
    pdf_path: Path,
    force_reindex: bool = False,
    vector_store: Optional[Chroma] = None,
) -> Dict[str, Any]:
    """Ingest a PDF file using explicit version state and commit safety.

    Lifecycle:
    1. Check for existing committed records under this filename.
    2. If identical hash and not force_reindex, skip ingestion.
    3. Parse, clean, and chunk the PDF before modifying vector storage.
    4. Register STAGING state and assign unique staging IDs to avoid collisions.
    5. Attempt embedding and staged insertion into ChromaDB.
       - On insertion failure: rollback staged chunks, clear staging, and re-raise.
    6. Verify all expected chunks exist in DB and required metadata is complete.
       - On verification failure: rollback staged chunks, clear staging, and re-raise.
    7. COMMIT POINT: Safely record version as COMMITTED in VersionCommitRegistry.
       (The version only now becomes ACTIVE).
    8. Post-Commit Cleanup: Purge obsolete chunks from previous version(s).
       If cleanup encounters an error, a warning is logged; orphaned chunks
       are cleaned via reconcile_document_versions().

    Args:
        pdf_path: Filepath of the PDF to ingest.
        force_reindex: If True, overwrite any existing chunks with the same hash.
        vector_store: Optional active Chroma vector store instance.

    Returns:
        Dictionary with status, counts, file size, timestamps, and metadata.
    """
    raw_path = Path(pdf_path)
    lock_key = raw_path.name
    lock_dir = raw_path.parent if raw_path.parent else settings.get_data_path()
    with get_document_lock(lock_key, lock_dir):
        pdf_bytes, file_size, file_hash, file_path = read_pdf_bytes_safely(raw_path)

        # 1. Fast check for existing records under this filename
        lookup_vs = vector_store or get_vector_store(require_embeddings=False)
        registry = get_commit_registry(lookup_vs)

        existing_records = lookup_vs.get(where={"source": file_path.name}, include=["metadatas"])
        existing_ids = existing_records.get("ids", []) or []
        existing_metas = existing_records.get("metadatas", []) or []

        stored_hashes = {m.get("doc_hash") for m in existing_metas if m}
        is_duplicate = bool(existing_ids and file_hash in stored_hashes)
        is_modified = bool(existing_ids and file_hash not in stored_hashes)

        if is_duplicate and not force_reindex:
            logger.info("Document '%s' is already indexed with matching hash. Skipping.", file_path.name)
            return {
                "status": "skipped",
                "reason": "already_indexed",
                "filename": file_path.name,
                "doc_hash": file_hash,
                "chunks_added": 0,
                "is_update": False,
            }

        # 2. Parse verified bytes directly (zero TOCTOU between hash and pypdf parse)
        documents = extract_documents_from_pdf_bytes(
            pdf_bytes,
            source_name=file_path.name,
            file_size=file_size,
            file_hash=file_hash,
        )
        chunks = chunk_documents(documents)
        indexed_at = documents[0].metadata.get("indexed_at") if documents else None

        # Generate unique version tag for staged replacement
        now_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
        version_tag = f"{file_hash[:8]}_{now_ts}"

        for idx, chunk in enumerate(chunks):
            chunk.metadata["doc_version"] = version_tag
            chunk.metadata["version_status"] = VersionStatus.STAGING
            chunk.metadata["expected_chunks"] = len(chunks)
            chunk.metadata["chunk_index"] = idx

        # Generate versioned storage IDs to prevent collision with existing active chunks
        new_storage_ids = [f"{c.metadata['chunk_id']}_v_{version_tag}" for c in chunks]

        # 3. Acquire vector store with embeddings loaded
        target_vs = vector_store or get_vector_store(require_embeddings=True)
        registry = get_commit_registry(target_vs)

        # 4. Record STAGING state
        registry.start_staging(
            source=file_path.name,
            doc_version=version_tag,
            doc_hash=file_hash,
            expected_chunks=len(chunks),
        )

        # 5. Staged insertion with automated rollback on failure
        logger.info(
            "Staging %d new chunk(s) (version=%s) for '%s' in ChromaDB collection '%s'...",
            len(chunks),
            version_tag,
            file_path.name,
            settings.CHROMA_COLLECTION_NAME,
        )
        try:
            target_vs.add_documents(documents=chunks, ids=new_storage_ids)
        except Exception as add_exc:
            logger.error(
                "Failed to insert staged chunks for '%s': %s. Rolling back partial staged chunks...",
                file_path.name,
                add_exc,
            )
            try:
                target_vs.delete(ids=new_storage_ids)
            except Exception as rb_exc:
                logger.warning("Rollback cleanup failed for '%s': %s", file_path.name, rb_exc)
            registry.clear_staging(file_path.name)
            raise RuntimeError(
                f"Staged re-indexing failed during embedding/insertion for '{file_path.name}'. "
                f"Previous indexed version (if any) was preserved intact. Error: {add_exc}"
            ) from add_exc

        # 6. Verification: verify all staged chunks exist, count matches, and metadata is complete
        try:
            verification = None
            try:
                verification = target_vs.get(ids=new_storage_ids, include=["metadatas"])
            except TypeError:
                verification = target_vs.get()
                if verification and "ids" in verification:
                    matched = [cid for cid in verification["ids"] if cid in new_storage_ids]
                    verification = {"ids": matched, "metadatas": verification.get("metadatas", [])}

            found_ids = set(verification.get("ids", []) if verification else [])
            if len(found_ids) != len(new_storage_ids):
                raise RuntimeError(
                    f"Verification mismatch: expected {len(new_storage_ids)} chunks, found {len(found_ids)} in database."
                )

            found_metas = verification.get("metadatas", []) or []
            for meta in found_metas:
                if not meta:
                    raise RuntimeError("Verification error: chunk metadata is empty.")
                if meta.get("source") != file_path.name:
                    raise RuntimeError(f"Verification error: chunk source mismatch ({meta.get('source')} != {file_path.name})")
                if meta.get("doc_hash") != file_hash:
                    raise RuntimeError("Verification error: chunk doc_hash mismatch")
                if meta.get("doc_version") != version_tag:
                    raise RuntimeError("Verification error: chunk doc_version mismatch")
                if not meta.get("chunk_id"):
                    raise RuntimeError("Verification error: chunk_id missing")

            logger.info("Verified all %d staged chunk(s) and metadata for '%s'.", len(new_storage_ids), file_path.name)
        except Exception as verify_exc:
            logger.error(
                "Verification failed for staged document '%s': %s. Rolling back staged chunks...",
                file_path.name,
                verify_exc,
            )
            try:
                target_vs.delete(ids=new_storage_ids)
            except Exception as rb_exc:
                logger.warning("Rollback cleanup failed for '%s': %s", file_path.name, rb_exc)
            registry.clear_staging(file_path.name)
            raise RuntimeError(
                f"Staged re-indexing failed during verification for '{file_path.name}'. "
                f"Previous indexed version (if any) was preserved intact. Error: {verify_exc}"
            ) from verify_exc

        # 7. COMMIT POINT: Mark chunks as COMMITTED and safely record version in registry
        for chunk in chunks:
            chunk.metadata["version_status"] = VersionStatus.COMMITTED

        if hasattr(target_vs, "records"):
            for cid in new_storage_ids:
                if cid in target_vs.records:
                    target_vs.records[cid]["metadata"]["version_status"] = VersionStatus.COMMITTED
                    target_vs.records[cid]["doc"].metadata["version_status"] = VersionStatus.COMMITTED
        elif hasattr(target_vs, "_collection"):
            try:
                target_vs._collection.update(
                    ids=new_storage_ids,
                    metadatas=[c.metadata for c in chunks],
                )
            except Exception as update_exc:
                logger.debug("Chroma collection metadata update to committed: %s", update_exc)

        registry.commit_version(
            source=file_path.name,
            doc_version=version_tag,
            doc_hash=file_hash,
            chunk_count=len(chunks),
            storage_ids=new_storage_ids,
            file_size=file_size,
            indexed_at=indexed_at,
        )

        # 8. Post-commit cleanup: purge obsolete chunks from previous version(s)
        if existing_ids:
            logger.info(
                "Purging %d obsolete chunk(s) for previous version of '%s'...",
                len(existing_ids),
                file_path.name,
            )
            try:
                target_vs.delete(ids=existing_ids)
                logger.info("Purged %d obsolete chunk(s) successfully.", len(existing_ids))
            except Exception as clean_exc:
                logger.warning(
                    "Non-fatal error while purging obsolete chunks for '%s': %s. "
                    "New version is active and committed; orphaned chunks will be cleaned via reconcile_document_versions().",
                    file_path.name,
                    clean_exc,
                )

        invalidate_bm25_cache()
        logger.info(
            "Successfully ingested and committed '%s' (%d chunks, %s, is_update=%s).",
            file_path.name,
            len(chunks),
            format_file_size(file_size),
            is_modified or bool(existing_ids),
        )
        return {
            "status": "indexed",
            "filename": file_path.name,
            "pages_processed": len(documents),
            "chunks_added": len(chunks),
            "doc_hash": file_hash,
            "doc_version": version_tag,
            "version_status": VersionStatus.COMMITTED,
            "file_size": file_size,
            "file_size_formatted": format_file_size(file_size),
            "indexed_at": indexed_at,
            "is_update": is_modified or bool(existing_ids),
            "staged_replacement": bool(existing_ids),
        }

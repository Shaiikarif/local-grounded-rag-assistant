"""Version commit registry and crash-recovery state management for ChromaDB documents.

Manages explicit document version lifecycles:
- STAGING: Chunks being embedded and inserted, not yet verified or committed.
- COMMITTED: Fully inserted, chunk-count verified, metadata verified, and safely recorded.
- NEEDS_RECOVERY: No valid committed version exists (e.g. initial upload crashed during staging).

Provides atomic file persistence and thread-safe / mock-safe in-memory registry operations.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional
from langchain_chroma import Chroma

from app.config import settings
from app.utils import setup_logger

logger = setup_logger("VersionRegistry")

_STORAGE_LOCKS: Dict[str, threading.RLock] = {}
_STORAGE_LOCKS_GUARD = threading.Lock()
_REGISTRY_ATTACH_LOCK = threading.Lock()


def _get_storage_lock(storage_path: Optional[Path]) -> threading.RLock:
    """Return a shared reentrant lock for a persisted registry path, or a fresh lock if in-memory."""
    if storage_path is None:
        return threading.RLock()
    key = str(Path(storage_path).resolve())
    with _STORAGE_LOCKS_GUARD:
        lock = _STORAGE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _STORAGE_LOCKS[key] = lock
        return lock


class VersionStatus:
    """Explicit version status constants."""

    STAGING = "staging"
    COMMITTED = "committed"
    NEEDS_RECOVERY = "needs_recovery"


class VersionCommitRegistry:
    """Manages the committed version state for indexed documents.

    Persists committed version records to disk (atomic write via temporary file)
    or in-memory when storage_path is None (e.g. for mock vector stores in tests).
    """

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self._lock = _get_storage_lock(self.storage_path)
        self._commits: Dict[str, Dict[str, Any]] = {}
        self._staging: Dict[str, Dict[str, Any]] = {}
        self._recovery_needed: Dict[str, Dict[str, Any]] = {}
        self.load()

    def _load_locked(self) -> None:
        """Internal unlocked reader; caller must hold ``self._lock``."""
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._commits = data.get("commits", {})
            self._staging = data.get("staging", {})
            self._recovery_needed = data.get("recovery_needed", {})
        except Exception as exc:
            logger.error("Failed to load version commit registry from %s: %s", self.storage_path, exc)

    def _save_locked(self) -> None:
        """Atomically persist version records using a unique temp file; caller holds ``self._lock``."""
        if not self.storage_path:
            return
        tmp_path: Optional[Path] = None
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "commits": self._commits,
                "staging": self._staging,
                "recovery_needed": self._recovery_needed,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.storage_path.parent,
                prefix=f".{self.storage_path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(payload, tmp_file, indent=2)
                tmp_file.flush()
                try:
                    os.fsync(tmp_file.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, self.storage_path)
            tmp_path = None
        except Exception as exc:
            logger.error("Failed to save version commit registry to %s: %s", self.storage_path, exc)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def load(self) -> None:
        """Load version records from storage file thread-safely if present."""
        with self._lock:
            self._load_locked()

    def save(self) -> None:
        """Atomically persist version records to disk thread-safely."""
        with self._lock:
            self._save_locked()

    def start_staging(
        self,
        source: str,
        doc_version: str,
        doc_hash: str,
        expected_chunks: int,
    ) -> None:
        """Record the initiation of a staging operation."""
        with self._lock:
            self._load_locked()
            self._staging[source] = {
                "source": source,
                "doc_version": doc_version,
                "doc_hash": doc_hash,
                "expected_chunks": expected_chunks,
                "status": VersionStatus.STAGING,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_locked()

    def commit_version(
        self,
        source: str,
        doc_version: str,
        doc_hash: str,
        chunk_count: int,
        storage_ids: Optional[List[str]] = None,
        file_size: Optional[int] = None,
        indexed_at: Optional[str] = None,
    ) -> None:
        """Safely record a document version as COMMITTED / ACTIVE.

        This is the single authoritative commit point. A version becomes active
        only after chunks are inserted, verified, and recorded here.
        """
        with self._lock:
            self._load_locked()
            self._commits[source] = {
                "source": source,
                "doc_version": doc_version,
                "doc_hash": doc_hash,
                "chunk_count": chunk_count,
                "status": VersionStatus.COMMITTED,
                "committed_at": datetime.now(timezone.utc).isoformat(),
                "storage_ids": storage_ids or [],
                "file_size": file_size,
                "indexed_at": indexed_at or datetime.now(timezone.utc).isoformat(),
            }
            self._staging.pop(source, None)
            self._recovery_needed.pop(source, None)
            self._save_locked()
            logger.info("Committed version '%s' for '%s' (%d chunks).", doc_version, source, chunk_count)

    def mark_recovery_needed(self, source: str, reason: str) -> None:
        """Flag a document as requiring recovery (e.g. upload crashed before commit)."""
        with self._lock:
            self._load_locked()
            self._staging.pop(source, None)
            self._recovery_needed[source] = {
                "source": source,
                "reason": reason,
                "status": VersionStatus.NEEDS_RECOVERY,
                "flagged_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_locked()
            logger.warning("Document '%s' flagged as needing recovery: %s", source, reason)

    def get_committed_version(self, source: str) -> Optional[Dict[str, Any]]:
        """Return the active committed version dictionary for a source, or None."""
        with self._lock:
            entry = self._commits.get(source)
            return dict(entry) if entry is not None else None

    def get_staging_version(self, source: str) -> Optional[Dict[str, Any]]:
        """Return the in-flight staging version dictionary for a source, or None."""
        with self._lock:
            entry = self._staging.get(source)
            return dict(entry) if entry is not None else None

    def is_recovery_needed(self, source: str) -> bool:
        """Check whether a document is currently flagged as requiring recovery."""
        with self._lock:
            return source in self._recovery_needed

    def get_recovery_info(self, source: str) -> Optional[Dict[str, Any]]:
        """Return recovery metadata for a source, or None."""
        with self._lock:
            entry = self._recovery_needed.get(source)
            return dict(entry) if entry is not None else None

    def clear_staging(self, source: str) -> None:
        """Clear an in-flight staging entry without committing."""
        with self._lock:
            self._load_locked()
            if source in self._staging:
                self._staging.pop(source, None)
                self._save_locked()

    def remove_document(self, source: str) -> None:
        """Remove all records (committed, staging, recovery) for a deleted document."""
        with self._lock:
            self._load_locked()
            self._commits.pop(source, None)
            self._staging.pop(source, None)
            self._recovery_needed.pop(source, None)
            self._save_locked()

    def list_all_commits(self) -> Dict[str, Dict[str, Any]]:
        """Return all committed document entries."""
        with self._lock:
            return {k: dict(v) for k, v in self._commits.items()}


def get_commit_registry(vector_store: Optional[Any] = None) -> VersionCommitRegistry:
    """Return the commit registry instance associated with the vector store or disk.

    - For mock vector stores in tests, attaches an isolated in-memory registry thread-safely.
    - For persistent ChromaDB, stores state in settings.get_chroma_path() / 'version_commits.json'.
    """
    if vector_store is not None and not isinstance(vector_store, Chroma):
        with _REGISTRY_ATTACH_LOCK:
            if hasattr(vector_store, "_commit_registry") and vector_store._commit_registry is not None:
                return vector_store._commit_registry
            registry = VersionCommitRegistry(storage_path=None)
            vector_store._commit_registry = registry
            return registry

    registry_file = settings.get_chroma_path() / "version_commits.json"
    return VersionCommitRegistry(storage_path=registry_file)

"""Lightweight BM25 keyword retrieval engine for hybrid search.

Implements Okapi BM25 scoring directly in pure Python with zero external C-dependencies:
- Tokenization with alphanumeric normalization.
- Inverted term frequencies and Robertson-Spärck Jones IDF calculation.
- Metadata filtering support (single/multi-document filtering).
- Strict exclusion of uncommitted STAGING versions.
- In-memory caching with fingerprint invalidation to prevent rebuilding on every query.
"""

from collections import Counter
import math
import re
import threading
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from langchain_core.documents import Document

from app.config import settings
from app.utils import setup_logger
from app.version_registry import VersionStatus, get_commit_registry

logger = setup_logger("BM25")

_TOKEN_PATTERN = re.compile(r"\b\w+\b")


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """Okapi BM25 keyword search index holding Document chunks and metadata."""

    def __init__(
        self,
        documents: List[Document],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.documents: List[Document] = documents
        self.corpus_size: int = len(documents)
        self.doc_len: List[int] = []
        self.doc_freqs: List[Counter] = []
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.avgdl: float = 0.0

        if self.corpus_size > 0:
            self._initialize()

    def _initialize(self) -> None:
        """Compute term frequencies, document lengths, and IDF weights."""
        total_len = 0
        df_counter: Counter = Counter()

        for doc in self.documents:
            tokens = tokenize(doc.page_content)
            length = len(tokens)
            self.doc_len.append(length)
            total_len += length

            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            for word in tf.keys():
                df_counter[word] += 1

        self.df = dict(df_counter)
        self.avgdl = (total_len / self.corpus_size) if self.corpus_size > 0 else 0.0

        # Calculate Robertson-Spärck Jones IDF with smoothing
        for word, freq in self.df.items():
            idf = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[word] = max(idf, 0.0)

        logger.debug(
            "Initialized BM25 index with %d documents, %d unique terms, avgdl=%.2f.",
            self.corpus_size,
            len(self.idf),
            self.avgdl,
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        doc_filter: Optional[Union[str, List[str]]] = None,
    ) -> List[Tuple[Document, float]]:
        """Search the corpus for query terms with optional document-level filtering.

        Args:
            query: User query string.
            top_k: Number of highest-scoring documents to return.
            doc_filter: Single filename or list of filenames to restrict matches to.

        Returns:
            List of tuples (Document, bm25_score) sorted in descending order of score.
        """
        if self.corpus_size == 0 or not query:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # Prepare normalized document filter set
        filter_sources: Optional[Set[str]] = None
        if doc_filter:
            if isinstance(doc_filter, str):
                filter_sources = {doc_filter.strip()}
            else:
                filter_sources = {d.strip() for d in doc_filter if d and d.strip()}

        scores: List[Tuple[int, float]] = []

        for idx, (doc, tf_map) in enumerate(zip(self.documents, self.doc_freqs)):
            # 1. Enforce strict staging exclusion: staging chunks are never retrieved
            if doc.metadata.get("version_status") == VersionStatus.STAGING:
                continue

            # 2. Enforce document-level filtering
            source = doc.metadata.get("source")
            if filter_sources and source not in filter_sources:
                continue

            doc_len = self.doc_len[idx]
            score = 0.0

            for q_term in query_tokens:
                if q_term not in tf_map:
                    continue
                tf = tf_map[q_term]
                idf = self.idf.get(q_term, 0.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl if self.avgdl > 0 else 1.0))
                score += idf * (numerator / denominator)

            if score > 0.0:
                scores.append((idx, score))

        # Sort candidate indices by BM25 score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        top_matches = scores[:top_k]

        results = [(self.documents[idx], score) for idx, score in top_matches]
        logger.debug(
            "BM25 retrieved %d chunk(s) for query: '%s' (filter=%s)",
            len(results),
            query,
            doc_filter,
        )
        return results


# Module-level cache and lock for the BM25 index to avoid rebuilding or racing per query
_BM25_LOCK = threading.RLock()
_CACHED_BM25: Optional[BM25Index] = None


def invalidate_bm25_cache() -> None:
    """Invalidate the cached BM25 index so next query rebuilds it."""
    global _CACHED_BM25
    with _BM25_LOCK:
        _CACHED_BM25 = None
        logger.debug("BM25 cache invalidated.")


def get_cached_bm25_index() -> Optional[BM25Index]:
    """Return the currently cached BM25 index without triggering disk initialization."""
    with _BM25_LOCK:
        return _CACHED_BM25


def get_bm25_index(vector_store: Optional[Any] = None, force_rebuild: bool = False) -> BM25Index:
    """Retrieve or build the cached BM25 index from committed chunks in vector storage.

    Audits vector store chunks and registry to ensure ONLY committed chunks
    are indexed into the BM25 engine.
    """
    global _CACHED_BM25

    with _BM25_LOCK:
        if not force_rebuild and _CACHED_BM25 is not None:
            return _CACHED_BM25

        # Lazy import to avoid circular dependency
        from app.ingestion import get_vector_store

        vs = vector_store or get_vector_store(require_embeddings=False)
        registry = get_commit_registry(vs)

        try:
            # Fetch all records including metadatas and documents
            raw_records = vs.get(include=["metadatas", "documents"])
            ids = raw_records.get("ids", []) or []
            metas = raw_records.get("metadatas", []) or []
            texts = raw_records.get("documents", []) or []

            committed_docs: List[Document] = []
            for cid, meta, text in zip(ids, metas, texts):
                if not meta or not text:
                    continue

                # Strict exclusion of STAGING chunks
                if meta.get("version_status") == VersionStatus.STAGING:
                    continue

                src = meta.get("source")
                committed_info = registry.get_committed_version(src) if src else None
                # If committed info is present, verify chunk version matches
                if committed_info:
                    active_version = committed_info.get("doc_version")
                    chunk_version = meta.get("doc_version") or "legacy"
                    if chunk_version != active_version:
                        continue

                doc_obj = Document(
                    page_content=text,
                    metadata=dict(meta),
                )
                committed_docs.append(doc_obj)

            index = BM25Index(
                documents=committed_docs,
                k1=settings.BM25_K1,
                b=settings.BM25_B,
            )

            _CACHED_BM25 = index
            logger.info("Built fresh BM25 index with %d committed chunk(s).", len(committed_docs))
            return index

        except Exception as exc:
            logger.error("Failed to build BM25 index from vector store: %s", exc)
            return BM25Index(documents=[])

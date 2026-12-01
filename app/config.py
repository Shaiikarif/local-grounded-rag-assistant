"""Centralized configuration module for the RAG Chatbot application.

Loads environment variables, defines defaults, and exposes validated paths
and parameters for embeddings, vector storage, retrieval, and LLM inference.
"""

import ipaddress
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def validate_ollama_url(url: str, *, allow_remote: bool = False) -> str:
    """Validate OLLAMA_BASE_URL against allowed schemes and remote-endpoint policy."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("OLLAMA_BASE_URL cannot be empty.")
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            f"Unsupported OLLAMA_BASE_URL scheme '{parsed.scheme}': only http and https are allowed."
        )
    if parsed.username or parsed.password:
        raise ValueError("OLLAMA_BASE_URL must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("OLLAMA_BASE_URL must not contain query parameters or fragments.")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("OLLAMA_BASE_URL must include a valid hostname.")

    # Always block unspecified bind address or link-local metadata endpoints
    if hostname in {"0.0.0.0", "::"}:
        raise ValueError(f"Unsafe OLLAMA_BASE_URL host '{hostname}' is not a valid client target.")
    try:
        ip_obj = ipaddress.ip_address(hostname)
        if ip_obj.is_link_local or ip_obj.is_unspecified:
            raise ValueError(f"Unsafe link-local/unspecified OLLAMA_BASE_URL host '{hostname}' is blocked.")
    except ValueError as ip_exc:
        if "blocked" in str(ip_exc) or "Unsafe" in str(ip_exc):
            raise

    if not allow_remote and hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Remote OLLAMA_BASE_URL host '{hostname}' is blocked while ALLOW_REMOTE_OLLAMA=False. "
            "Use localhost/127.0.0.1 or set ALLOW_REMOTE_OLLAMA=True explicitly."
        )

    return cleaned


class AppSettings(BaseSettings):
    """Application settings backed by environment variables and defaults."""

    # Project Root Directory
    BASE_DIR: Path = Path(__file__).resolve().parent.parent

    # Ollama LLM Configuration
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Base URL for local Ollama server instance.",
    )
    ALLOW_REMOTE_OLLAMA: bool = Field(
        default=False,
        description="When False, restricts OLLAMA_BASE_URL to loopback hosts (localhost, 127.0.0.1, ::1).",
    )
    LLM_MODEL: str = Field(
        default="llama3.2:3b",
        description="Name of the model deployed in Ollama (e.g., llama3.2:3b, qwen2.5:7b).",
    )
    OLLAMA_NUM_CTX: int = Field(
        default=4096,
        ge=1024,
        le=32768,
        description="Context window size (tokens) explicitly allocated for Ollama generation.",
    )
    LLM_TEMPERATURE: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for deterministic retrieval-grounded responses.",
    )

    # Embedding Configuration
    EMBEDDING_PROVIDER: Literal["huggingface", "ollama"] = Field(
        default="huggingface",
        description="Provider for embeddings: 'huggingface' (local sentence-transformers) or 'ollama'.",
    )
    EMBEDDING_MODEL: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="HuggingFace model ID or Ollama model name (e.g., nomic-embed-text).",
    )
    EMBEDDING_DEVICE: str = Field(
        default="cpu",
        description="Compute device for HuggingFace embeddings ('cpu' or 'cuda'). Default 'cpu' saves VRAM.",
    )
    HF_OFFLINE: bool = Field(
        default=False,
        description="If True, forces HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 to prevent network cert retries.",
    )

    # Chunking Parameters (~400-500 tokens with ~10-15% overlap)
    CHUNK_SIZE: int = Field(
        default=1500,
        ge=100,
        le=8000,
        description="Character count target per chunk (~400-500 tokens).",
    )
    CHUNK_OVERLAP: int = Field(
        default=200,
        ge=0,
        le=1000,
        description="Character overlap between consecutive chunks (~13%).",
    )

    # PDF Upload & Resource Limits (SEC-01 / SEC-05)
    MAX_UPLOAD_SIZE_MB: int = Field(
        default=25,
        ge=1,
        le=200,
        description="Maximum allowed uploaded or ingested PDF file size in megabytes.",
    )
    MAX_PDF_PAGES: int = Field(
        default=200,
        ge=1,
        le=2000,
        description="Maximum allowed page count per ingested PDF document.",
    )

    # Retrieval & Relevance Parameters
    RETRIEVAL_TOP_K: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of highest-similarity chunks to retrieve.",
    )
    RELEVANCE_MAX_DISTANCE: float = Field(
        default=0.80,
        ge=0.0,
        le=2.0,
        description="Maximum cosine distance threshold for dense retrieval (calibrated on calibration_v4: <=0.80). Lower score = closer.",
    )
    BM25_MIN_SCORE: float = Field(
        default=1.5,
        ge=0.0,
        le=100.0,
        description="Minimum BM25 top score required for keyword retrieval confidence gating.",
    )
    BM25_MIN_IDF_COVERAGE: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum non-stopword query IDF coverage ratio for keyword retrieval confidence gating.",
    )
    HYBRID_MIN_KEYWORD_COVERAGE: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Minimum non-stopword query IDF coverage fallback when dense distance exceeds threshold in unreranked hybrid mode.",
    )
    RETRIEVAL_MODE: Literal["dense", "keyword", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy: 'dense' (ChromaDB vectors), 'keyword' (BM25), or 'hybrid' (RRF fusion).",
    )
    HYBRID_CANDIDATE_POOL: int = Field(
        default=12,
        ge=2,
        le=50,
        description="Candidate pool size retrieved from each retrieval channel before fusion/reranking.",
    )
    BM25_K1: float = Field(
        default=1.5,
        ge=0.1,
        le=5.0,
        description="BM25 term frequency saturation parameter k1.",
    )
    BM25_B: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="BM25 document length normalization parameter b.",
    )
    RRF_K: int = Field(
        default=60,
        ge=1,
        le=200,
        description="Reciprocal Rank Fusion smoothing constant k.",
    )
    RRF_DENSE_WEIGHT: float = Field(
        default=0.35,
        ge=0.0,
        le=5.0,
        description="Weight for dense cosine rank in hybrid RRF fusion.",
    )
    RRF_KEYWORD_WEIGHT: float = Field(
        default=0.65,
        ge=0.0,
        le=5.0,
        description="Weight for BM25 keyword rank in hybrid RRF fusion.",
    )

    # Cross-Encoder Reranker Configuration
    ENABLE_RERANKING: bool = Field(
        default=True,
        description="Whether to perform CPU cross-encoder reranking on top fused candidate chunks.",
    )
    RERANK_MIN_SCORE: float = Field(
        default=-3.0,
        ge=-20.0,
        le=20.0,
        description="Minimum CrossEncoder logit threshold required when reranking is active (calibrated on calibration_v4: >= -3.0).",
    )
    RERANKER_MODEL: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Pretrained cross-encoder model identifier for reranking.",
    )
    RERANKER_DEVICE: str = Field(
        default="cpu",
        description="Device for cross-encoder reranking ('cpu' saves VRAM for Ollama).",
    )
    RERANKER_TOP_N: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top reranked chunks to return for prompt context generation.",
    )

    # Multi-Hop Query Decomposition
    ENABLE_QUERY_DECOMPOSITION: bool = Field(
        default=True,
        description="Whether to decompose multi-hop/multi-facet queries into subqueries for independent retrieval.",
    )
    DECOMPOSITION_MAX_SUBQUERIES: int = Field(
        default=3,
        ge=2,
        le=5,
        description="Maximum number of subqueries generated by query decomposition.",
    )
    DECOMPOSITION_TIMEOUT_SECONDS: float = Field(
        default=8.0,
        ge=1.0,
        le=30.0,
        description="Timeout (seconds) for local Ollama query decomposition call.",
    )
    MULTIHOP_TOP_K: int = Field(
        default=6,
        ge=3,
        le=12,
        description="Final merged context chunk count when query decomposition is active.",
    )

    # Conversational Memory & Query Rewriting
    MAX_CHAT_HISTORY_TURNS: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of recent conversational turns (user+assistant pairs) used for query rewriting.",
    )
    ENABLE_QUERY_REWRITING: bool = Field(
        default=True,
        description="Whether to perform LLM query rewriting on follow-up questions.",
    )
    REWRITE_TIMEOUT_SECONDS: float = Field(
        default=8.0,
        ge=1.0,
        le=30.0,
        description="Timeout (seconds) for conversational query rewriting call.",
    )

    # Storage Paths
    DATA_DIR: Path = Field(
        default=Path("data"),
        description="Directory where uploaded PDF documents are stored.",
    )
    CHROMA_DIR: Path = Field(
        default=Path("chroma_db"),
        description="Directory where persistent ChromaDB vector store files reside.",
    )
    CHROMA_COLLECTION_NAME: str = Field(
        default="rag_documents",
        description="ChromaDB collection identifier for document chunks.",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def validate_overlap(cls, overlap: int, info) -> int:
        """Ensure chunk overlap is strictly smaller than chunk size."""
        chunk_size = info.data.get("CHUNK_SIZE", 1500)
        if overlap >= chunk_size:
            raise ValueError(f"CHUNK_OVERLAP ({overlap}) must be strictly less than CHUNK_SIZE ({chunk_size}).")
        return overlap

    @model_validator(mode="after")
    def validate_network_endpoints(self) -> "AppSettings":
        """Validate OLLAMA_BASE_URL against scheme and remote-host policy."""
        self.OLLAMA_BASE_URL = validate_ollama_url(
            self.OLLAMA_BASE_URL,
            allow_remote=self.ALLOW_REMOTE_OLLAMA,
        )
        return self

    def get_data_path(self) -> Path:
        """Return absolute path to the data directory, creating it if needed."""
        resolved = (self.BASE_DIR / self.DATA_DIR).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def get_chroma_path(self) -> Path:
        """Return absolute path to the ChromaDB directory, creating it if needed."""
        resolved = (self.BASE_DIR / self.CHROMA_DIR).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def get_max_upload_bytes(self) -> int:
        """Return the configured maximum PDF upload/ingestion size in bytes."""
        return int(self.MAX_UPLOAD_SIZE_MB) * 1024 * 1024


# Global singleton instance for application-wide imports
settings = AppSettings()

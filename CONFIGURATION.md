# Configuration Reference

Application configuration is managed centrally by [`app/config.py`](app/config.py) using Pydantic (`AppSettings`) reading from `.env` in the repository root, alongside Streamlit UI server settings in [`.streamlit/config.toml`](.streamlit/config.toml).

Copy [`.env.example`](.env.example) to `.env` to customize any variable.

---

## 1. Environment Variables Reference (`.env`)

### Ollama LLM Settings
| Variable | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | `http://` or `https://` URL | Target Ollama HTTP API endpoint (normalized without trailing slash). |
| `ALLOW_REMOTE_OLLAMA` | `false` | `true` / `false` | When `false`, blocks non-loopback hosts (`localhost`, `127.0.0.1`, `::1`). Link-local (`169.254.x.x`) and unspecified hosts (`0.0.0.0`, `::`) are always blocked. |
| `LLM_MODEL` | `llama3.2:3b` | Installed Ollama tag | Ollama model name used for both answer generation and follow-up query rewriting. |
| `OLLAMA_NUM_CTX` | `4096` | `1024` – `32768` | Context window tokens allocated for Ollama. Kept identical between generator and rewriter to prevent VRAM runner reloads on 4 GB GPUs. |
| `LLM_TEMPERATURE` | `0.0` | `0.0` – `1.0` | Sampling temperature. `0.0` enforces deterministic grounded responses. |

### Embedding Settings
| Variable | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface`, `ollama` | Local embedding provider (`sentence-transformers` via `langchain-huggingface`, or Ollama `/api/embed`). |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | HuggingFace ID or Ollama embed model | 384-dim dense embedding model (`~128 MB` on disk). |
| `EMBEDDING_DEVICE` | `cpu` | `cpu`, `cuda` | Device for HuggingFace embeddings. Keeping `cpu` saves GPU VRAM for Ollama. |
| `HF_OFFLINE` | `false` | `true` / `false` | When `true`, sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before model import to enforce offline-only cache lookup. |

### PDF Chunking & Upload Security Limits
| Variable | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `CHUNK_SIZE` | `1500` | `100` – `8000` | Character length target per chunk (`~400–500` tokens). |
| `CHUNK_OVERLAP` | `200` | `0` – `1000` (`< CHUNK_SIZE`) | Overlap between consecutive chunks on each page. Validated strictly `< CHUNK_SIZE`. |
| `MAX_UPLOAD_SIZE_MB` | `25` | `1` – `200` | Maximum allowed uploaded/ingested PDF byte size (`25 MB` = `26,214,400` bytes). Keep synced with `.streamlit/config.toml` `maxUploadSize`. |
| `MAX_PDF_PAGES` | `200` | `1` – `2000` | Maximum allowed pages per ingested PDF to prevent extraction/embedding exhaustion. |

### Retrieval, Fusion & Cross-Encoder Reranking
| Variable | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid`, `dense`, `keyword` | Default search engine strategy across UI, CLI, and generation helpers. |
| `RETRIEVAL_TOP_K` | `5` | `1` – `20` | Number of final chunks passed into the LLM context prompt. |
| `RELEVANCE_MAX_DISTANCE` | `0.80` | `0.0` – `2.0` | Maximum Chroma cosine distance cutoff for `dense` mode gating/filtering. Lower = stricter semantic match. |
| `HYBRID_CANDIDATE_POOL` | `12` | `2` – `50` | Number of candidates fetched per channel (`dense` and `BM25`) prior to RRF fusion / reranking. |
| `BM25_K1` | `1.5` | `0.1` – `5.0` | Okapi BM25 term-frequency saturation parameter $k_1$. |
| `BM25_B` | `0.75` | `0.0` – `1.0` | Okapi BM25 document-length normalization parameter $b$. |
| `BM25_MIN_SCORE` | `1.5` | `>= 0.0` | Minimum BM25 lexical score threshold for keyword-mode abstention gating. |
| `BM25_MIN_IDF_COVERAGE` | `0.15` | `0.0` – `1.0` | Minimum IDF-weighted query term coverage required in keyword mode. |
| `HYBRID_MIN_KEYWORD_COVERAGE` | `0.20` | `0.0` – `1.0` | Minimum keyword overlap coverage used by hybrid mode when dense match is weak. |
| `RRF_K` | `60` | `1` – `200` | Reciprocal Rank Fusion rank-smoothing constant $k$. |
| `RRF_DENSE_WEIGHT` | `0.35` | `0.0` – `5.0` | Weight applied to dense rank scores inside weighted RRF. |
| `RRF_KEYWORD_WEIGHT` | `0.65` | `0.0` – `5.0` | Weight applied to BM25 keyword rank scores inside weighted RRF. |
| `ENABLE_RERANKING` | `true` | `true` / `false` | Enables secondary Cross-Encoder reranking over fused candidates. |
| `RERANK_MIN_SCORE` | `-3.0` | `-20.0` – `20.0` | Minimum Cross-Encoder logit required when reranking abstention gating is active. |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace CrossEncoder ID | Lightweight cross-encoder (`~88 MB` on disk). Falls back cleanly to RRF if unavailable offline. |
| `RERANKER_DEVICE` | `cpu` | `cpu`, `cuda` | Compute device for reranker (`cpu` keeps 4 GB GPU VRAM reserved for Ollama). |
| `RERANKER_TOP_N` | `5` | `1` – `20` | Final number of chunks kept after reranking. |
| `ENABLE_QUERY_DECOMPOSITION` | `true` | `true` / `false` | Enables entity-validated local query decomposition on multi-hop/comparative queries. |
| `DECOMPOSITION_MAX_SUBQUERIES` | `3` | `2` – `5` | Maximum number of sub-queries generated per multi-hop query. |
| `DECOMPOSITION_TIMEOUT_SECONDS` | `8.0` | `1.0` – `30.0` | Timeout (seconds) for local query decomposition before falling back to single-query retrieval. |
| `MULTIHOP_TOP_K` | `6` | `3` – `12` | Final merged context chunk count when query decomposition is active. |

### Conversational Memory & Query Rewriting
| Variable | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `MAX_CHAT_HISTORY_TURNS` | `3` | `1` – `10` | Sliding window size (user + assistant turn pairs) included during follow-up rewriting. |
| `ENABLE_QUERY_REWRITING` | `true` | `true` / `false` | Enables `ChatOllama` coreference resolution on follow-up questions. |
| `REWRITE_TIMEOUT_SECONDS` | `8.0` | `1.0` – `30.0` | HTTP client timeout (seconds) for follow-up query rewriting before falling back to the raw query. |

### Local Storage Paths
| Variable | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `DATA_DIR` | `data` | Relative path inside repo | Directory storing confined uploaded PDFs (`BASE_DIR / DATA_DIR`). |
| `CHROMA_DIR` | `chroma_db` | Relative path inside repo | Directory storing ChromaDB SQLite/HNSW index and `version_commits.json`. |
| `CHROMA_COLLECTION_NAME` | `rag_documents` | Valid Chroma collection identifier | Target collection name inside persistent ChromaDB. |

---

## 2. Streamlit Configuration (`.streamlit/config.toml`)

```toml
[server]
address = "127.0.0.1"
headless = true
maxUploadSize = 25

[browser]
gatherUsageStats = false
```
- `address = "127.0.0.1"`: Binds Streamlit strictly to loopback so unauthenticated LAN peers cannot access upload/delete controls.
- `maxUploadSize = 25`: Matches `MAX_UPLOAD_SIZE_MB=25` in `.env` so oversized files are rejected consistently in both UI uploader widget and backend validation.

---

## 3. Application Defaults vs. Optional Tuning Profiles

Out of the box, `AppSettings` (`app/config.py`) uses **Precision-First Hybrid + CPU Reranking + Query Decomposition** (`ENABLE_RERANKING=true`, `RETRIEVAL_TOP_K=5`, `RERANKER_TOP_N=5`, `HYBRID_CANDIDATE_POOL=12`, `ENABLE_QUERY_DECOMPOSITION=true`) with CPU embeddings/reranking so 4 GB GPUs remain dedicated to Ollama.

### Optional Profile A: Low-Latency RTX 3050 (4 GB VRAM, Reranking Disabled)
```env
LLM_MODEL=llama3.2:3b
OLLAMA_NUM_CTX=4096
EMBEDDING_DEVICE=cpu
RERANKER_DEVICE=cpu
RETRIEVAL_MODE=hybrid
ENABLE_RERANKING=false
RETRANKER_TOP_N=3
RETRIEVAL_TOP_K=3
```
*Measured footprint:* Ollama utilizes ~`2,319 MiB` VRAM (`80%/20% GPU/CPU` reported by `ollama ps`), Python RSS ~`493 MB`, warm LLM response ~`3.6 s`.

### Optional Profile B: Precision-First Hybrid + CPU Reranking (Application Default)
```env
RETRIEVAL_MODE=hybrid
HYBRID_CANDIDATE_POOL=12
ENABLE_RERANKING=true
RERANKER_DEVICE=cpu
RERANKER_TOP_N=5
RETRIEVAL_TOP_K=5
ENABLE_QUERY_DECOMPOSITION=true
```
*Measured trade-off:* Adds ~`190–314 ms` warm CPU inference latency per query and ~`5 MB` incremental RSS once cached (`87.6 MB` disk cache). Zero extra GPU VRAM consumed.

### Profile C: Air-Gapped / Offline Execution (After Cache Population)
```env
HF_OFFLINE=true
ALLOW_REMOTE_OLLAMA=false
```
Ensure both `BAAI/bge-small-en-v1.5` (and `cross-encoder/ms-marco-MiniLM-L-6-v2` if `ENABLE_RERANKING=true`) have been downloaded once with `HF_OFFLINE=false` before enabling `HF_OFFLINE=true`.

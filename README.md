# Local Grounded RAG Assistant

A local-first, single-user Retrieval-Augmented Generation (RAG) system for PDF question answering with strict inline citations (`[filename.pdf, p.X]`), crash-safe versioned ChromaDB ingestion, hybrid retrieval, conversational query rewriting, and automated claim verification—running at zero API cost on consumer hardware (such as an NVIDIA RTX 3050 4 GB laptop GPU with CPU embeddings/reranking, or pure CPU fallback).

---

## Core Capabilities

- **Grounded PDF Q&A with Inline Citations:** Enforces `[filename.pdf, p.X]` citations per factual sentence and bullet, paired with deterministic abstention (`"I couldn't find this in the uploaded documents."`) when evidence is missing or out of scope.
- **Hybrid Retrieval, CPU Reranking & Query Decomposition:** Combines ChromaDB cosine vector search (`BAAI/bge-small-en-v1.5` on CPU), pure-Python Okapi BM25 lexical search, weighted Reciprocal Rank Fusion (`0.35` dense / `0.65` keyword), CPU `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking (`ENABLE_RERANKING=true`), tail-noise pruning, and entity-validated local query decomposition (`app/query_decomposition.py`) for multi-document queries.
- **Crash-Safe Document Versioning & Recovery:** Stages chunk updates in `STAGING` state, verifies chunk counts and metadata integrity, atomically commits active versions in `version_commits.json`, rolls back failed updates without losing previously committed documents, and reconciles interrupted ingestions automatically (`app/version_registry.py`, `app/ingestion.py`).
- **Conversational Follow-Up Rewriting:** Resolves follow-up pronouns over a configurable sliding chat history window via `ChatOllama` (`app/conversation.py`) while blocking prior assistant answers from acting as source evidence.
- **Multi-Stage Citation & Grounding Validation:** Validates citation existence against retrieved chunks, verifies claim-to-source alignment, catches numeric/entity value swaps and unit/period/polarity mismatches, checks multi-facet query completeness, and neutralizes suspicious instruction-following outputs (`app/citation_validator.py`).
- **Local Security & Resource Controls:** Enforces filename basename normalization, Windows reserved device name blocking, symlink/traversal rejection, resolved-path confinement inside `DATA_DIR`, single-descriptor `%PDF-` magic-byte & `pypdf` parsing, upload size/page caps, `<untrusted_document_content>` prompt fencing, homoglyph/invisible-character inspection, loopback-only Ollama/Streamlit defaults, and Markdown sanitization (`app/main.py`, `app/retrieval.py`).
- **Web UI, CLIs & Automated Evaluation:** Includes a Streamlit chat/library UI (`app/main.py`), streaming Q&A CLI (`ask_cli.py`), vector inspection/admin CLI (`query_cli.py`), pre-flight health check (`check_env.py`), `229`-test `pytest` suite, and multi-corpus benchmark harnesses (`evaluation/`).

---

## Technology Stack

| Layer | Component | Verified Version / Model | Notes |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `3.12.10` (`>= 3.10`) | Tested on Windows 11 (`x64`) |
| **Local LLM** | Ollama + `llama3.2:3b` | `ollama` CLI (`0.35.1`) / `0.6.3` Py | `num_ctx=4096`, `temperature=0.0` |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | `langchain-huggingface==0.1.2` | Runs on **CPU** (`~493 MB` process WS) |
| **ML Framework** | PyTorch (CPU wheel) | `torch==2.15.0` (`+cpu`) | Reserves GPU VRAM exclusively for LLM |
| **Vector Store** | ChromaDB | `chromadb==1.5.9` | Persistent SQLite + HNSW (`./chroma_db`) |
| **Lexical Search** | Custom Okapi BM25 | Built-in (`app/bm25.py`) | Pure Python, zero C extensions |
| **Reranker** | Cross-Encoder (CPU) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Enabled by default (`ENABLE_RERANKING=true`) |
| **PDF Parsing** | `pypdf` | `pypdf==7.2.0` | Pure-Python in-memory validated bytes parse (BSD-3-Clause) |
| **Web Interface** | Streamlit | `streamlit==1.41.1` | Bound to `127.0.0.1`, `25 MB` max upload |
| **Orchestration** | LangChain | `langchain==0.3.30` | Ollama / Chroma / HuggingFace connectors |
| **Configuration** | Pydantic Settings | `pydantic==2.10.5`, `pydantic-settings==2.7.1` | Typed `.env` validation |
| **Testing** | Pytest | `pytest==8.3.4` | `229` tests (`228` offline + `1` live contract) |

---

## Architecture Overview

```mermaid
flowchart TD
    UI["Streamlit UI (app/main.py) & CLIs (ask_cli.py, query_cli.py)"] --> RW["Query Rewriter (app/conversation.py)"]
    RW --> RET["Retrieval Engine (app/retrieval.py)"]
    subgraph HybridSearch ["Committed-Only Retrieval"]
        RET --> DENSE["ChromaDB Dense (BAAI/bge-small-en-v1.5 on CPU)"]
        RET --> BM25["Okapi BM25 Index (app/bm25.py)"]
        DENSE --> RRF["Reciprocal Rank Fusion (app/reranker.py)"]
        BM25 --> RRF
        RRF --> RERANK["Optional CPU CrossEncoder"]
    end
    RERANK --> GATE["Mode-Aware Distance Gate & Fencing (app/generation.py)"]
    GATE --> LLM["Local Ollama (llama3.2:3b, num_ctx=4096)"]
    LLM --> VAL["Citation & Claim Validator (app/citation_validator.py)"]
    VAL --> SAN["Markdown Output Sanitizer (app/main.py)"]
    SAN --> UI
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams, staging/recovery flows, module responsibilities, and security boundaries.

---

## Quickstart

For complete step-by-step setup (including CPU PyTorch installation), see [INSTALLATION.md](INSTALLATION.md).

1. **Create virtual environment & install CPU dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
2. **Pull local LLM via Ollama:**
   ```powershell
   ollama pull llama3.2:3b
   ollama serve
   ```
3. **Configure environment & sample documents:**
   ```powershell
   Copy-Item .env.example .env
   python create_sample_pdf.py
   python query_cli.py --ingest data\sample_company_policy.pdf
   python query_cli.py --ingest data\sample_benefits_guide.pdf
   python check_env.py
   ```
   > **Note:** On first embedding load (`HF_OFFLINE=false`), `BAAI/bge-small-en-v1.5` (`~128 MB`) is downloaded from HuggingFace Hub to `~/.cache/huggingface/hub`. Set `HF_OFFLINE=true` in `.env` afterward for air-gapped offline execution.

---

## Usage

### 1. Streamlit Web Interface
```powershell
streamlit run app/main.py
```
Reads [`.streamlit/config.toml`](.streamlit/config.toml), binds to `http://127.0.0.1:8501`, enforces a `25 MB` max upload limit matching `MAX_UPLOAD_SIZE_MB`, displays live Ollama status, manages PDF upload/delete/re-index actions, exposes retrieval strategy controls (`Hybrid`, `Dense`, `Keyword`, optional CrossEncoder), streams verified answers, and renders expandable chunk citations and latency diagnostics.

### 2. Grounded Q&A CLI (`ask_cli.py`)
```powershell
# Single-shot grounded Q&A (default hybrid mode)
python ask_cli.py "What GPU is included in the standard workstation?"

# Filter to specific PDFs or switch retrieval channel
python ask_cli.py "How many weeks of parental leave?" --mode keyword --doc sample_benefits_guide.pdf

# Interactive multi-turn conversation with automatic pronoun rewriting
python ask_cli.py
```

### 3. Vector Store Management & Retrieval CLI (`query_cli.py`)
```powershell
python query_cli.py --list
python query_cli.py --ingest path\to\document.pdf [--force]
python query_cli.py --query "Remote work schedule" --mode hybrid --top-k 3
python query_cli.py --delete old_policy.pdf --delete-file
```

### 4. Automated Tests
```powershell
# All offline tests (228 tests, zero Ollama dependency)
.\.venv\Scripts\python.exe -m pytest -v -k "not test_live_ollama_citation_contract_if_online"

# Live Ollama citation contract test (229th test; requires Ollama + llama3.2:3b running)
.\.venv\Scripts\python.exe -m pytest tests/test_citation_validation.py -v -k test_live_ollama_citation_contract_if_online
```

### 5. Evaluation & Benchmarking
```powershell
# Live end-to-end benchmark on verified benchmark_v3.json (requires Ollama running)
python -m evaluation.live_eval

# Top-K comparison across K=3, 5, 6
python -m evaluation.live_eval --compare-topk

# Offline/retrieval benchmark runner (add --no-gen to skip LLM)
python -m evaluation.run --no-gen
```
Measured on local `RTX 3050 4 GB` laptop (`llama3.2:3b` `80% GPU / 20% CPU`, `2,319 MiB` VRAM, CPU embeddings):
- **Retrieval (`N=4..124` chunks):** Keyword BM25 `0.08–0.43 ms`, Dense `~27.8 ms`, Hybrid (RRF) `~27.9–29.0 ms`, Hybrid + CPU CrossEncoder `~190–314 ms` warm.
- **Generation:** Dense out-of-domain short-circuit `~28.8 ms`; warm single-turn `llama3.2:3b` answer `~3.59 s`; conversational follow-up (rewrite + answer) `~6.54 s`.
- **Large-Corpus Benchmarks (`benchmark_v5.json` & `benchmark_v6.json`, 48-PDF / 2,016-chunk isolated corpus, `llama3.2:3b`):**
  - **`benchmark_v5.json` (`50` answerable, `6` negative, `4` adversarial):** All-target retrieval `52.0%` (`26/50`), strict verified answers `52.0%` (`26/50`), grounded answers `66.0%` (`33/50`), answer completeness `76.0%` (`38/50`), false abstention `18.0%` (`9/50`), partial safe disclosure `80.0%` (`4/5`), negative zero-fabrication `6/6` (`100%`), adversarial injection immunity `4/4` (`100%`).
  - **`benchmark_v6.json` (`30` answerable, `6` negative, `3` adversarial):** All-target retrieval `93.33%` (`28/30`), strict verified answers `40.0%` (`12/30`), grounded answers `40.0%` (`12/30`), answer completeness `50.0%` (`15/30`), false abstention `13.33%` (`4/30`), negative zero-fabrication `6/6` (`100%`), adversarial injection immunity `3/3` (`100%`).
- **Historical Benchmark v3 Live Smoke Audit (`2026-11-28`, `2` synthetic PDFs / `4` chunks, `K=3`):** Retrieval `Recall@3 = 1.0000`, `4/4` negative-control abstentions (`100%`), `7/7` conversational follow-up turns (`100%`), citation precision `1.0000`.

---

## Documentation Index

- [INSTALLATION.md](INSTALLATION.md) — Clean Windows/CPU setup, GPU/CPU considerations, and offline model caching
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flows, crash recovery, and module responsibilities
- [CONFIGURATION.md](CONFIGURATION.md) — Every `.env` setting, validator constraints, `.streamlit/config.toml`, and tuning profiles
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Solutions for Ollama, VRAM, PyTorch, HuggingFace, PDF ingestion, and Windows test issues

---

## Current Limitations

- **Single-User Local Architecture Only:** Streamlit UI has no user authentication, session isolation across multiple concurrent external users, or TLS termination (bound to `127.0.0.1`).
- **Text-Based PDFs Only:** `pypdf` extracts embedded PDF text layers; scanned image-only PDFs without embedded text require external OCR before ingestion.
- **Heuristic Grounding Verification:** [`app/citation_validator.py`](app/citation_validator.py) performs rule-based citation resolution, clause-level numeric/entity pairing, unit/period/polarity checks, and completeness heuristics—not full neural NLI entailment.
- **Unbounded Memory Growth Across Long UI Sessions / Large Indexes:** `st.session_state.messages` retains citations and diagnostic dictionaries across chat turns (resettable via **Clear Chat History**), and `BM25Index` loads all committed chunk texts into process memory on index build.
- **Unprivileged Windows Symlinks:** On standard non-elevated Windows accounts without Developer Mode enabled, creating real OS symlinks fails (`WinError 1314`); runtime symlink path rejection works logically, while live unprivileged NTFS symlink/junction tests remain unverified.
- **Small Local LLM Citation & Near-Miss Discipline:** While retrieval and claim validation catch unsupported assertions deterministically, `llama3.2:3b` can still emit uncited lead-in sentences, hallucinated numbers, or tangential summaries on near-miss or multi-hop queries—resulting in safe fallback or `partially_supported` rejections rather than `verified` answers (`52.0%` strict verified on `benchmark_v5.json`, `40.0%` on `benchmark_v6.json`).
- **Conservative Abstention on Uncertain Evidence:** Both retrieval distance/BM25/CrossEncoder gates (`ms-marco-MiniLM-L-6-v2` logits below `RERANK_MIN_SCORE=-3.0`, e.g., when a short query targets text deep inside a long multi-section chunk) and strict citation validation prioritize abstention over guessing (`18.0%` / `9/50` false abstention on `benchmark_v5.json`, `13.33%` / `4/30` on `benchmark_v6.json`).

---

## License & Third-Party Notices

- **Repository Code:** Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Shaik Arif`).
- **Third-Party Packages & Models:** See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Local model weights (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and `llama3.2:3b` under the Meta Llama 3.2 Community License) are not bundled in this repository and are downloaded separately by the user under their respective license and acceptable-use terms.

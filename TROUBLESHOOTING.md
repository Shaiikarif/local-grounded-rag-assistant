# Troubleshooting Guide

Common operational, installation, GPU/VRAM, PDF ingestion, and Windows runtime issues with verified fixes.

---

## 1. Ollama Connectivity & Model Errors

### "Ollama Offline / Unreachable" in UI or `check_env.py`
- **Cause:** Ollama background service is not running, or `OLLAMA_BASE_URL` points to an unreachable port.
- **Fix:**
  1. Launch the Ollama desktop app or run `ollama serve` in a separate terminal.
  2. Confirm Ollama is listening on `127.0.0.1:11434`:
     ```powershell
     Invoke-RestMethod http://localhost:11434/api/tags
     ```

### `[FAIL] Configured model 'llama3.2:3b' not found in Ollama list`
- **Fix:** Pull the configured model:
  ```powershell
  ollama pull llama3.2:3b
  ```
  Or update `LLM_MODEL` in `.env` to match a model listed by `ollama list`.

### `Remote OLLAMA_BASE_URL host '...' is blocked while ALLOW_REMOTE_OLLAMA=False`
- **Cause:** Safety policy in [`app/config.py`](app/config.py) restricts Ollama calls to loopback (`localhost`, `127.0.0.1`, `::1`) unless explicitly permitted.
- **Fix:** Use `OLLAMA_BASE_URL=http://localhost:11434` for local inference, or set `ALLOW_REMOTE_OLLAMA=true` intentionally in `.env` if connecting to a trusted private host. Embedded URL credentials and `0.0.0.0` targets remain blocked.

---

## 2. Memory, RTX 3050 4 GB VRAM & Performance Issues

### Slow Multi-Minute First-Turn / Follow-Up Latency on 4 GB VRAM
- **Cause:** Setting `EMBEDDING_DEVICE=cuda` or mismatched `num_ctx` causes PyTorch embeddings and Ollama KV caches to compete inside `4096 MiB` VRAM, forcing Ollama to reload/spill layers onto CPU RAM.
- **Fix:** Ensure `.env` keeps:
  ```env
  EMBEDDING_DEVICE=cpu
  RERANKER_DEVICE=cpu
  OLLAMA_NUM_CTX=4096
  ```
  Run `ollama ps` during a query to confirm processor balance (typically `20%/80% CPU/GPU` using ~`2,319 MiB` VRAM on RTX 3050 4 GB for `llama3.2:3b`).

### Large PyTorch Download (>2 GB CUDA Wheels) During `pip install`
- **Fix:** Install the CPU PyTorch wheel first before `-r requirements.txt`:
  ```powershell
  pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```

### Cross-Encoder Reranker Falls Back to RRF Offline
- **Log:** `Could not load cross-encoder reranker 'cross-encoder/ms-marco-MiniLM-L-6-v2'... Will fallback to RRF hybrid ranking.`
- **Fix:** With internet access and `HF_OFFLINE=false`, run one reranked query (or `python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"`) to cache the `87.6 MB` model under `%USERPROFILE%\.cache\huggingface\hub`.

---

## 3. HuggingFace Offline & TLS / Proxy Errors

### Startup Hangs or Fails Reaching `huggingface.co` When Air-Gapped
- **Fix:** Once `BAAI/bge-small-en-v1.5` (`128.3 MB`) is cached in `%USERPROFILE%\.cache\huggingface\hub`, set:
  ```env
  HF_OFFLINE=true
  ```
  Run `python check_env.py` to confirm `[PASS] Embedding model 'BAAI/bge-small-en-v1.5' found in local cache`.

### `LangChainDeprecationWarning: The class HuggingFaceEmbeddings was deprecated...`
- **Cause:** `.venv` is missing `langchain-huggingface==0.1.2`, triggering fallback to `langchain-community`.
- **Fix:** Run `pip install langchain-huggingface==0.1.2` (included in [`requirements.txt`](requirements.txt)).

---

## 4. PDF Upload, Security Rejection & Recovery Issues

### `contains no readable text. It may be an image-only, scanned PDF, or corrupted file.`
- **Cause:** `pypdf` extracts embedded PDF text layers and does not include OCR.
- **Fix:** Run an OCR tool (e.g., `ocrmypdf` or Adobe OCR) to embed searchable text into the PDF before ingesting.

### `Unsafe document filename ... Windows reserved device names are not permitted`
- **Cause:** Filenames such as `CON.pdf`, `NUL.pdf`, `PRN.pdf`, `AUX.pdf`, `COM1.pdf`–`COM9.pdf`, or `LPT1.pdf`–`LPT9.pdf` are blocked by `validate_safe_filename()` because Windows resolves DOS device stems across extensions.
- **Fix:** Rename the PDF to a normal filename before uploading.

### `Document ... flagged as needing recovery` (`needs_recovery`)
- **Cause:** A prior initial upload terminated during ChromaDB embedding/insertion before reaching commit in `version_commits.json`. Partial staging chunks were automatically purged by `reconcile_document_versions()`.
- **Fix:** Re-upload via the UI or run `python query_cli.py --ingest data\<filename>.pdf --force`. If replacing an already-committed file crashed, the prior committed version stays intact automatically.

### `File '...pdf' exceeds maximum allowed limit of 25 MB` or `exceeding ... 200 pages`
- **Fix:** Split large PDFs or adjust `MAX_UPLOAD_SIZE_MB` (alongside `maxUploadSize` in `.streamlit/config.toml`) and `MAX_PDF_PAGES` in `.env`.

---

## 5. Testing & Windows Runtime Behavior

### Restricted Sandbox / Container Runs Stall After Pytest Output Completes
- **Observed Cause:** On Windows, heavy PyTorch/ChromaDB test runs exit cleanly on the native host (`exit code 0`), whereas restricted Windows AppContainer wrappers can stall tearing down native DLLs after `_PyImport_Cleanup()`.
- **Fix:** Always run `pytest` directly from a normal Windows terminal or virtual environment shell.

### Two `chroma_db` Directories (`chroma_db/` vs `data/chroma_db/`)
- **Explanation:** Active vector storage and `version_commits.json` live at the repository root configured by `CHROMA_DIR=chroma_db` (`./chroma_db`). Any leftover `data/chroma_db/chroma.sqlite3` inside `data/` is a dormant empty artifact; inspect `./chroma_db` for active embeddings.

### SQLite `PRAGMA foreign_key_check` Reports Two `segments` Rows (`collection`)
- **Meaning:** ChromaDB `1.5.9`'s internal SQLite migrations (`00002-segments.sqlite.sql` and `00009-segment-collection-not-null.sqlite.sql`) declare `segments.collection TEXT REFERENCES collection(id)` (singular `collection`), whereas the actual parent table is `collections` (plural). When `PRAGMA foreign_key_check` is run explicitly, SQLite flags both `segments` rows (`VECTOR` and `METADATA`) due to that upstream schema typo even when `segments.collection` matches `collections.id` cleanly. This does **not** indicate database corruption.

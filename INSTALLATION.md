# Installation Guide

This guide provides a reproducible, 100% local, zero-cost installation workflow tested on **Windows 11 (x64, Python `3.12.10`)** and targeting **Python `3.10`–`3.12`** on Windows. (macOS and Linux have not been tested in this release.)

---

## 1. Prerequisites

| Requirement | Verified Version / Minimum | Notes |
| :--- | :--- | :--- |
| **Python** | `3.10` – `3.12` (`3.12.10` tested) | Ensure Python is added to `PATH` during installation. |
| **Ollama** | `>= 0.35` (`0.35.1` tested) | Download from [ollama.com](https://ollama.com). Runs local LLM inference (`llama3.2:3b`). |
| **RAM** | `16 GB` recommended (`8 GB` min) | Python embedding + Streamlit process uses ~`500 MB` WS (`~1.6 GB` private commit); Ollama shares RAM if GPU VRAM < model+ctx size. |
| **GPU (Optional)** | NVIDIA `4 GB+` VRAM (e.g. RTX 3050 Laptop) | Ollama uses GPU + CPU split automatically (`llama3.2:3b` uses ~`2.3 GB` VRAM). Pure CPU systems work slower without code changes. |
| **Disk Space** | `~4.0 GB` free | `.venv` (`~1.60 GB`), `llama3.2:3b` GGUF (`~2.0 GB`), HuggingFace models (`~216 MB`). |

> [!IMPORTANT]
> **Why CPU PyTorch is required on 4 GB VRAM GPUs:** Installing default PyPI `torch` on Windows downloads ~`2.5+ GB` of CUDA binaries and encourages GPU contention. This application keeps `EMBEDDING_DEVICE=cpu` and `RERANKER_DEVICE=cpu` so PyTorch uses zero GPU VRAM, reserving the 4 GB GPU strictly for Ollama's `llama3.2:3b` weights and KV cache.

---

## 2. Step-by-Step Windows Installation

### Step 1: Clone or Open the Repository
```powershell
git clone <repository-url>
cd RAG
```

### Step 2: Create and Activate a Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

### Step 3: Install CPU-Only PyTorch First
Install the exact CPU wheel **before** installing `requirements.txt`:
```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```
Verify CPU PyTorch installation (`cuda_avail: False` is intentional):
```powershell
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

### Step 4: Install Application Dependencies
```powershell
pip install -r requirements.txt
pip check
```
Expected result: `No broken requirements found.`

*(Optional: If you intentionally have an `8 GB+` VRAM GPU and want CUDA PyTorch for embeddings instead of CPU, skip Step 3 and install the CUDA build matching your driver, then set `EMBEDDING_DEVICE=cuda` in `.env`.)*

---

## 3. Ollama Setup & Model Pull

1. **Install & launch Ollama:** Start the Ollama desktop application, or run the server manually in a separate terminal:
   ```powershell
   ollama serve
   ```
2. **Pull the default local model (`llama3.2:3b`, ~2.0 GB):**
   ```powershell
   ollama pull llama3.2:3b
   ```
3. Verify the model is registered locally:
   ```powershell
   ollama list
   ```

---

## 4. Environment Configuration & Sample Corpus Setup

Because runtime storage directories (`data/`, `chroma_db/`) and `.env` are excluded from Git via [`.gitignore`](.gitignore), initialize them cleanly on first setup:

```powershell
# 1. Create local .env from template
Copy-Item .env.example .env

# 2. Generate clean multi-page sample PDFs in ./data
python create_sample_pdf.py

# 3. Ingest sample PDFs into ./chroma_db
python query_cli.py --ingest data\sample_company_policy.pdf
python query_cli.py --ingest data\sample_benefits_guide.pdf
```

Expected output after ingestion: `query_cli.py --list` displays `sample_company_policy.pdf` (`2` pages, `2` chunks) and `sample_benefits_guide.pdf` (`2` pages, `2` chunks).

---

## 5. First-Run Pre-Flight Verification & Offline Mode

### First-Run Check (Downloads Embedding Model ~128 MB)
With Ollama running:
```powershell
python check_env.py
```
On the very first retrieval/ingestion run (`HF_OFFLINE=false`), `sentence-transformers` downloads `BAAI/bge-small-en-v1.5` (`128.27 MB`) into `%USERPROFILE%\.cache\huggingface\hub`.

If you enable Cross-Encoder reranking (`ENABLE_RERANKING=true`), the first reranked query also caches `cross-encoder/ms-marco-MiniLM-L-6-v2` (`87.56 MB`).

### Switching to Strictly Offline Operation
Once `BAAI/bge-small-en-v1.5` (and optionally the Cross-Encoder) is cached locally, set in `.env`:
```env
HF_OFFLINE=true
```
This exports `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` prior to loading HuggingFace libraries, eliminating startup network checks and TLS retries.

---

## 6. Running the Application & Test Suite

- **Web UI (localhost only):**
  ```powershell
  streamlit run app/main.py
  ```
  Opens at `http://127.0.0.1:8501`.
- **Interactive Q&A CLI:**
  ```powershell
  python ask_cli.py
  ```
- **Test Suite Verification (native host shell):**
  ```powershell
  python -m pytest -v -k "not test_live_ollama_citation_contract_if_online"
  python -m pytest tests/test_citation_validation.py -v -k test_live_ollama_citation_contract_if_online
  ```

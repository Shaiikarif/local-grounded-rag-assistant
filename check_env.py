"""Pre-flight environment, dependency, storage, embedding cache, and Ollama health check.

Run this script before starting Streamlit or running live evaluations to verify:
1. Compatible Python runtime (>= 3.10)
2. Core package imports (pypdf, ChromaDB, SentenceTransformers, Streamlit, LangChain)
3. Configuration & writable data/ChromaDB directories
4. Local HuggingFace embedding cache readiness (especially when HF_OFFLINE=true)
5. Running Ollama server and availability of configured LLM_MODEL
"""

import importlib
import logging
import sys
from pathlib import Path
import requests

# Configure logging to stdout so banners and status lines stay ordered cleanly
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("EnvCheck")


def _model_installed(target: str, installed_models: list[str]) -> bool:
    """Return True if exact Ollama model tag or unqualified name matches."""
    target_norm = target.strip().lower()
    for candidate in installed_models:
        cand_norm = candidate.strip().lower()
        if cand_norm == target_norm:
            return True
        if ":" not in target_norm and cand_norm.startswith(f"{target_norm}:"):
            return True
    return False


def run_checks() -> bool:
    """Execute all pre-flight checks and return True if primary checks pass."""
    all_passed = True
    print("\n" + "=" * 60, flush=True)
    print("      LOCAL RAG ASSISTANT: PRE-FLIGHT ENVIRONMENT CHECK", flush=True)
    print("=" * 60, flush=True)

    # 1. Python runtime
    py_version = sys.version.split()[0]
    logger.info("Python interpreter: %s (v%s)", sys.executable, py_version)
    if sys.version_info < (3, 10):
        logger.error("Python >= 3.10 is required. Found: %s", py_version)
        all_passed = False
    else:
        logger.info("[PASS] Python version compatible.")

    # 2. Core dependency imports
    required_modules = [
        ("pypdf", "pypdf"),
        ("chromadb", "chromadb"),
        ("sentence_transformers", "sentence-transformers"),
        ("streamlit", "streamlit"),
        ("langchain_ollama", "langchain-ollama"),
        ("langchain_chroma", "langchain-chroma"),
    ]
    for mod_name, pkg_label in required_modules:
        try:
            importlib.import_module(mod_name)
            logger.info("[PASS] Dependency available: %s", pkg_label)
        except Exception as exc:
            logger.error("[FAIL] Missing or broken dependency '%s': %s", pkg_label, exc)
            all_passed = False

    try:
        importlib.import_module("langchain_huggingface")
        logger.info("[PASS] Dependency available: langchain-huggingface (preferred)")
    except ImportError:
        logger.warning(
            "[WARN] 'langchain-huggingface' not installed; app will fall back to deprecated langchain-community."
        )

    # 3. Config, paths & ChromaDB status
    try:
        from app.config import settings
        from app.ingestion import list_indexed_documents

        data_dir = settings.get_data_path()
        chroma_dir = settings.get_chroma_path()
        indexed_docs = list_indexed_documents()
        logger.info("[PASS] Configuration loaded and validated cleanly.")
        logger.info("       Data Directory     : %s", data_dir)
        logger.info("       Chroma Directory   : %s (%d indexed doc(s))", chroma_dir, len(indexed_docs))
        logger.info(
            "       Retrieval / LLM    : mode=%s, top_k=%s, model=%s, num_ctx=%s",
            settings.RETRIEVAL_MODE,
            settings.RETRIEVAL_TOP_K,
            settings.LLM_MODEL,
            settings.OLLAMA_NUM_CTX,
        )
    except Exception as exc:
        logger.error("[FAIL] Failed to load config or inspect storage: %s", exc)
        return False

    # 4. HuggingFace local embedding model cache readiness
    if settings.EMBEDDING_PROVIDER == "huggingface":
        cache_root = Path.home() / ".cache" / "huggingface" / "hub"
        cache_dir_name = "models--" + settings.EMBEDDING_MODEL.replace("/", "--")
        is_cached = (cache_root / cache_dir_name).exists()
        if is_cached:
            logger.info("[PASS] Embedding model '%s' found in local cache.", settings.EMBEDDING_MODEL)
        elif settings.HF_OFFLINE:
            logger.error(
                "[FAIL] HF_OFFLINE=True but embedding model '%s' is not cached locally.",
                settings.EMBEDDING_MODEL,
            )
            all_passed = False
        else:
            logger.warning(
                "[WARN] Embedding model '%s' not yet cached locally; first run will download from HuggingFace.",
                settings.EMBEDDING_MODEL,
            )

    # 5. Ollama connectivity & configured model check
    ollama_url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    logger.info("Pinging Ollama server at: %s ...", ollama_url)
    try:
        response = requests.get(ollama_url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            logger.info("[PASS] Ollama server is running and responding.")
            logger.info("       Installed Ollama models: %s", models if models else "None found")

            target = settings.LLM_MODEL
            if _model_installed(target, models):
                logger.info("[PASS] Configured model '%s' is present in Ollama.", target)
            else:
                logger.error("[FAIL] Configured model '%s' not found in Ollama list.", target)
                logger.error("       Run: ollama pull %s (or update LLM_MODEL in .env)", target)
                all_passed = False
        else:
            logger.error("[FAIL] Ollama returned HTTP status %s.", response.status_code)
            all_passed = False
    except requests.exceptions.ConnectionError:
        logger.error("[FAIL] Could not connect to Ollama at %s", settings.OLLAMA_BASE_URL)
        logger.error("       Start the Ollama desktop app or run 'ollama serve' in a terminal.")
        all_passed = False
    except Exception as exc:
        logger.error("[FAIL] Unexpected error while pinging Ollama: %s", exc)
        all_passed = False

    print("=" * 60, flush=True)
    if all_passed:
        logger.info("Summary: All pre-flight checks PASSED! Ready to launch Streamlit UI or CLIs.")
    else:
        logger.warning("Summary: One or more pre-flight checks FAILED above.")
    print("=" * 60 + "\n", flush=True)
    return all_passed


if __name__ == "__main__":
    success = run_checks()
    sys.exit(0 if success else 1)

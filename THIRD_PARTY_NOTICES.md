# Third-Party Notices

This repository's original source code is licensed under the MIT License (see [LICENSE](LICENSE)). The MIT License applies only to original files in this repository and does not supersede or alter the license terms of third-party Python dependencies or external AI models.

## 1. Python Dependencies (`requirements.txt`)

| Package | Pinned Version | License |
|---|---|---|
| `pypdf` | `7.2.0` | BSD-3-Clause |
| `torch` | `2.15.0` | BSD-3-Clause / Apache-2.0 WITH LLVM-exception |
| `transformers` | `4.57.6` | Apache-2.0 |
| `huggingface-hub` | `0.36.2` | Apache-2.0 |
| `sentence-transformers` | `3.3.1` | Apache-2.0 |
| `numpy` | `2.5.4` | BSD-3-Clause (with 0BSD, MIT, Zlib components) |
| `langchain` | `0.3.30` | MIT |
| `langchain-core` | `0.3.86` | MIT |
| `langchain-community` | `0.3.27` | MIT |
| `langchain-text-splitters` | `0.3.11` | MIT |
| `langchain-chroma` | `0.2.6` | MIT |
| `langchain-ollama` | `0.3.10` | MIT |
| `langchain-huggingface` | `0.1.2` | MIT |
| `ollama` | `0.6.3` | MIT |
| `chromadb` | `1.5.9` | Apache-2.0 |
| `streamlit` | `1.41.1` | Apache-2.0 |
| `pydantic` | `2.10.5` | MIT |
| `pydantic-settings` | `2.7.1` | MIT |
| `requests` | `2.32.3` | Apache-2.0 |
| `pytest` | `8.3.4` | MIT |

> **Note:** `pymupdf` (AGPL-3.0) was removed prior to public release and replaced with `pypdf` (`7.2.0`, BSD-3-Clause).

## 2. External Local Models (Not Bundled or Redistributed)

This repository does **not** bundle, host, or redistribute any model weights. Users download and run model weights separately at runtime via HuggingFace Hub and Ollama, and remain responsible for reviewing and complying with each model's license and acceptable-use terms before use or deployment:

| Model / Resource | Role | License | Official Reference & Attribution Links |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | Dense passage/query embeddings | MIT | Model Card: [https://huggingface.co/BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Optional CPU Cross-Encoder reranker | Apache-2.0 | Model Card: [https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) |
| `llama3.2:3b` (via Ollama) | Default local generation, query rewriting, and query decomposition LLM | Meta Llama 3.2 Community License (custom non-OSI commercial/community license; subject to Meta Acceptable Use Policy and 700M MAU threshold) | Ollama Library: [https://ollama.com/library/llama3.2](https://ollama.com/library/llama3.2)<br>HuggingFace Model Card: [https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)<br>License: [https://www.llama.com/llama3_2/license/](https://www.llama.com/llama3_2/license/)<br>Acceptable Use Policy: [https://www.llama.com/llama3_2/use-policy/](https://www.llama.com/llama3_2/use-policy/) |

"""Conversational memory and query rewriting module.

Transforms conversational follow-up questions into standalone search queries
using a sliding window of recent chat history, while ensuring previous assistant
answers are never treated as verified document evidence.
"""

import re
from typing import Any, Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.config import settings, validate_ollama_url
from app.utils import setup_logger

logger = setup_logger("Conversation")

REWRITE_SYSTEM_PROMPT = """You are a precise search query reformulation assistant.
Given the recent conversation history and a follow-up user question, rewrite the question into a single, standalone search query suitable for document retrieval.

Rules:
1. Resolve pronouns and implicit references (e.g. "it", "she", "they", "her role", "that policy", "how many days?") using specific named entities from the chat history.
2. Preserve the exact interrogative word and requested information target from the follow-up (e.g., preserve "Where", "Who", "When", "How much", "Within how many hours", "Which body"). NEVER turn a "Where..." question into a "What items..." question.
   - Example: Follow-up "Where must they be logged and audited?" after discussing open-weight AI models -> "Where must open-weight AI models be logged and audited?"
3. If the question is already fully self-contained and specific, return it completely unchanged.
4. Do NOT answer the question.
5. Do NOT invent or assume facts, names, or numbers not explicitly stated in the chat history.
6. If the reference is ambiguous or unknown, retain the original user question.
7. Output ONLY the standalone search query. Do NOT add prefixes like "Rewritten query:", quotation marks, or explanations.
"""

REWRITE_USER_PROMPT = """Conversation History:
{history}

Follow-up Question: {question}

Standalone Search Query:"""


def format_chat_history(
    messages: List[Dict[str, Any]],
    max_turns: Optional[int] = None,
) -> str:
    """Format recent user and assistant messages into a compact sliding-window history string.

    Args:
        messages: List of message dictionaries containing 'role' and 'content'.
        max_turns: Number of recent conversational turns (user+assistant pairs) to retain.

    Returns:
        Formatted multi-line conversation string.
    """
    if not messages:
        return ""

    turns = max_turns if max_turns is not None else settings.MAX_CHAT_HISTORY_TURNS
    # Each turn is up to 2 messages (user + assistant)
    window_size = turns * 2
    recent_messages = messages[-window_size:]

    history_lines: List[str] = []
    for msg in recent_messages:
        role = msg.get("role", "")
        content = msg.get("content", "").strip()
        if not content:
            continue

        if role == "user":
            history_lines.append(f"User: {content}")
        elif role == "assistant":
            # Compact assistant content to first 200 chars to avoid prompt bloat while preserving key entities
            compact_assistant = content.splitlines()[0] if content.splitlines() else content
            if len(compact_assistant) > 200:
                compact_assistant = compact_assistant[:200] + "..."
            history_lines.append(f"Assistant: {compact_assistant}")

    return "\n".join(history_lines)


def get_rewriter_llm() -> ChatOllama:
    """Instantiate a ChatOllama client configured for fast query rewriting."""
    safe_base_url = validate_ollama_url(
        settings.OLLAMA_BASE_URL,
        allow_remote=settings.ALLOW_REMOTE_OLLAMA,
    )
    return ChatOllama(
        model=settings.LLM_MODEL,
        base_url=safe_base_url,
        temperature=0.0,
        num_ctx=settings.OLLAMA_NUM_CTX,  # Align with generator num_ctx to avoid Ollama runner reloads on 4GB VRAM
        sync_client_kwargs={"timeout": settings.REWRITE_TIMEOUT_SECONDS},
    )


def clean_rewritten_query(raw_text: str, fallback_query: str) -> str:
    """Sanitize the output of the query rewriting LLM."""
    if not raw_text:
        return fallback_query

    cleaned = raw_text.strip()
    # Remove surrounding single or double quotes
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1].strip()

    # Strip conversational prefixes if the LLM hallucinated a preamble
    prefixes_to_strip = [
        r"^standalone search query:\s*",
        r"^rewritten query:\s*",
        r"^search query:\s*",
        r"^query:\s*",
    ]
    for pattern in prefixes_to_strip:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()

    # If output is too short, empty, or excessively long (monologue), fall back safely
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 300:
        logger.warning("Rewritten query '%s' deemed invalid. Falling back to original: '%s'", cleaned, fallback_query)
        return fallback_query

    return cleaned


def rewrite_query_for_retrieval(
    query: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    max_turns: Optional[int] = None,
) -> str:
    """Reformulate a user query into a standalone retrieval query using conversational context.

    If rewriting is disabled, chat history is empty, or an error occurs, the original
    query is returned safely without raising exceptions.

    Args:
        query: The latest user question.
        chat_history: List of prior message dicts in session state.
        max_turns: Maximum conversation turns to consider.

    Returns:
        Standalone search query string.
    """
    clean_original = query.strip()
    if not clean_original:
        return query

    # Fast path 1: Rewriting disabled via config
    if not settings.ENABLE_QUERY_REWRITING:
        logger.debug("Query rewriting is disabled in settings. Using original query.")
        return clean_original

    # Fast path 2: No conversation history exists (first turn)
    if not chat_history:
        logger.debug("Chat history is empty. Skipping rewriting for first turn.")
        return clean_original

    # Filter to ensure there is at least one prior user message
    has_prior_user = any(m.get("role") == "user" for m in chat_history)
    if not has_prior_user:
        return clean_original

    formatted_history = format_chat_history(chat_history, max_turns=max_turns)
    if not formatted_history:
        return clean_original

    prompt = ChatPromptTemplate.from_messages([
        ("system", REWRITE_SYSTEM_PROMPT),
        ("human", REWRITE_USER_PROMPT),
    ])

    chain = prompt | get_rewriter_llm()

    try:
        logger.info("Rewriting follow-up query '%s' with %d history turns...", clean_original, max_turns or settings.MAX_CHAT_HISTORY_TURNS)
        response = chain.invoke(
            {"history": formatted_history, "question": clean_original},
        )
        raw_output = response.content if hasattr(response, "content") else str(response)
        rewritten = clean_rewritten_query(raw_output, clean_original)

        if rewritten.lower() != clean_original.lower():
            logger.info("Successfully reformulated query: '%s' -> '%s'", clean_original, rewritten)
        else:
            logger.debug("Query was already standalone: '%s'", clean_original)

        return rewritten
    except Exception as exc:
        logger.warning("Query rewriting failed or timed out: %s. Falling back to original query.", exc)
        return clean_original

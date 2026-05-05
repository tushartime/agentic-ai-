"""Chat model factory with provider-aware fallback and rate-limit handling."""

from __future__ import annotations

import os
from typing import Iterable

from langchain_core.messages import BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

_OPENROUTER_FREE_MODELS = [
    "meta-llama/llama-3.2-3b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
    "google/gemma-3-27b-it:free",
]


def _selected_provider() -> str:
    return os.environ.get("LLM_PROVIDER", "openrouter").strip().lower()


def _is_rate_limited(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("rate limit", "429", "too many requests", "quota", "free-tier", "free tier")
    )


def _build_openrouter_model(model_name: str) -> ChatOpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/local/newsletter-agent",
            "X-Title": "Newsletter Agent",
        },
        temperature=0.35,
        timeout=120.0,
    )


def get_chat_model() -> BaseChatModel:
    """Return the configured chat model for the chosen provider."""
    provider = _selected_provider()
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.35,
            timeout=120,
        )
    if provider == "claude":
        api_key = os.environ.get("CLAUDE_API_KEY")
        if not api_key:
            raise RuntimeError("CLAUDE_API_KEY is not set")
        model = os.environ.get("CLAUDE_MODEL", "claude-3-5-sonnet-latest")
        return ChatAnthropic(
            model=model,
            anthropic_api_key=api_key,
            temperature=0.35,
            timeout=120.0,
        )

    model = os.environ.get("OPENROUTER_MODEL", _OPENROUTER_FREE_MODELS[0])
    return _build_openrouter_model(model)


def invoke_chat_with_resilience(messages: Iterable[BaseMessage]) -> BaseMessage:
    """Invoke current model and gracefully rotate OpenRouter free models on 429/quota errors."""
    provider = _selected_provider()
    if provider != "openrouter":
        llm = get_chat_model()
        return llm.invoke(list(messages))

    configured = os.environ.get("OPENROUTER_MODEL", _OPENROUTER_FREE_MODELS[0])
    candidates = [configured] + [m for m in _OPENROUTER_FREE_MODELS if m != configured]
    last_exc: Exception | None = None

    for model_name in candidates:
        llm = _build_openrouter_model(model_name)
        try:
            return llm.invoke(list(messages))
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_rate_limited(exc):
                continue
            raise RuntimeError(f"OpenRouter call failed for model '{model_name}': {exc}") from exc

    raise RuntimeError(
        "OpenRouter free-tier models are currently rate-limited/quota-blocked. "
        "Please retry later or switch provider with your own API key."
    ) from last_exc

"""Creates the chat model. Change LLM_PROVIDER in .env to switch."""
from __future__ import annotations

import os

from langchain_core.rate_limiters import InMemoryRateLimiter

from . import config


class SetupError(Exception):
    """Something is missing in .env. The message tells the user what to do."""


def build_model(provider: str | None = None, model: str | None = None):
    provider = provider or config.LLM_PROVIDER
    model = model or (config.LLM_MODEL if provider == config.LLM_PROVIDER else config.DEFAULT_MODELS.get(provider))
    limiter = InMemoryRateLimiter(requests_per_second=config.LLM_RPM / 60, max_bucket_size=3)
    if provider == "gemini":
        key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not key:
            raise SetupError("GOOGLE_API_KEY is empty. Get a free key at https://aistudio.google.com/apikey and put it in the .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        # No temperature: newer Gemini models no longer want sampling settings.
        return ChatGoogleGenerativeAI(model=model, google_api_key=key, rate_limiter=limiter, max_retries=3, timeout=60)
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise SetupError("GROQ_API_KEY is empty. Get a free key at https://console.groq.com/keys and put it in the .env file.")
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, api_key=key, temperature=0, rate_limiter=limiter, max_retries=3, timeout=60)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=0, num_ctx=16384)
    raise SetupError(f"LLM_PROVIDER is '{provider}'. Use gemini, groq or ollama.")


def explain_error(e: Exception) -> str:
    text = str(e)
    if isinstance(e, SetupError):
        return text
    low = text.lower()
    if "429" in text or "quota" in low or "rate limit" in low or "resource_exhausted" in low:
        return "The free LLM limit is reached. Wait a minute and press Try again. If it keeps failing, the daily limit is used up: switch LLM_PROVIDER in .env."
    if "api key" in low or "api_key" in low or "401" in text or "403" in text:
        return "The LLM refused the API key. Check the key in your .env file."
    if "connect" in low:
        return "Cannot reach the LLM. Check your internet connection, or start Ollama if you use it."
    return f"This step failed: {type(e).__name__}: {text[:300]}"

"""Creates the chat model. Switch providers with LLM_PROVIDER in .env."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings


def get_llm(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider.lower()
    model = settings.model_name()
    temp = settings.temperature

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temp, max_retries=3)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temp, max_retries=3)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=temp)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temp, max_retries=3)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temp, max_retries=3)

    raise ValueError(
        f"Unknown LLM_PROVIDER '{settings.llm_provider}'. "
        "Use one of: groq, google, ollama, openai, anthropic."
    )

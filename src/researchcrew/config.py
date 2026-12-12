"""Settings, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",  # Groq retired llama-3.3-70b-versatile in Aug 2026
    "google": "gemini-2.5-flash",
    "ollama": "qwen2.5:7b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2")))

    max_sub_questions: int = field(default_factory=lambda: _int("MAX_SUB_QUESTIONS", 4))
    max_revisions: int = field(default_factory=lambda: _int("MAX_REVISIONS", 2))
    approve_score: int = field(default_factory=lambda: _int("APPROVE_SCORE", 8))
    docs_per_question: int = field(default_factory=lambda: _int("DOCS_PER_QUESTION", 4))
    web_results_per_question: int = field(default_factory=lambda: _int("WEB_RESULTS_PER_QUESTION", 3))
    use_web_search: bool = field(default_factory=lambda: _bool("USE_WEB_SEARCH", True))
    min_doc_relevance: float = field(default_factory=lambda: float(os.getenv("MIN_DOC_RELEVANCE", "0.25")))

    chroma_dir: Path = field(default_factory=lambda: Path(os.getenv("CHROMA_DIR", ".chroma")))
    collection_name: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "researchcrew_docs"))
    reports_dir: Path = field(default_factory=lambda: Path(os.getenv("REPORTS_DIR", "reports")))

    def model_name(self) -> str:
        return self.llm_model or DEFAULT_MODELS.get(self.llm_provider, "")

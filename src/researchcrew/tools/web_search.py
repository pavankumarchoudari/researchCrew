"""Web search: Tavily if TAVILY_API_KEY is set (better for LLMs), otherwise DuckDuckGo (no key)."""

from __future__ import annotations

import logging
import os
from typing import Callable

log = logging.getLogger(__name__)

WebSearch = Callable[[str, int], list[dict]]


def tavily_search(query: str, k: int) -> list[dict]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    res = client.search(query=query, max_results=k)
    return [
        {"title": r.get("title", ""), "location": r.get("url", ""), "snippet": r.get("content", "")}
        for r in res.get("results", [])
    ]


def duckduckgo_search(query: str, k: int) -> list[dict]:
    from ddgs import DDGS

    return [
        {"title": r.get("title", ""), "location": r.get("href", ""), "snippet": r.get("body", "")}
        for r in DDGS().text(query, max_results=k)
    ]


def web_search(query: str, k: int) -> list[dict]:
    """Never raises: a failed search returns [] so one bad request can't crash the whole run."""
    backend = tavily_search if os.getenv("TAVILY_API_KEY") else duckduckgo_search
    try:
        return [r for r in backend(query, k) if r["snippet"]][:k]
    except Exception as exc:  # network errors, rate limits, missing package
        log.warning("Web search failed for %r: %s", query, exc)
        return []

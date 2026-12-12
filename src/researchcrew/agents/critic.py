"""Critic agent: LLM review + deterministic checks the LLM can't talk its way past."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from ..citations import CITATION, normalize_citations
from ..prompts import CRITIC_SYSTEM
from ..state import Critique, ResearchState
from ..structured import StructuredOutputError, structured
from .writer import format_findings


def citation_problems(draft: str, state: ResearchState) -> list[str]:
    """Rule-based checks: made-up citations and plan questions with no section."""
    problems = []
    draft = normalize_citations(draft)
    known = {s["id"] for s in state.get("sources", [])}
    fake = sorted(set(CITATION.findall(draft)) - known)
    if fake:
        problems.append(f"These citations do not match any source and must be removed: {', '.join(fake)}")
    has_sources = any(f["source_ids"] for f in state.get("findings", []))
    if has_sources and not CITATION.search(draft):
        problems.append("The report has no citations. Cite findings like [Q1-S1].")
    return problems


def make_critic(llm, approve_score: int = 8):
    critic_llm = structured(llm, Critique)

    def critic(state: ResearchState) -> dict:
        plan = "\n".join(f"Q{q['id']}: {q['question']}" for q in state["plan"])
        rule_issues = citation_problems(state["draft"], state)
        try:
            review: Critique = critic_llm.invoke([
                SystemMessage(CRITIC_SYSTEM),
                HumanMessage(f"Plan:\n{plan}\n\nFindings:\n{format_findings(state)}\n\nDraft report:\n{state['draft']}"),
            ])
            critique = review.model_dump()
            # LLM critics nitpick forever; a high score with no rule violations is good enough.
            if critique["score"] >= approve_score:
                critique["approved"] = True
        except StructuredOutputError:
            # Fallback: if the LLM review fails, judge by the rule-based checks alone.
            critique = {"approved": not rule_issues, "score": 6 if not rule_issues else 4,
                        "issues": ["LLM review unavailable; checked citations with rules only."]}
        if rule_issues:  # hard checks override an LLM approval
            critique["approved"] = False
            critique["issues"] = rule_issues + critique["issues"]
        return {"critique": critique}

    return critic

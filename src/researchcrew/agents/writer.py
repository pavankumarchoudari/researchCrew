"""Writer agent: findings -> Markdown report. Revises using the Critic's issues."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from ..citations import normalize_citations
from ..prompts import WRITER_SYSTEM
from ..state import ResearchState


def format_findings(state: ResearchState) -> str:
    findings = sorted(state.get("findings", []), key=lambda f: f["question_id"])
    return "\n\n".join(
        f"[Q{f['question_id']}] {f['question']}\n(confidence: {f['confidence']})\n{f['summary']}"
        for f in findings
    )


def make_writer(llm):
    def writer(state: ResearchState) -> dict:
        request = f"Topic: {state['topic']}\n\nFindings:\n{format_findings(state)}"
        critique = state.get("critique")
        if critique and not critique.get("approved") and state.get("draft"):
            issues = "\n".join(f"- {i}" for i in critique.get("issues", []))
            request += f"\n\nYour previous draft:\n{state['draft']}\n\nFix these issues from the reviewer:\n{issues}"

        reply = llm.invoke([SystemMessage(WRITER_SYSTEM), HumanMessage(request)])
        return {"draft": normalize_citations(str(reply.content)).strip(), "revision": state.get("revision", 0) + 1}

    return writer

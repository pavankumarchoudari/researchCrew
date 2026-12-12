"""Wires the agents into a LangGraph workflow.

planner -> human_review -(Send x N)-> researcher -> writer -> critic -(loop)-> finalize
"""

from __future__ import annotations

import time
from functools import wraps

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .agents.critic import make_critic
from .citations import find_citations
from .agents.planner import make_planner
from .agents.researcher import make_researcher
from .agents.writer import make_writer
from .config import Settings
from .state import ResearchState


def traced(name: str, fn, llm_calls: int = 1):
    """Record how long each node takes and how many LLM calls it makes (used later for evaluation)."""

    @wraps(fn)
    def wrapper(state):
        start = time.perf_counter()
        result = fn(state)
        calls = llm_calls
        note = ""
        if isinstance(result, dict):
            calls = result.pop("_llm_calls", llm_calls)
            if name == "researcher":
                note = f"Q{state['sub_question']['id']}"
            event = {"node": name, "seconds": round(time.perf_counter() - start, 3),
                     "llm_calls": calls, "note": note}
            result = {**result, "trace": [event]}
        return result

    return wrapper


def make_human_review(auto_approve: bool):
    def human_review(state: ResearchState) -> Command:
        plan = state["plan"]
        if auto_approve:
            decision = {"approved": True}
        else:
            # Pauses the graph. The UI/CLI shows the plan and resumes with Command(resume=decision).
            decision = interrupt({"topic": state["topic"], "plan": plan})

        if not decision.get("approved"):
            return Command(goto="planner", update={"plan_feedback": decision.get("feedback", "")})

        if decision.get("plan"):  # user edited the questions directly
            plan = [{"id": i, "question": q.strip(), "rationale": ""}
                    for i, q in enumerate(decision["plan"], start=1) if q.strip()]

        # Fan out: one researcher per sub-question, run in parallel.
        return Command(
            goto=[Send("researcher", {"topic": state["topic"], "sub_question": q}) for q in plan],
            update={"plan": plan},
        )

    return human_review


def _source_order(s: dict) -> tuple[int, int]:
    q, n = s["id"][1:].split("-S")
    return int(q), int(n)


def source_lines(sources: list[dict]) -> list[str]:
    """One line per distinct passage; researchers often retrieve the same chunk under different IDs."""
    groups: dict[tuple[str, str], list[str]] = {}
    for s in sources:
        groups.setdefault((s["title"], s["location"]), []).append(s["id"])
    lines = []
    for (title, location), ids in groups.items():
        label = "".join(f"[{i}]" for i in ids)
        if location.startswith("http"):
            lines.append(f"- **{label}** [{title}]({location})")
        else:
            lines.append(f"- **{label}** {title} — `{location}`")
    return lines


def finalize(state: ResearchState) -> dict:
    report = state["draft"]
    cited = set(find_citations(report))
    sources = sorted((s for s in state.get("sources", []) if s["id"] in cited), key=_source_order)
    if sources:
        report += "\n\n## Sources\n" + "\n".join(source_lines(sources))

    critique = state.get("critique") or {}
    if not critique.get("approved"):
        issues = "; ".join(critique.get("issues", [])) or "not reviewed"
        report += (f"\n\n> **Reviewer note:** revision limit reached before full approval. "
                   f"Open issues: {issues}")
    return {"final_report": report}


def build_graph(llm, retriever=None, web_search=None, settings: Settings | None = None,
                checkpointer=None, auto_approve: bool = False):
    settings = settings or Settings()

    def route_after_critic(state: ResearchState) -> str:
        if state["critique"].get("approved") or state.get("revision", 0) > settings.max_revisions:
            return "finalize"
        return "writer"

    g = StateGraph(ResearchState)
    g.add_node("planner", traced("planner", make_planner(llm, settings.max_sub_questions)))
    g.add_node("human_review", make_human_review(auto_approve), destinations=("planner", "researcher"))
    g.add_node("researcher", traced("researcher", make_researcher(
        llm, retriever, web_search, settings.docs_per_question,
        settings.web_results_per_question, settings.use_web_search)))
    g.add_node("writer", traced("writer", make_writer(llm)))
    g.add_node("critic", traced("critic", make_critic(llm, settings.approve_score)))
    g.add_node("finalize", traced("finalize", finalize, llm_calls=0))

    g.add_edge(START, "planner")
    g.add_edge("planner", "human_review")
    g.add_edge("researcher", "writer")   # writer waits until ALL parallel researchers finish
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, ["writer", "finalize"])
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver())

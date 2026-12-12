"""Planner agent: topic -> list of sub-questions."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from ..prompts import PLANNER_SYSTEM
from ..structured import structured
from ..state import ResearchPlan, ResearchState


def make_planner(llm, max_sub_questions: int):
    planner_llm = structured(llm, ResearchPlan)

    def planner(state: ResearchState) -> dict:
        request = f"Topic: {state['topic']}"
        if state.get("plan_feedback"):
            previous = "\n".join(f"- {q['question']}" for q in state.get("plan", []))
            request += (
                f"\n\nYour previous plan was:\n{previous}\n"
                f"The user rejected it with this feedback: {state['plan_feedback']}\n"
                "Write an improved plan."
            )
        plan: ResearchPlan = planner_llm.invoke([
            SystemMessage(PLANNER_SYSTEM.format(max_q=max_sub_questions)),
            HumanMessage(request),
        ])
        questions = [q for q in plan.sub_questions if q.question.strip()][:max_sub_questions]
        if not questions:  # guardrail: never continue with an empty plan
            questions = [_fallback(state["topic"])]
        return {
            "plan": [{"id": i, "question": q.question.strip(), "rationale": q.rationale}
                     for i, q in enumerate(questions, start=1)],
            "plan_attempts": state.get("plan_attempts", 0) + 1,
        }

    return planner


def _fallback(topic: str):
    from ..state import SubQuestion

    return SubQuestion(question=topic, rationale="Fallback: planner returned no questions")

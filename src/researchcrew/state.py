"""Graph state and the structured outputs each agent must return.

State values are plain dicts so checkpoints serialize cleanly.
Pydantic models are used only to force the LLM into a fixed schema.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


# ---------- LLM output schemas ----------

class SubQuestion(BaseModel):
    question: str = Field(description="A focused, answerable research question")
    rationale: str = Field(default="", description="Why this question matters for the topic")


class ResearchPlan(BaseModel):
    sub_questions: list[SubQuestion] = Field(description="Sub-questions that together cover the topic")


class FindingDraft(BaseModel):
    summary: str = Field(description="Answer to the question using ONLY the given sources, citing them like [Q1-S2]")
    source_ids: list[str] = Field(default_factory=list, description="IDs of the sources actually used")
    confidence: Literal["high", "medium", "low"] = "medium"


class Critique(BaseModel):
    approved: bool = Field(description="True if the report is ready to publish")
    score: int = Field(ge=1, le=10, description="Overall quality from 1 to 10")
    issues: list[str] = Field(default_factory=list, description="Specific problems the writer must fix")


# ---------- Graph state ----------

class Source(TypedDict):
    id: str          # e.g. "Q2-S1"
    kind: str        # "doc" or "web"
    title: str
    location: str    # file path or URL
    snippet: str


class Finding(TypedDict):
    question_id: int
    question: str
    summary: str
    source_ids: list[str]
    confidence: str


class TraceEvent(TypedDict):
    node: str
    seconds: float
    llm_calls: int
    note: str


class ResearchState(TypedDict, total=False):
    topic: str
    plan: list[dict]                 # [{"id": 1, "question": ..., "rationale": ...}]
    plan_feedback: str
    plan_attempts: int
    findings: Annotated[list[Finding], operator.add]   # filled in parallel by researchers
    sources: Annotated[list[Source], operator.add]
    draft: str
    critique: dict
    revision: int
    final_report: str
    trace: Annotated[list[TraceEvent], operator.add]


class ResearcherInput(TypedDict):
    """What each parallel researcher receives via Send()."""
    topic: str
    sub_question: dict

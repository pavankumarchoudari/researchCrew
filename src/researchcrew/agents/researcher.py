"""Researcher agent: answers ONE sub-question from local docs + web. Many run in parallel."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from ..citations import normalize_citations, normalize_id
from ..prompts import RESEARCHER_SYSTEM
from ..state import FindingDraft, ResearcherInput
from ..structured import StructuredOutputError, structured


def make_researcher(llm, retriever, web_search, docs_k: int, web_k: int, use_web: bool):
    researcher_llm = structured(llm, FindingDraft)

    def researcher(inp: ResearcherInput) -> dict:
        q = inp["sub_question"]
        qid, question = q["id"], q["question"]

        hits = [("doc", h) for h in (retriever.search(question, docs_k) if retriever else [])]
        if use_web and web_search:
            hits += [("web", h) for h in web_search(f"{inp['topic']}: {question}", web_k)]

        sources = [
            {"id": f"Q{qid}-S{n}", "kind": kind, "title": h.get("title") or "Untitled",
             "location": h.get("location", ""), "snippet": h["snippet"][:1500]}
            for n, (kind, h) in enumerate(hits, start=1)
        ]

        if not sources:  # guardrail: no evidence -> say so, don't let the LLM guess
            finding = {"question_id": qid, "question": question, "source_ids": [], "confidence": "low",
                       "summary": "No relevant sources were found for this question."}
            return {"findings": [finding], "sources": [], "_llm_calls": 0}

        context = "\n\n".join(f"[{s['id']}] {s['title']} ({s['location']})\n{s['snippet']}" for s in sources)
        try:
            draft: FindingDraft = researcher_llm.invoke([
                SystemMessage(RESEARCHER_SYSTEM),
                HumanMessage(f"Sub-question [Q{qid}]: {question}\n\nSources:\n{context}"),
            ])
        except StructuredOutputError:  # one failed researcher must not sink the whole report
            finding = {"question_id": qid, "question": question, "source_ids": [], "confidence": "low",
                       "summary": "The model could not summarise the sources for this question."}
            return {"findings": [finding], "sources": [], "_llm_calls": 1}

        # guardrail: keep only citations to sources this researcher was actually given
        valid = {s["id"] for s in sources}
        text = normalize_citations(draft.summary)   # [Q1‑S1] (odd hyphen) -> [Q1-S1]
        cited = {normalize_id(i) for i in draft.source_ids} | set(re.findall(r"\[(Q\d+-S\d+)\]", text))
        used = sorted(cited & valid, key=lambda x: int(x.split("-S")[1]))
        summary = re.sub(r"\[(Q\d+-S\d+)\]", lambda m: m.group(0) if m.group(1) in valid else "", text)

        finding = {"question_id": qid, "question": question, "summary": summary.strip(),
                   "source_ids": used, "confidence": draft.confidence}
        return {"findings": [finding], "sources": [s for s in sources if s["id"] in used], "_llm_calls": 1}

    return researcher

"""Citations written with look-alike hyphens must still be recognised (real bug seen with gpt-oss on Groq)."""

from researchcrew.agents.critic import citation_problems
from researchcrew.agents.researcher import make_researcher
from researchcrew.citations import find_citations, normalize_citations, normalize_id
from researchcrew.config import Settings
from researchcrew.graph import build_graph
from researchcrew.state import Critique, FindingDraft
from tests.fakes import FakeLLM, FakeRetriever

NB = "‑"  # non-breaking hyphen, as in the real report: [Q1‑S1]


def test_normalizes_lookalike_hyphens_and_lists():
    assert normalize_citations(f"A [Q1{NB}S1][Q4–S3].") == "A [Q1-S1][Q4-S3]."
    assert normalize_citations("B [Q2-S1, Q2—S4; Q3-S2]") == "B [Q2-S1][Q2-S4][Q3-S2]"
    assert normalize_citations("C [ q1 - s2 ]") == "C [Q1-S2]"


def test_leaves_other_brackets_alone():
    text = "Section [Q1] and [1] and [link](https://x.com) and [Q-S]"
    assert normalize_citations(text) == text


def test_find_citations_and_ids():
    assert find_citations(f"x [Q1{NB}S1] y [Q2-S3]") == ["Q1-S1", "Q2-S3"]
    assert normalize_id(f"Q3{NB}S2") == "Q3-S2"
    assert normalize_id("[Q3-S2]") == "Q3-S2"


def test_rule_check_accepts_unicode_hyphen_citations():
    state = {"sources": [{"id": "Q1-S1"}], "findings": [{"source_ids": ["Q1-S1"]}]}
    assert citation_problems(f"Claim [Q1{NB}S1].", state) == []


def test_researcher_keeps_unicode_hyphen_citations():
    llm = FakeLLM({"FindingDraft": lambda m: FindingDraft(
        summary=f"RAG grounds answers [Q1{NB}S1].", source_ids=[f"Q1{NB}S1"])})
    out = make_researcher(llm, FakeRetriever(), None, 4, 3, use_web=False)(
        {"topic": "RAG", "sub_question": {"id": 1, "question": "What is RAG?"}})
    assert out["findings"][0]["source_ids"] == ["Q1-S1"]
    assert "[Q1-S1]" in out["findings"][0]["summary"]
    assert len(out["sources"]) == 1


def _settings():
    s = Settings()
    s.use_web_search = False
    s.max_revisions = 2
    s.approve_score = 8
    return s


def test_report_with_unicode_hyphens_gets_sources_section():
    llm = FakeLLM(text=f"# Report\n\nRAG retrieves passages [Q1{NB}S1].")
    graph = build_graph(llm, FakeRetriever(), settings=_settings(), auto_approve=True)
    result = graph.invoke({"topic": "RAG"}, {"configurable": {"thread_id": "u"}})
    assert "## Sources" in result["final_report"]
    assert "[Q1-S1]" in result["final_report"]
    assert "no citations" not in str(result["critique"])


def test_high_score_counts_as_approval_and_stops_nitpick_loop():
    llm = FakeLLM({"Critique": lambda m: Critique(approved=False, score=9, issues=["Minor redundancy"])})
    graph = build_graph(llm, FakeRetriever(), settings=_settings(), auto_approve=True)
    result = graph.invoke({"topic": "RAG"}, {"configurable": {"thread_id": "h"}})
    assert llm.count("text") == 1, "approved after the first draft"
    assert result["critique"]["approved"] is True
    assert "Reviewer note" not in result["final_report"]


def test_high_score_does_not_override_fake_citations():
    llm = FakeLLM({"Critique": lambda m: Critique(approved=True, score=10)},
                  text="# R\n\nInvented [Q9-S9].")
    s = _settings()
    s.max_revisions = 0
    graph = build_graph(llm, FakeRetriever(), settings=s, auto_approve=True)
    result = graph.invoke({"topic": "RAG"}, {"configurable": {"thread_id": "f"}})
    assert result["critique"]["approved"] is False


def test_sources_list_groups_duplicates_and_links_urls():
    from researchcrew.graph import source_lines

    sources = [
        {"id": "Q1-S1", "title": "rag_fundamentals (part 1)", "location": "rag_fundamentals.md"},
        {"id": "Q2-S1", "title": "rag_fundamentals (part 1)", "location": "rag_fundamentals.md"},
        {"id": "Q2-S2", "title": "RAG guide", "location": "https://example.com/rag"},
    ]
    lines = source_lines(sources)
    assert len(lines) == 2
    assert lines[0].startswith("- **[Q1-S1][Q2-S1]** rag_fundamentals (part 1)")
    assert lines[1] == "- **[Q2-S2]** [RAG guide](https://example.com/rag)"

from langgraph.types import Command

from researchcrew.agents.critic import citation_problems
from researchcrew.agents.researcher import make_researcher
from researchcrew.config import Settings
from researchcrew.graph import build_graph
from researchcrew.state import Critique, FindingDraft, ResearchPlan, SubQuestion
from tests.fakes import FakeLLM, FakeRetriever

CFG = {"configurable": {"thread_id": "t1"}}


def settings(**kw):
    s = Settings()
    s.use_web_search = False
    s.max_revisions = 2
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_pauses_for_plan_approval_then_produces_cited_report():
    llm = FakeLLM()
    graph = build_graph(llm, FakeRetriever(), settings=settings())

    graph.invoke({"topic": "UPI in India"}, CFG)
    snap = graph.get_state(CFG)
    assert snap.interrupts, "graph should pause for human review"
    assert [q["question"] for q in snap.interrupts[0].value["plan"]] == ["What is UPI?", "How do merchants use it?"]
    assert llm.count("FindingDraft") == 0, "no research before approval"

    result = graph.invoke(Command(resume={"approved": True}), CFG)
    assert llm.count("FindingDraft") == 2, "one researcher per sub-question"
    assert "## Sources" in result["final_report"]
    assert "[Q1-S1]" in result["final_report"]
    assert "Reviewer note" not in result["final_report"]
    nodes = [e["node"] for e in result["trace"]]
    assert nodes.count("researcher") == 2 and "finalize" in nodes


def test_rejected_plan_goes_back_to_planner_with_feedback():
    llm = FakeLLM()
    graph = build_graph(llm, FakeRetriever(), settings=settings())
    graph.invoke({"topic": "UPI"}, CFG)
    graph.invoke(Command(resume={"approved": False, "feedback": "Focus on rural users"}), CFG)

    assert llm.count("ResearchPlan") == 2
    last_prompt = llm.calls[-1][1][-1].content
    assert "Focus on rural users" in last_prompt
    assert graph.get_state(CFG).interrupts, "asks for approval again"


def test_user_can_edit_plan_questions():
    llm = FakeLLM()
    graph = build_graph(llm, FakeRetriever(), settings=settings())
    graph.invoke({"topic": "UPI"}, CFG)
    result = graph.invoke(Command(resume={"approved": True, "plan": ["Only this question", "  "]}), CFG)
    assert [q["question"] for q in result["plan"]] == ["Only this question"]
    assert llm.count("FindingDraft") == 1


def test_critic_loop_stops_at_revision_limit():
    llm = FakeLLM({"Critique": lambda m: Critique(approved=False, score=3, issues=["Too vague"])})
    graph = build_graph(llm, FakeRetriever(), settings=settings(max_revisions=2), auto_approve=True)
    result = graph.invoke({"topic": "UPI"}, CFG)

    assert llm.count("text") == 3, "first draft + 2 revisions"
    assert result["revision"] == 3
    assert "Reviewer note" in result["final_report"] and "Too vague" in result["final_report"]
    assert "Too vague" in llm.calls[-2][1][-1].content, "writer receives the critic's issues"


def test_fake_citations_are_caught_even_if_llm_critic_approves():
    llm = FakeLLM(text="# R\n\nClaim [Q1-S1]. Invented [Q9-S9].")
    graph = build_graph(llm, FakeRetriever(), settings=settings(max_revisions=0), auto_approve=True)
    result = graph.invoke({"topic": "UPI"}, CFG)
    assert result["critique"]["approved"] is False
    assert "Q9-S9" in result["critique"]["issues"][0]


def test_researcher_drops_hallucinated_source_ids():
    llm = FakeLLM({"FindingDraft": lambda m: FindingDraft(
        summary="Real [Q1-S1]. Fake [Q1-S7].", source_ids=["Q1-S1", "Q1-S7"])})
    researcher = make_researcher(llm, FakeRetriever(), None, 4, 3, use_web=False)
    out = researcher({"topic": "UPI", "sub_question": {"id": 1, "question": "What is UPI?"}})
    finding = out["findings"][0]
    assert finding["source_ids"] == ["Q1-S1"]
    assert "[Q1-S7]" not in finding["summary"]
    assert [s["id"] for s in out["sources"]] == ["Q1-S1"]


def test_researcher_without_sources_does_not_call_llm():
    llm = FakeLLM()
    researcher = make_researcher(llm, FakeRetriever(hits=[]), lambda q, k: [], 4, 3, use_web=True)
    out = researcher({"topic": "UPI", "sub_question": {"id": 2, "question": "Obscure?"}})
    assert llm.count("FindingDraft") == 0
    assert out["findings"][0]["confidence"] == "low"


def test_researcher_combines_docs_and_web():
    llm = FakeLLM()
    web = lambda q, k: [{"title": "News", "location": "https://example.com", "snippet": "UPI hit records."}]
    researcher = make_researcher(llm, FakeRetriever(), web, 4, 3, use_web=True)
    researcher({"topic": "UPI", "sub_question": {"id": 1, "question": "Growth?"}})
    prompt = llm.calls[-1][1][-1].content
    assert "[Q1-S1] UPI guide" in prompt and "[Q1-S2] News" in prompt


def test_planner_caps_number_of_questions():
    many = ResearchPlan(sub_questions=[SubQuestion(question=f"Q{i}") for i in range(10)])
    llm = FakeLLM({"ResearchPlan": lambda m: many})
    graph = build_graph(llm, FakeRetriever(), settings=settings(max_sub_questions=3))
    graph.invoke({"topic": "UPI"}, CFG)
    assert len(graph.get_state(CFG).values["plan"]) == 3


def test_citation_problems_flags_missing_citations():
    state = {"sources": [{"id": "Q1-S1"}], "findings": [{"source_ids": ["Q1-S1"]}]}
    assert citation_problems("No citations here.", state)
    assert citation_problems("Fine [Q1-S1].", state) == []

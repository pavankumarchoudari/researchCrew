"""Structured output must survive models that ignore the format (the Groq 'did not call a tool' error)."""

import pytest

from researchcrew.agents.researcher import make_researcher
from researchcrew.config import Settings
from researchcrew.graph import build_graph
from researchcrew.state import Critique
from researchcrew.structured import StructuredOutputError, structured
from tests.fakes import FakeLLM, FakeRetriever

GROQ_ERROR = "Error code: 400 - tool_use_failed: Tool choice is required, but model did not call a tool"


class MethodAwareLLM(FakeLLM):
    """Fails for chosen methods, like a provider that rejects one way of asking for JSON."""

    def __init__(self, failing_methods, **kw):
        super().__init__(**kw)
        self.failing_methods = set(failing_methods)
        self.methods_tried = []

    def with_structured_output(self, schema, method="default", **kwargs):
        inner = super().with_structured_output(schema)
        outer = self

        class Runner:
            def invoke(self, messages):
                outer.methods_tried.append(method)
                if method in outer.failing_methods:
                    raise RuntimeError(GROQ_ERROR)
                return inner.invoke(messages)

        return Runner()


def test_falls_back_to_next_method():
    llm = MethodAwareLLM(failing_methods={"json_schema"})
    result = structured(llm, Critique).invoke([])
    assert result.approved is True
    assert llm.methods_tried == ["json_schema", "json_schema", "function_calling"]


def test_retry_adds_json_reminder():
    calls = {"n": 0}

    def flaky(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(GROQ_ERROR)
        assert "ONLY with a JSON object" in messages[-1].content
        return Critique(approved=True, score=9)

    llm = FakeLLM({"Critique": flaky})
    assert structured(llm, Critique).invoke([]).score == 9


def test_dict_results_are_validated_into_schema():
    llm = FakeLLM({"Critique": lambda m: {"approved": False, "score": 5, "issues": ["x"]}})
    result = structured(llm, Critique).invoke([])
    assert isinstance(result, Critique) and result.issues == ["x"]


def test_raises_clear_error_when_everything_fails():
    llm = MethodAwareLLM(failing_methods={"json_schema", "function_calling", "json_mode"})
    with pytest.raises(StructuredOutputError, match="Critique"):
        structured(llm, Critique).invoke([])


def _always_fail(messages):
    raise RuntimeError(GROQ_ERROR)


def test_run_completes_when_critic_llm_keeps_failing():
    llm = FakeLLM({"Critique": _always_fail})
    s = Settings()
    s.use_web_search = False
    graph = build_graph(llm, FakeRetriever(), settings=s, auto_approve=True)
    result = graph.invoke({"topic": "RAG"}, {"configurable": {"thread_id": "x"}})
    assert result["final_report"].startswith("# Report")
    assert result["critique"]["approved"] is True, "citations are valid, so rules approve"
    assert "rules only" in result["critique"]["issues"][0]


def test_researcher_failure_gives_low_confidence_finding():
    llm = FakeLLM({"FindingDraft": _always_fail})
    researcher = make_researcher(llm, FakeRetriever(), None, 4, 3, use_web=False)
    out = researcher({"topic": "RAG", "sub_question": {"id": 1, "question": "What is RAG?"}})
    assert out["findings"][0]["confidence"] == "low"
    assert out["sources"] == []

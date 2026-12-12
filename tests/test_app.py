"""End-to-end test of the Streamlit app with a fake LLM (no API key, no network)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import researchcrew.llm
import researchcrew.tools.retriever
from tests.fakes import FakeLLM, hash_embedder

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("USE_WEB_SEARCH", "false")
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(researchcrew.llm, "get_llm", lambda settings: FakeLLM())
    monkeypatch.setattr(researchcrew.tools.retriever, "default_embedder", lambda: hash_embedder)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_full_flow_plan_review_report(app, tmp_path):
    assert not app.exception
    app.text_input(key="topic").set_value("How do teams build reliable AI agents?").run()
    app.button[0].click().run()   # Create research plan
    assert not app.exception
    assert app.session_state.stage == "review"
    assert "What is UPI?" in app.text_area[0].value

    app.button[0].click().run()   # Approve and research
    assert not app.exception
    assert app.session_state.stage == "done"
    assert "## Sources" in app.session_state.result["final_report"]
    assert any("Report" in m.value for m in app.markdown)
    assert list((tmp_path / "reports").glob("*.md")), "report saved to disk"


def test_regenerate_plan_with_feedback(app):
    app.text_input(key="topic").set_value("AI agents").run()
    app.button[0].click().run()
    app.text_input(key="feedback").set_value("Focus on evaluation").run()
    app.button[1].click().run()   # Regenerate plan
    assert not app.exception
    assert app.session_state.stage == "review"

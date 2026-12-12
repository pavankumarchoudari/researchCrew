"""ResearchCrew web app. Run locally with:  streamlit run streamlit_app.py"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

# Streamlit Cloud's system SQLite can be older than Chroma needs; swap in pysqlite3 if it is installed.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from langgraph.types import Command  # noqa: E402

from researchcrew.cli import save_report, slugify  # noqa: E402
from researchcrew.config import DEFAULT_MODELS, Settings  # noqa: E402
from researchcrew.graph import build_graph  # noqa: E402
from researchcrew.llm import get_llm  # noqa: E402
from researchcrew.tools.retriever import ChromaRetriever  # noqa: E402
from researchcrew.tools.web_search import web_search  # noqa: E402

KEY_NAMES = {"groq": "GROQ_API_KEY", "google": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY",
             "anthropic": "ANTHROPIC_API_KEY", "ollama": None}
NODE_LABELS = {"planner": "🧭 Planner wrote the plan", "human_review": "✅ Plan approved",
               "researcher": "🔎 Researcher finished", "writer": "✍️ Writer drafted the report",
               "critic": "🧐 Critic reviewed the draft", "finalize": "📄 Report finalized"}

st.set_page_config(page_title="ResearchCrew", page_icon="🔎", layout="wide")

# Streamlit Cloud: copy secrets into environment variables so the LLM/search clients find them.
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:  # no secrets file locally
    pass

ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex[:8])
ss.setdefault("stage", "start")     # start -> review -> done
ss.setdefault("graph", None)
ss.setdefault("thread", None)
ss.setdefault("result", None)
ss.setdefault("log", [])


# ---------------- Sidebar: settings + documents ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    settings = Settings()
    providers = list(DEFAULT_MODELS)
    settings.llm_provider = st.selectbox("LLM provider", providers, index=providers.index(settings.llm_provider)
                                         if settings.llm_provider in providers else 0)
    settings.llm_model = st.text_input("Model", value=settings.llm_model or DEFAULT_MODELS[settings.llm_provider])
    key_name = KEY_NAMES.get(settings.llm_provider)
    if key_name and not os.getenv(key_name):
        typed = st.text_input(f"{key_name}", type="password", help="Used only for this session; not stored.")
        if typed:
            os.environ[key_name] = typed
    key_ok = not key_name or bool(os.getenv(key_name))
    st.caption("🟢 API key found" if key_ok else "🔴 Add an API key to run")

    settings.max_sub_questions = st.slider("Max sub-questions", 2, 6, settings.max_sub_questions)
    settings.max_revisions = st.slider("Max critic revisions", 0, 3, settings.max_revisions)
    settings.use_web_search = st.toggle("Web search", value=settings.use_web_search,
                                        help="Tavily if TAVILY_API_KEY is set, otherwise DuckDuckGo")

    st.header("📚 Documents (RAG)")
    use_samples = st.checkbox("Include sample docs (AI agents, RAG, evaluation)", value=True)
    uploads = st.file_uploader("Upload your own", type=["pdf", "md", "txt"], accept_multiple_files=True)


@st.cache_resource(show_spinner=False)
def index_documents(session_id: str, use_samples: bool, files: tuple[tuple[str, bytes], ...]) -> ChromaRetriever:
    """One Chroma collection per browser session, so users never see each other's uploads."""
    folder = Path(tempfile.mkdtemp(prefix="rc_docs_"))
    if use_samples:
        for p in (ROOT / "data" / "docs").glob("*"):
            if p.is_file():
                (folder / p.name).write_bytes(p.read_bytes())
    for name, data in files:
        (folder / Path(name).name).write_bytes(data)
    collection = f"s_{session_id}_{abs(hash((use_samples, files))) % 10**8}"
    retriever = ChromaRetriever(Path(tempfile.gettempdir()) / "rc_chroma", collection,
                                min_relevance=Settings().min_doc_relevance)
    if retriever.count() == 0 and any(folder.iterdir()):
        retriever.ingest(folder)
    return retriever


def record(update: dict) -> None:
    for node, value in update.items():
        if node == "__interrupt__":
            continue
        label = NODE_LABELS.get(node, node)
        if node == "researcher" and value and value.get("findings"):
            label += f": Q{value['findings'][0]['question_id']}"
        if node == "critic" and value and value.get("critique"):
            c = value["critique"]
            label += f" (score {c['score']}/10, {'approved' if c['approved'] else 'needs changes'})"
        ss.log.append(label)
        st.write(label)


def run_graph(payload) -> None:
    config = {"configurable": {"thread_id": ss.thread}}
    with st.status("Agents at work…", expanded=True) as status:
        try:
            for update in ss.graph.stream(payload, config, stream_mode="updates"):
                record(update)
        except Exception as exc:
            status.update(label="Run failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
        snap = ss.graph.get_state(config)
        if snap.interrupts:
            ss.stage, ss.plan = "review", snap.interrupts[0].value["plan"]
            status.update(label="Plan ready for your review", state="complete")
        else:
            ss.stage, ss.result = "done", snap.values
            save_report(snap.values, settings)
            status.update(label="Report ready", state="complete")
    st.rerun()


# ---------------- Main area ----------------
st.title("🔎 ResearchCrew")
st.caption("Multi-agent research assistant: Planner → you approve → parallel Researchers (RAG + web) → Writer ⇄ Critic")

topic = st.text_input("Research topic", placeholder="e.g. How do companies make AI agents reliable in production?",
                      disabled=ss.stage != "start", key="topic")

if ss.stage == "start":
    if st.button("Create research plan", type="primary", disabled=not (topic and key_ok)):
        with st.spinner("Indexing documents…"):
            files = tuple((f.name, f.getvalue()) for f in uploads or [])
            try:
                retriever = index_documents(ss.session_id, use_samples, files)
            except Exception as exc:  # e.g. embedding model could not download
                st.warning(f"Document search unavailable ({exc}). Continuing with web search only.")
                retriever = None
        try:
            llm = get_llm(settings)
        except Exception as exc:
            st.error(f"Could not start the LLM: {exc}")
            st.stop()
        ss.graph = build_graph(llm, retriever, web_search if settings.use_web_search else None, settings)
        ss.thread, ss.log = uuid.uuid4().hex, []
        if retriever:
            st.caption(f"{retriever.count()} document chunks indexed")
        run_graph({"topic": topic})

elif ss.stage == "review":
    st.subheader("📝 Review the plan")
    st.write("Edit the questions (one per line), or ask the Planner to redo it.")
    edited = st.text_area("Sub-questions", "\n".join(q["question"] for q in ss.plan), height=160)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve and research", type="primary"):
            questions = [line.strip() for line in edited.splitlines() if line.strip()]
            changed = questions != [q["question"] for q in ss.plan]
            run_graph(Command(resume={"approved": True, **({"plan": questions} if changed else {})}))
    with col2:
        feedback = st.text_input("Feedback for the Planner", placeholder="e.g. Focus more on costs", key="feedback")
        if st.button("Regenerate plan", disabled=not feedback):
            run_graph(Command(resume={"approved": False, "feedback": feedback}))

elif ss.stage == "done":
    res = ss.result
    tab_report, tab_findings, tab_trace = st.tabs(["📄 Report", "🔎 Findings", "⏱️ Trace"])
    with tab_report:
        kinds = [s["kind"] for s in res.get("sources", [])]
        n_web, n_doc = kinds.count("web"), kinds.count("doc")
        st.caption(f"Sources used: {n_doc} from documents, {n_web} from the web")
        if n_web == 0 and settings.use_web_search:
            st.info("No web results were used. DuckDuckGo may be rate-limiting this server; "
                    "add a free TAVILY_API_KEY in Secrets for reliable web search.")
        st.markdown(res["final_report"])
        st.download_button("Download Markdown", res["final_report"], file_name=f"{slugify(res['topic'])}.md")
    with tab_findings:
        for f in sorted(res.get("findings", []), key=lambda f: f["question_id"]):
            with st.expander(f"Q{f['question_id']}: {f['question']} — confidence {f['confidence']}"):
                st.markdown(f["summary"])
        st.json(res.get("critique", {}))
    with tab_trace:
        trace = pd.DataFrame(res.get("trace", []))
        if not trace.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("LLM calls", int(trace["llm_calls"].sum()))
            c2.metric("Writer drafts", res.get("revision", 0))
            c3.metric("Critic score", f"{res.get('critique', {}).get('score', '–')}/10")
            st.dataframe(trace, use_container_width=True)
            st.caption("Researchers run in parallel, so total time is less than the sum of the rows.")

    if st.button("Start a new topic"):
        for k in ("stage", "graph", "thread", "result", "log", "plan"):
            ss.pop(k, None)
        st.rerun()

if ss.log and ss.stage != "start":
    with st.expander("Agent activity log"):
        st.write("\n".join(f"- {line}" for line in ss.log))

# 🔎 ResearchCrew

**A multi-agent research assistant with agentic RAG, human-in-the-loop approval and a self-reviewing critic loop, built with LangGraph.**

Give it a topic. A Planner splits it into sub-questions, **you approve the plan**, parallel Researchers search your documents and the web, a Writer drafts a cited report, and a Critic reviews it until it passes (or hits a revision limit).

**Live demo:** `<add your Streamlit Cloud link here>`

---

## Architecture

```mermaid
flowchart TD
    A([Topic]) --> P[🧭 Planner<br/>splits topic into sub-questions]
    P --> H{✅ Human review<br/>interrupt}
    H -- reject + feedback --> P
    H -- approve / edit --> F((Send API<br/>fan-out))
    F --> R1[🔎 Researcher Q1]
    F --> R2[🔎 Researcher Q2]
    F --> R3[🔎 Researcher Qn]
    R1 & R2 & R3 --> W[✍️ Writer<br/>cited Markdown report]
    W --> C{🧐 Critic<br/>LLM review + rule checks}
    C -- issues & revisions left --> W
    C -- approved or limit reached --> Z([📄 Final report + sources])

    subgraph Tools
      D[(Chroma<br/>your PDFs/MD/TXT)]
      S[Web search<br/>Tavily / DuckDuckGo]
    end
    R1 -.-> D & S
```

| Agent | Job | Output |
|---|---|---|
| **Planner** | Breaks the topic into ≤ N non-overlapping sub-questions | `ResearchPlan` (structured) |
| **Human review** | Pauses the graph; you approve, edit or reject with feedback | resume command |
| **Researcher** (× N, parallel) | Retrieves from local docs (RAG) + web, answers one sub-question with citations | `FindingDraft` (structured) |
| **Writer** | Turns findings into a Markdown report; rewrites using critic feedback | Markdown |
| **Critic** | Checks grounding, coverage and clarity; code checks catch fake citations | `Critique` (structured) |

## Key design decisions (what to explain in an interview)

1. **Why multiple agents?** Each agent has one job and one prompt, so it's easier to test and tune. The Critic catches the Writer's mistakes, like a code reviewer. The flow is a **fixed graph in code**, not agents freely chatting, so behaviour is predictable and debuggable.
2. **Parallel fan-out.** The sub-questions are independent, so researchers run at the same time with LangGraph's `Send` API. The Writer waits until all of them finish. Their results merge through `Annotated[list, operator.add]` reducers.
3. **Human-in-the-loop.** A bad plan wastes every step after it, so the graph calls `interrupt()` after planning. The state is saved by a checkpointer and the run resumes with `Command(resume=...)`.
4. **Guardrails in code, not only in prompts:**
   - Researchers may only cite sources they were actually given. Any other IDs are removed.
   - If no sources are found, the researcher says so **without calling the LLM**, so it can't guess.
   - The Critic runs rule-based checks for citations that match no source and for missing citations. These **override** an LLM approval.
   - A revision limit (`MAX_REVISIONS`) prevents endless writer–critic loops.
   - A failed web search returns `[]` instead of crashing the run.
5. **RAG details:** paragraph-aware chunking with overlap, local MiniLM embeddings (free), a Chroma vector store with cosine similarity, and a **relevance threshold** that drops weak matches before they reach the LLM. Re-ingesting is safe because chunk IDs are content hashes.
6. **Structured outputs:** agents return Pydantic schemas, not free text, so the code can rely on the fields.
7. **Observability:** every node records its time and number of LLM calls (`trace`). These logs are saved next to each report as JSON and will feed the evaluation project.
8. **Provider-agnostic:** you can switch between Groq, Gemini, Ollama, OpenAI and Anthropic with one environment variable.

## Tech stack

Python · LangGraph · LangChain Core · Groq (free tier) / Gemini / Ollama · ChromaDB · DuckDuckGo or Tavily · Streamlit · pytest

## Project structure

```
researchcrew/
├── streamlit_app.py            # Web UI (also the Streamlit Cloud entry point)
├── src/researchcrew/
│   ├── graph.py                # LangGraph wiring, human review, fan-out, tracing, finalize
│   ├── state.py                # Graph state + Pydantic output schemas
│   ├── prompts.py              # All prompts in one place
│   ├── config.py               # Settings from env vars
│   ├── llm.py                  # Provider switch
│   ├── cli.py                  # Command-line interface
│   ├── agents/                 # planner.py, researcher.py, writer.py, critic.py
│   └── tools/                  # retriever.py (Chroma RAG), web_search.py
├── data/docs/                  # Sample documents (agents, RAG, evaluation)
├── tests/                      # 17 offline tests with a fake LLM
└── reports/                    # Generated reports + run traces (JSON)
```

## Run locally

```bash
git clone https://github.com/<you>/researchcrew.git
cd researchcrew
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then paste your free Groq key from https://console.groq.com/keys
```

**Web app**
```bash
streamlit run streamlit_app.py
```

**Command line**
```bash
pip install -e .                                      # once, so the package is importable
python -m researchcrew.cli ingest data/docs           # index documents for RAG
python -m researchcrew.cli run "How do teams make AI agents reliable in production?"
python -m researchcrew.cli run "..." --auto-approve --no-web
```

The first run downloads the embedding model (~80 MB) once.

**Tests** (no API key or internet needed):
```bash
pytest
```

## Deploy free on Streamlit Community Cloud

1. Push this repo to GitHub (`.env` is git-ignored, so your key stays private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → choose your repo, branch `main`, main file `streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste your secrets:
   ```toml
   GROQ_API_KEY = "gsk_..."
   LLM_PROVIDER = "groq"
   # TAVILY_API_KEY = "tvly-..."   (optional, better web results)
   ```
4. Click **Deploy**. Put the app link at the top of this README and on your resume.

**Troubleshooting**
- *"sqlite3 version too old" from Chroma:* add `pysqlite3-binary` to `requirements.txt`. The app swaps it in automatically.
- *Model not found:* providers retire models often. Set `LLM_MODEL` to a current model from your provider's model list.
- *DuckDuckGo rate-limited:* add a free Tavily key, or turn off web search in the sidebar.
- The free tier sleeps when idle; the first visit after that takes about 30 seconds to wake.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `google`, `ollama`, `openai`, `anthropic` |
| `LLM_MODEL` | provider default | e.g. `openai/gpt-oss-120b` on Groq |
| `MAX_SUB_QUESTIONS` | 4 | Planner cap |
| `MAX_REVISIONS` | 2 | Writer rewrites allowed after the first draft |
| `DOCS_PER_QUESTION` / `WEB_RESULTS_PER_QUESTION` | 4 / 3 | Retrieval depth |
| `MIN_DOC_RELEVANCE` | 0.25 | Drop document chunks below this cosine similarity |
| `USE_WEB_SEARCH` | true | Turn web search on or off |

## Testing

17 tests run offline with a fake LLM and a hashing embedder:
- the graph pauses for approval and does **no research before approval**
- a rejected plan goes back to the Planner with your feedback; edited plans are respected
- one researcher per sub-question; documents and web results are combined
- hallucinated source IDs are removed; no sources means no LLM call
- the writer–critic loop stops at the revision limit; fake citations are caught even when the LLM critic approves
- chunking, idempotent ingestion, relevance filtering
- a full Streamlit flow (plan → review → report) using Streamlit's `AppTest`

## Known limitations and next steps

- No reranker yet (a cross-encoder would improve retrieval).
- The web search snippet is used, not the full page.
- Memory is per run; no long-term memory across sessions.
- **Next:** a test set + LLM-as-judge scores in the evaluation project (AgentBench-Lite), Langfuse tracing, and comparing single-agent vs multi-agent quality and cost.

## Interview questions this project prepares you for

- Single agent vs multi-agent: when is each better, and what does multi-agent cost?
- How does LangGraph's state, reducers, `Send`, `interrupt` and checkpointing work?
- How did you reduce hallucinations? (grounding prompt, source filtering, rule checks, critic)
- How do you stop an agent from looping forever?
- How would you evaluate this system? What would you measure?
- How would you scale it for 1,000 users? (async, queue, persistent checkpointer like Postgres, caching, rate limits)

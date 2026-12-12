"""Command line:

    python -m researchcrew.cli ingest data/docs
    python -m researchcrew.cli run "How do companies build reliable AI agents?"
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import uuid
from pathlib import Path

from langgraph.types import Command

from .config import Settings
from .graph import build_graph
from .llm import get_llm
from .tools.retriever import ChromaRetriever
from .tools.web_search import web_search


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "report"


def save_report(result: dict, settings: Settings) -> Path:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = settings.reports_dir / f"{slugify(result['topic'])}.md"
    path.write_text(result["final_report"], encoding="utf-8")
    meta = {k: result.get(k) for k in ("topic", "plan", "findings", "critique", "revision", "trace")}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def ask_for_approval(plan: list[dict]) -> dict:
    print("\nProposed research plan:")
    for q in plan:
        print(f"  {q['id']}. {q['question']}")
    answer = input("\nApprove? [y = yes / n = give feedback / e = edit questions]: ").strip().lower()
    if answer == "n":
        return {"approved": False, "feedback": input("What should change? ")}
    if answer == "e":
        print("Enter one question per line. Empty line to finish.")
        lines = []
        while line := input("> ").strip():
            lines.append(line)
        return {"approved": True, "plan": lines or [q["question"] for q in plan]}
    return {"approved": True}


def run(topic: str, settings: Settings, auto_approve: bool) -> None:
    retriever = ChromaRetriever(settings.chroma_dir, settings.collection_name,
                                min_relevance=settings.min_doc_relevance)
    print(f"Documents indexed: {retriever.count()} chunks | Web search: {settings.use_web_search}")
    graph = build_graph(get_llm(settings), retriever, web_search, settings, auto_approve=auto_approve)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    payload: dict | Command = {"topic": topic}
    while True:
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node in update:
                if node != "__interrupt__":
                    print(f"  ✓ {node}")
        snapshot = graph.get_state(config)
        if not snapshot.interrupts:
            break
        payload = Command(resume=ask_for_approval(snapshot.interrupts[0].value["plan"]))

    result = graph.get_state(config).values
    path = save_report(result, settings)
    print("\n" + result["final_report"])
    print(f"\nSaved to {path} (and run details to {path.with_suffix('.json')})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="researchcrew")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ingest = sub.add_parser("ingest", help="Index .md/.txt/.pdf files for RAG")
    p_ingest.add_argument("folder", type=Path)
    p_run = sub.add_parser("run", help="Research a topic")
    p_run.add_argument("topic")
    p_run.add_argument("--auto-approve", action="store_true", help="Skip the plan approval step")
    p_run.add_argument("--no-web", action="store_true", help="Use only local documents")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    settings = Settings()
    if args.cmd == "ingest":
        r = ChromaRetriever(settings.chroma_dir, settings.collection_name)
        print(f"Indexed {r.ingest(args.folder)} chunks. Total: {r.count()}")
    else:
        if args.no_web:
            settings.use_web_search = False
        run(args.topic, settings, args.auto_approve)


if __name__ == "__main__":
    main()

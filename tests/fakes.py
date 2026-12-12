"""A fake LLM so tests run offline, free and deterministic."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from researchcrew.state import Critique, FindingDraft, ResearchPlan, SubQuestion


class _Structured:
    def __init__(self, parent, schema):
        self.parent, self.schema = parent, schema

    def invoke(self, messages):
        self.parent.calls.append((self.schema.__name__, messages))
        handler = self.parent.handlers[self.schema.__name__]
        return handler(messages)


class FakeLLM:
    def __init__(self, handlers=None, text="# Report\n\nUPI grew fast [Q1-S1]."):
        self.calls = []
        self.text = text
        self.handlers = {
            "ResearchPlan": lambda m: ResearchPlan(sub_questions=[
                SubQuestion(question="What is UPI?"), SubQuestion(question="How do merchants use it?")]),
            "FindingDraft": lambda m: FindingDraft(summary="Answer [Q1-S1].", source_ids=["Q1-S1"]),
            "Critique": lambda m: Critique(approved=True, score=8, issues=[]),
        }
        self.handlers.update(handlers or {})

    def with_structured_output(self, schema, **kwargs):
        return _Structured(self, schema)

    def invoke(self, messages):
        self.calls.append(("text", messages))
        text = self.text(messages) if callable(self.text) else self.text
        return AIMessage(content=text)

    def count(self, name):
        return sum(1 for n, _ in self.calls if n == name)


class FakeRetriever:
    def __init__(self, hits=None):
        self.hits = hits if hits is not None else [
            {"title": "UPI guide", "location": "data/docs/upi.md", "snippet": "UPI is a real-time payment system."}]
        self.queries = []

    def search(self, query, k):
        self.queries.append(query)
        return self.hits[:k]


def hash_embedder(texts):
    """Bag-of-words hashing embedder: no model download, good enough to test retrieval."""
    import hashlib
    import math

    vectors = []
    for text in texts:
        v = [0.0] * 64
        for word in text.lower().split():
            v[int(hashlib.md5(word.strip(".,").encode()).hexdigest(), 16) % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors

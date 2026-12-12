"""Local document search (the RAG part): load files, chunk them, embed, store in Chroma."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Callable, Protocol

import chromadb

log = logging.getLogger(__name__)

SUPPORTED = {".md", ".txt", ".pdf"}
Embedder = Callable[[list[str]], list[list[float]]]


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[dict]: ...


def default_embedder() -> Embedder:
    """Chroma's built-in all-MiniLM-L6-v2 (ONNX). Free, runs locally, downloads once (~80 MB)."""
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    ef = DefaultEmbeddingFunction()
    return lambda texts: [list(map(float, v)) for v in ef(texts)]


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split on paragraphs, packing them into chunks of about `size` characters.

    Overlap keeps context that spans a chunk boundary findable from both sides.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        while len(para) > size:  # very long paragraph: hard-split it
            chunks.append(para[:size])
            para = para[size - overlap:]
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


class ChromaRetriever:
    def __init__(self, persist_dir: Path | str, collection: str = "researchcrew_docs",
                 embedder: Embedder | None = None, min_relevance: float = 0.0):
        self.client = chromadb.PersistentClient(
            path=str(persist_dir), settings=chromadb.Settings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            name=collection, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        self._embedder = embedder
        self.min_relevance = min_relevance

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:  # load lazily so web-only runs skip the model download
            self._embedder = default_embedder()
        return self._embedder

    def count(self) -> int:
        return self.collection.count()

    def ingest(self, folder: Path | str) -> int:
        """Add every supported file under `folder`. Re-running is safe (IDs are content hashes)."""
        folder = Path(folder)
        files = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in SUPPORTED]
        added = 0
        for path in files:
            chunks = chunk_text(read_file(path))
            if not chunks:
                continue
            ids = [hashlib.sha1(f"{path}:{i}:{c}".encode()).hexdigest() for i, c in enumerate(chunks)]
            self.collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=self.embedder(chunks),
                metadatas=[{"source": path.relative_to(folder).as_posix(), "title": path.stem, "chunk": i}
                           for i in range(len(chunks))],
            )
            added += len(chunks)
            log.info("Ingested %s (%d chunks)", path, len(chunks))
        return added

    def search(self, query: str, k: int) -> list[dict]:
        if self.count() == 0:
            return []
        res = self.collection.query(query_embeddings=self.embedder([query]), n_results=min(k, self.count()))
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            relevance = 1.0 - float(dist)  # cosine distance -> similarity
            if relevance < self.min_relevance:  # drop weak matches instead of feeding noise to the LLM
                continue
            hits.append({
                "title": f"{meta.get('title', 'document')} (part {meta.get('chunk', 0) + 1})",
                "location": Path(meta.get("source", "")).name or "document",
                "snippet": doc,
                "relevance": round(relevance, 3),
            })
        return hits

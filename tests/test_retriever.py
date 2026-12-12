from researchcrew.tools.retriever import ChromaRetriever, chunk_text
from tests.fakes import hash_embedder


def test_chunk_text_respects_size_and_overlaps():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 + 100 + 2 for c in chunks)


def test_chunk_text_splits_very_long_paragraph():
    chunks = chunk_text("x" * 2500, size=1000, overlap=100)
    assert len(chunks) == 3


def test_ingest_and_search(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "upi.md").write_text("UPI lets people send money instantly using a mobile phone.")
    (docs / "cricket.txt").write_text("Cricket is a bat and ball game played between two teams.")
    (docs / "ignore.csv").write_text("a,b,c")

    r = ChromaRetriever(tmp_path / "db", "test", embedder=hash_embedder)
    assert r.ingest(docs) == 2
    assert r.ingest(docs) == 2 and r.count() == 2, "re-ingesting does not duplicate"

    hits = r.search("send money with mobile phone UPI", k=1)
    assert hits[0]["location"].endswith("upi.md")
    assert 0 < hits[0]["relevance"] <= 1


def test_min_relevance_filters_weak_matches(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "cricket.txt").write_text("Cricket is a bat and ball game.")
    r = ChromaRetriever(tmp_path / "db", "test", embedder=hash_embedder, min_relevance=0.9)
    r.ingest(docs)
    assert r.search("quantum computing qubits", k=3) == []


def test_empty_collection_returns_nothing(tmp_path):
    r = ChromaRetriever(tmp_path / "db", "empty", embedder=hash_embedder)
    assert r.search("anything", 3) == []


def test_locations_are_file_names_not_temp_paths(tmp_path):
    docs = tmp_path / "docs" / "sub"
    docs.mkdir(parents=True)
    (docs / "upi.md").write_text("UPI lets people send money instantly.")
    r = ChromaRetriever(tmp_path / "db", "loc", embedder=hash_embedder)
    r.ingest(tmp_path / "docs")
    hit = r.search("send money", k=1)[0]
    assert hit["location"] == "upi.md"
    assert str(tmp_path) not in hit["location"]

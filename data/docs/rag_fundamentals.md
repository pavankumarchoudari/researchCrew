# Retrieval-Augmented Generation (RAG) Fundamentals

Retrieval-augmented generation gives a language model relevant information at question time instead of relying only on what it learned during training. The application searches a knowledge base, puts the best passages into the prompt, and asks the model to answer from them. RAG reduces hallucinations, lets answers cite sources, and keeps knowledge up to date without retraining the model.

## The indexing pipeline

1. **Load** documents such as PDFs, web pages or text files.
2. **Chunk** them into passages, often a few hundred to about a thousand characters. Chunks that are too large dilute relevance; chunks that are too small lose context. Overlap between neighbouring chunks keeps sentences that cross a boundary findable.
3. **Embed** each chunk with an embedding model, which turns text into a vector so that similar meanings have nearby vectors.
4. **Store** the vectors in a vector database such as Chroma, Qdrant, pgvector or FAISS.

## The query pipeline

At question time the query is embedded, the nearest chunks are retrieved, and they are passed to the model with instructions to answer only from them and to cite them. Retrieval quality usually matters more than the choice of model: if the right passage is not retrieved, the model cannot answer correctly.

## Improving retrieval

- **Hybrid search** combines keyword search (such as BM25) with vector search, which helps with exact terms like product codes or names.
- **Reranking** retrieves more candidates than needed and reorders them with a stronger cross-encoder model.
- **Query rewriting** turns vague or conversational questions into better search queries.
- **Relevance thresholds** drop weak matches so the model is not distracted by noise.
- **Metadata filters** restrict search to a date range, document type or user's permissions.

## Agentic RAG

In agentic RAG, the model decides when and how to retrieve rather than always running one fixed search. It may split a question into sub-questions, search several sources such as documents and the web, judge whether results are relevant, and search again with a better query. This handles complex questions better than single-shot RAG, at the cost of more model calls.

## RAG versus fine-tuning

RAG is best for adding knowledge that changes or must be cited. Fine-tuning is better for changing a model's behaviour, style or output format, or for teaching a small model a narrow task. Many production systems use both.

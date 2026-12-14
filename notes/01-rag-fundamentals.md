# RAG Learning Notes — 01: Fundamentals

> A practical, step-by-step introduction to Retrieval-Augmented Generation (RAG).

## 1. What problem does RAG solve?

A language model answers from patterns learned during training and the context supplied at inference time. It may not know your private documents, recent updates, or organization-specific facts. RAG addresses this by retrieving relevant information from an external knowledge source and giving that information to the model as context.

**Simple analogy:** An open-book exam. Instead of expecting a student to memorize every page, give them the relevant textbook pages before asking the question.

## 2. The RAG pipeline

1. **Ingest** — collect PDFs, DOCX files, web pages, or other sources.
2. **Extract** — convert source content into text and useful metadata.
3. **Chunk** — split long text into manageable, overlapping passages.
4. **Embed** — convert each chunk into a vector representation.
5. **Index** — store vectors and metadata in a vector database or search index.
6. **Retrieve** — embed the user's query and find relevant chunks.
7. **Augment** — place the retrieved passages into the model's prompt.
8. **Generate** — ask the LLM to answer using the supplied context.
9. **Evaluate** — measure retrieval relevance, groundedness, correctness, and latency.

## 3. Architecture

```text
                 OFFLINE / INDEXING
 Documents -> Extract -> Chunk -> Embed -> Vector Store
                                             |
                                             |
                 ONLINE / QUERY              v
 User question -> Embed query -> Retrieve top-k chunks
                                      |
                                      v
                         Build context + prompt
                                      |
                                      v
                                     LLM
                                      |
                                      v
                              Grounded answer
```

## 4. Why do we need chunks?

Embedding an entire long document as one vector can blur several different topics into a single representation. Chunking creates smaller passages so retrieval can identify the specific section that answers a question.

Example source:

> RAG combines information retrieval with text generation. The retriever finds relevant passages. The generator uses those passages to produce an answer.

Possible chunks:
- Chunk 1: RAG combines information retrieval with text generation.
- Chunk 2: The retriever finds relevant passages.
- Chunk 3: The generator uses those passages to produce an answer.

In practice, chunk size and overlap should be selected based on document structure, embedding model, and retrieval evaluation—not by a universal fixed rule.

## 5. Minimal Python example

Install:

```bash
pip install sentence-transformers faiss-cpu numpy
```

Create a tiny searchable index:

```python
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

documents = [
    "RAG retrieves relevant external information before generation.",
    "Chunking splits long documents into smaller passages.",
    "An embedding model maps text into dense vectors.",
    "A reranker can reorder retrieved passages by relevance.",
]

# Load a sentence embedding model.
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Convert each passage into a normalized vector.
vectors = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True,
).astype("float32")

# Build a cosine-similarity index (inner product on normalized vectors).
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

def retrieve(question: str, top_k: int = 2):
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(query_vector, top_k)

    return [
        {"text": documents[i], "score": float(score)}
        for score, i in zip(scores[0], indices[0])
        if i >= 0
    ]

for result in retrieve("How do we split a long document?"):
    print(result)
```

## 6. Important concepts

- **Embedding:** a numerical representation of text used for semantic comparison.
- **Vector index:** a structure that helps search vectors efficiently.
- **Top-k:** the number of candidate passages returned by retrieval.
- **Similarity score:** a measure used to compare query and passage vectors; its meaning depends on the metric and model.
- **Metadata filtering:** restrict retrieval by fields such as document type, date, or tenant.
- **Reranking:** a second-stage model scores candidate passages to improve ordering.

## 7. Hands-on exercises

1. Add five of your own document passages and retrieve the top 2 for three questions.
2. Change top-k from 2 to 4. Observe how the returned context changes.
3. Compare a keyword query with a paraphrased semantic query.
4. Print scores and inspect whether the highest-scoring passage is actually useful.
5. Try a different chunk size and compare retrieval quality.

## 8. Interview-ready explanation

"Retrieval-Augmented Generation combines information retrieval with an LLM. We first prepare a knowledge base by extracting, chunking, embedding, and indexing documents. At query time, we embed the user's question, retrieve the most relevant passages, add them to the prompt, and ask the LLM to generate an answer grounded in that context. This helps the model use private or up-to-date information without retraining its parameters."

## 9. What to learn next

**Next note:** Chunking strategies — fixed-size, recursive, semantic, structure-aware chunking, overlap, and how to evaluate chunk quality.

---
*Learning repository: rag-learning-lab*

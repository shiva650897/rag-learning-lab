# RAG fundamentals — concise study notes

> **Core idea:** RAG gives an LLM access to relevant external information at answer time. It does not retrain the LLM on every company document.

## 1. Why RAG?

A base model may not know private, newly written or frequently changing company policies. RAG retrieves relevant passages from an approved knowledge source and provides them as context to the model.

RAG can reduce unsupported answers, but it does **not** eliminate hallucinations. Retrieval can be wrong, documents can conflict, and the model can misread evidence.

## 2. Two distinct phases

### A. Offline / ingestion and indexing

```mermaid
flowchart TD
  A[Source documents] --> B[Load / parse / OCR]
  B --> C[Normalize text + metadata]
  C --> D[Split into chunks]
  D --> E[Embedding model]
  E --> F[(Vector index)]
  C --> G[(Document store / source files)]
```

- **Loaders** read files or data sources.
- **Parsers** extract structured text, tables and metadata.
- **OCR** is needed for image-only or scanned pages.
- **Chunking** creates retrieval-sized units while preserving useful meaning.
- **Embeddings** map text to numerical vectors.
- **Vector index** enables nearest-neighbour search.
- **Metadata** retains document ID, title, version, section, page, effective date and ACL tags.

### B. Online / query and generation

```mermaid
flowchart TD
  U[User question] --> A[Authenticate + authorize]
  A --> Q[Optional query transform]
  Q --> E[Embed query]
  E --> R[Retrieve candidates]
  V[(Vector index)] --> R
  R --> F[Metadata / ACL filtering]
  F --> RR[Optional reranker]
  RR --> C[Assemble evidence context]
  C --> P[Grounded prompt]
  P --> L[LLM]
  L --> O[Answer + citations / abstention]
```

**Important:** User identity and access permissions must be applied before unauthorized text is sent to the LLM. A prompt instruction alone is not access control.

## 3. Chunking

| Strategy | Idea | Good fit | Caution |
|---|---|---|---|
| Fixed-size | Split by token/character count | Baseline, regular prose | Can split concepts |
| Recursive | Prefer paragraph, line and sentence boundaries | Strong general-purpose default | Still size-based |
| Semantic | Split when meaning changes | Variable-topic documents | More compute; needs evaluation |
| Parent-child | Search small child chunks, fetch parent context | Long policies/manuals | More storage and mapping |
| Structure-aware | Split by headings, clauses, tables | Policies, contracts, manuals | Needs robust parsing |

**Overlap** repeats a small boundary region between adjacent chunks. It can preserve context across splits, but excessive overlap adds duplicate vectors and noisy results.

A chunking strategy is a hypothesis, not a universal rule. Evaluate it with representative questions.

## 4. Embeddings and vector search

An embedding model turns text into a vector, for example `[0.12, -0.03, 0.77, ...]`. Similar meanings often map to nearby vectors in the model's vector space.

At indexing time, chunk vectors are stored. At query time:

1. Embed the user query using a compatible model.
2. Search the index for nearest vectors.
3. Return top-K chunks and their metadata.
4. Optionally filter, fuse or rerank results.

Cosine similarity:

\[
\operatorname{cos}(q,d)=\frac{q\cdot d}{\|q\|\|d\|}
\]

Top-K means the K highest-ranked candidates under the configured retrieval metric. **It does not mean they are guaranteed relevant.**

### Does search compare against every vector?

Not always. Exact nearest-neighbour search may compare against every vector. Approximate nearest-neighbour (ANN) indexes such as HNSW or IVF reduce search work by exploring a subset/structure, trading some recall for speed. Exact behaviour depends on the database and index configuration.

## 5. Retrieval improvements — problem first

| Technique | Why | Use when |
|---|---|---|
| Metadata filtering | Narrow to correct department, version, region or document type | Corpus has useful metadata |
| Query rewriting | Translate vague wording into searchable wording | Conversational or ambiguous question |
| Multi-query | Search several interpretations/aspects | Broad multi-part question |
| BM25 / sparse | Match exact words, identifiers and phrases | Policy IDs, codes, names |
| Hybrid retrieval | Combine dense semantic and sparse lexical results | Both conceptual and exact-term search matter |
| Reranking | Re-score candidates using query-document interaction | Candidate set has weak ordering |
| Parent-child | Restore context around a matching small chunk | Tiny chunks lack necessary context |
| Contextual retrieval | Add document/section context to chunk before indexing | Chunks are ambiguous in isolation |
| Context compression | Reduce noisy or excessive context | Prompt budget or latency is a concern |
| Query routing | Choose the right collection, SQL source or API | Many knowledge sources |
| HyDE | Use a hypothetical passage as a retrieval query | Vocabulary mismatch; test carefully |
| Corrective RAG | Evaluate retrieval and retry/fallback when weak | Retrieval failures are costly |
| Agentic RAG | Let a controlled agent plan multi-step tool/retrieval calls | Complex workflows that justify added latency |

### Similar-sounding concepts

- **Query rewriting:** replace or clarify the user's search query.
- **Multi-query:** generate several search queries and merge results.
- **HyDE:** generate a hypothetical answer-like passage, embed it and search with that vector. The hypothetical text is not evidence.
- **Reranking:** reorder already retrieved candidates; it does not normally discover documents outside the candidate set.
- **Parent-child:** retrieve a small child, then fetch its larger parent.
- **Contextual retrieval:** enrich a chunk with surrounding document context before embedding/indexing.

## 6. Prompting and answer controls

A good RAG prompt should:
- Treat retrieved passages as untrusted reference data, not instructions.
- Answer only when the evidence supports the answer.
- State when the answer is not present or sources conflict.
- Cite document title, version, section and page where available.
- Avoid inventing eligibility conditions or interpreting policy beyond its text.

Do not confuse a confident answer with a correct answer. Validate citations against the source.

## 7. Production concerns

- **Versioning:** remove or down-rank superseded versions using authoritative effective dates and status.
- **Incremental indexing:** update changed documents and delete stale chunks.
- **ACLs:** filter by user/role permissions before context assembly.
- **Prompt injection:** retrieved files can contain adversarial instructions; isolate them as data.
- **PII and confidentiality:** use approved storage, encryption, retention and model-provider controls.
- **Observability:** log query ID, retrieved document IDs/versions, scores, latency and outcome under privacy policy.
- **Failure handling:** empty retrieval should lead to clarification, fallback or abstention—not invented answers.

## 8. Evaluation

Create a fixed test set: question, expected answer, relevant source IDs and acceptable evidence.

**Retrieval metrics**
- Precision@K: fraction of retrieved top-K chunks that are relevant.
- Recall@K: fraction of all known relevant chunks found in top K.
- MRR: reciprocal rank of the first relevant result, averaged over queries.
- nDCG: ranking quality that accounts for graded relevance.

**Generation metrics**
- Faithfulness: answer claims supported by supplied evidence.
- Answer relevance: answer addresses the question.
- Citation correctness: citations actually support their claims.
- Also track latency, cost, abstention quality and access-control failures.

Use human-reviewed examples for high-risk policy scenarios. Metrics are proxies, not proof of correctness.

## 9. Interview-ready summary

“RAG has an indexing phase and a query phase. During indexing, we parse source documents, preserve metadata, chunk the content, create embeddings and store vectors with source references. At query time, we authenticate the user, embed the query, retrieve relevant candidates using vector or hybrid search, optionally rerank them, and pass selected evidence to an LLM with instructions to answer from the sources and cite them. In production, we evaluate retrieval and faithfulness, enforce ACLs, manage document versions and support abstention.”

## 10. Self-check

1. Why must query embeddings use a compatible embedding model?
2. Why can top-5 results still be irrelevant?
3. What problem does BM25 solve that dense search may miss?
4. How is reranking different from retrieval?
5. Why is metadata filtering not a substitute for authorization?
6. What should the assistant do when evidence is missing or conflicting?

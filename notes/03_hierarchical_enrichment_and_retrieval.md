# Hierarchical Enrichment & Retrieval

## The Parliament analogy

Millions of citizens have concerns. Representatives discuss themes, but they do not replace the citizens' original requests.

| RAG | Parliament analogy |
|---|---|
| Original chunks | Individual citizens' concerns |
| Semantic clusters | Constituencies / related topics |
| Cluster representative | Elected representative |
| Representative embedding/summary | Compact view of a group's concerns |
| Query routing | Choosing which representatives to consult |
| Original chunks | Verified source evidence |
| Grounded answer | Decision backed by the record |

**Rule:** representatives help navigate; original chunks prove the answer. Do not hardcode 543 representatives or a fixed compression ratio.

## Offline enrichment

1. Parse documents; preserve page, section, version, effective date and ACL.
2. Chunk with stable IDs and parent-document references.
3. Enrich chunks with keywords, entities, topic, dates, policy facts and a short summary.
4. Generate embeddings with one consistent model.
5. Cluster semantically similar chunks; allow overlap for multi-topic content.
6. Create a representative per cluster: centroid embedding, short label/summary and child IDs.
7. Optionally cluster representatives again to create higher levels.
8. Persist representatives and original chunks in separate searchable records.

Enrichment can be deterministic (metadata/rules/keywords) or model-assisted (summaries and fact extraction). Model-generated facts must retain source chunk IDs, page references and confidence. A summary is never the authoritative policy.

## Online retrieval

1. Embed and classify the query.
2. Search top-level representatives.
3. Descend into the best child clusters.
4. Search original chunks in those groups with dense + BM25 retrieval.
5. Apply ACL/version/effective-date filters and rerank.
6. Generate an answer only from verified source chunks, with citations.

Example: “Can I add my parents to the employee health plan?” routes to dependent coverage, then retrieves the original insurance-policy paragraph. The group summary is not final evidence.

## Three complementary representations

- **Semantic hierarchy:** broad topic navigation and corpus-level questions.
- **Knowledge graph:** entities and relationships for multi-hop questions.
- **Evidence index:** original chunks with dense vectors, BM25 and provenance.

A query router can combine paths. Direct factual questions can go straight to evidence; broad questions benefit from hierarchy; relationship questions may need graph + evidence.

## Repository prototype

The module `src/rag_lab/retrieval/hierarchical.py` implements vector-centroid representatives, query routing and child-ID expansion without external APIs. It deliberately accepts cluster assignments from the caller. A production offline job can use MiniBatchKMeans or hierarchical clustering, then persist vectors and child mappings in the vector store/metadata database.

Run deterministic tests:

```bash
pytest -q tests/test_hierarchical_retrieval.py
```

## Evaluation

Compare flat vector search, hierarchical routing and hierarchy + BM25. Track Recall@K, MRR/nDCG, citation accuracy, latency, indexing time and storage. Keep a flat-search fallback so a poor representative route cannot hide relevant evidence.

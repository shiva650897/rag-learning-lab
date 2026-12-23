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

## Offline enrichment pipeline

1. Parse documents and preserve page, section, version, effective date and access metadata.
2. Chunk with stable IDs and parent-document references.
3. Enrich chunks with keywords, heuristic entities, topic hints and extractive summaries.
4. Generate embeddings with the local Sentence Transformers model.
5. Cluster embeddings with adaptive MiniBatchKMeans.
6. Create representative centroids, cluster keywords and child-chunk ID mappings.
7. Persist the hierarchy as JSON; original chunk text and provenance remain available.

The current baseline is deterministic and local. Entity extraction is heuristic, not production NER. Summaries are extractive, not LLM-generated. For sensitive corpora, validate ACLs and metadata before indexing; never use generated summaries as authoritative policy.

## Online query pipeline

1. Embed the user's question with the same embedding model.
2. Rank representative vectors and select the best matching groups.
3. Expand the selected representatives to their original child chunk IDs.
4. Rank only those original chunks by cosine similarity and return source metadata.
5. If representative links are stale, use the flat-index fallback.

Run it:

```bash
python scripts/build_hierarchy.py
python scripts/ask_hierarchical.py "Can I add my parents to the health insurance plan?" --groups 3 --k 5
```

This prototype returns evidence, not a generated answer. Add BM25, ACL/version filters and reranking before production; keep the original source chunks as the answer evidence.

## Three complementary representations

- **Semantic hierarchy:** broad topic navigation and corpus-level questions.
- **Knowledge graph:** entities and relationships for multi-hop questions.
- **Evidence index:** original chunks with dense vectors, BM25 and provenance.

## Evaluation

Compare flat vector search, hierarchical routing and hierarchy + BM25. Track Recall@K, MRR/nDCG, citation accuracy, latency, indexing time and storage. Keep a flat-search fallback so a poor representative route cannot hide relevant evidence.

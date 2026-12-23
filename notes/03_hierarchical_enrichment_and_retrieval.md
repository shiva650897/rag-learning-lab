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

## Run it

```bash
pip install -r requirements.txt
pip install -e .
python scripts/build_hierarchy.py
pytest -q tests/test_hierarchical_enrichment.py tests/test_hierarchical_retrieval.py
```

The script uses the fictional `sample_docs/` policies and writes `chroma_db/hierarchy_index.json` (ignored by Git). The first run downloads the embedding model. No paid API or cloud service is used.

## Online retrieval

1. Embed and classify the query.
2. Search top-level representatives.
3. Descend into selected groups and expand child IDs.
4. Search original chunks with dense + BM25 retrieval.
5. Apply ACL/version/effective-date filters and rerank.
6. Generate an answer only from verified source chunks, with citations.

Example: “Can I add my parents to the employee health plan?” routes to dependent coverage, then retrieves the original insurance-policy paragraph. The group summary is not final evidence.

## Three complementary representations

- **Semantic hierarchy:** broad topic navigation and corpus-level questions.
- **Knowledge graph:** entities and relationships for multi-hop questions.
- **Evidence index:** original chunks with dense vectors, BM25 and provenance.

A query router can combine paths. Direct factual questions can go straight to evidence; broad questions benefit from hierarchy; relationship questions may need graph + evidence.

## Evaluation

Compare flat vector search, hierarchical routing and hierarchy + BM25. Track Recall@K, MRR/nDCG, citation accuracy, latency, indexing time and storage. Keep a flat-search fallback so a poor representative route cannot hide relevant evidence.

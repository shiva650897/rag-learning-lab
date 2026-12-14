# Hands-on exercises

Use the synthetic files in `../sample_docs/`. Complete each exercise and record before/after metrics.

## Exercise 1 — Observe the ingestion pipeline
Run `python -m rag_lab.ingest_and_index`. Inspect the created chunks. Change chunk size from 700 to 300 and overlap from 120 to 50. How many chunks are produced? Which policy clauses are split?

## Exercise 2 — Query-time top-K
Run:
```bash
python -m rag_lab.ask "Are parents covered by the standard employee insurance plan?" --k 3
```
Try `--k 1`, `--k 3` and `--k 5`. Record relevant and irrelevant chunks.

## Exercise 3 — Dense vs keyword retrieval
Use a query containing the exact ID `INS-IND-204`, then a conceptual question such as “Who can be included in health coverage?” Compare dense and BM25 search.

## Exercise 4 — Hybrid fusion
Use `bm25_rank` and `reciprocal_rank_fusion` from `retrieval/hybrid_search.py`. Compare each ranked list with the fused list.

## Exercise 5 — Reranking
Retrieve 20 candidates with vector search. Run the cross-encoder reranker over the candidates. Compare top-five relevance with the initial top five.

## Exercise 6 — Policy versioning
Create a synthetic superseded policy. Add `status`, `effective_date` and `version` metadata. Implement a filter that excludes superseded documents. Explain why “latest” should come from authoritative metadata, not vector similarity.

## Exercise 7 — Abstention
Ask “What is the relocation allowance?” The sample corpus has no answer. Design a response that clearly says the documents do not establish it.

## Exercise 8 — Security
Add an `access_scope` metadata field to sample chunks. Sketch how authenticated user roles would be applied before context reaches the LLM. Do not treat a prompt instruction as an authorization control.

## Exercise 9 — Evaluation set
Create at least 20 questions with relevant source IDs. Calculate Precision@K and Recall@K. Compare baseline retrieval to hybrid and reranked retrieval.

## Exercise 10 — Architecture decision record
For each optimization, write: observed problem, proposed technique, expected benefit, measured result, added latency/cost, and decision (keep/remove).

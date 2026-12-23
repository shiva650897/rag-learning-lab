# Hybrid Hierarchical Retrieval: Dense + BM25 + RRF + Reranking

## Why hybrid retrieval?

Dense retrieval finds semantic matches even when the wording differs. BM25 is strong when exact terms matter: policy names, benefit labels, product codes and uncommon phrases. Neither ranking is universally best, so this module combines them.

## Online flow

1. Embed the query with the same local Sentence Transformers model used during indexing.
2. Route the query to the closest representative groups.
3. Expand those groups into original child chunks. If no valid child IDs remain, use the flat fallback.
4. Rank the candidate source chunks independently with cosine similarity (dense) and BM25 (lexical).
5. Fuse the two ranked lists with Reciprocal Rank Fusion (RRF).
6. Optionally rerank the selected evidence with a local CrossEncoder.
7. Return original text, source metadata and component scores. The module retrieves evidence; it does not generate an answer.

## RRF intuition

For a document (d), RRF adds a small contribution from each ranking:

\[
\operatorname{RRF}(d)=\sum_{r \in R}\frac{1}{k+\operatorname{rank}_r(d)}
\]

The default (k=60) reduces the impact of small rank differences. RRF combines ranks rather than raw scores, avoiding the need to calibrate cosine and BM25 score scales.

## Reranking

A CrossEncoder jointly reads the query and each candidate passage, often improving precision among a small candidate set. It is more expensive than bi-encoder retrieval, so use it after candidate generation—not across the full corpus.

The default workflow does **not** load or download a CrossEncoder. Enable it explicitly with `--rerank`; the first run may download the model. The default dense embedder and all retrieval logic run locally. No paid API or cloud service is called.

## Run

```bash
python scripts/build_hierarchy.py
python scripts/ask_hybrid_hierarchical.py "Can I add my parents to the health insurance plan?" --groups 3 --k 5
# Optional second-stage CrossEncoder:
python scripts/ask_hybrid_hierarchical.py "Can I add my parents to the health insurance plan?" --rerank
```

## Evaluation exercise

Build a small query set with expected source chunk IDs. Compare:
- Flat dense retrieval
- Hierarchical dense retrieval
- Hierarchical dense + BM25 + RRF
- Hybrid retrieval + CrossEncoder reranking

Measure Recall@K, MRR and nDCG. Also record candidate count, latency, model load time and memory. Report reranker metrics separately so its quality/cost trade-off is visible.

## Production considerations

- Apply tenant and document ACL filters before candidate ranking; retrieval is not authorization.
- Filter by policy version, effective date and status before ranking.
- Preserve original source chunk IDs and provenance through every stage.
- Tune group count and candidate pool size on a representative evaluation set.
- Monitor no-result rates and compare routed results with a flat-search shadow path.
- CrossEncoder scores are ranking signals, not calibrated probabilities or confidence values.

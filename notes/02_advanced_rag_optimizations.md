# Advanced RAG — why and when to optimize

## Start with the failure mode

Do not add every technique. Diagnose whether the problem is query understanding, candidate recall, ranking, context quality, source selection, freshness or answer grounding.

| Symptom | Candidate intervention | Measure |
|---|---|---|
| User wording differs from documents | Query rewrite / synonym expansion | Recall@K |
| Question covers multiple aspects | Multi-query retrieval | Recall@K, latency |
| IDs and exact phrases are missed | BM25 or hybrid search | Recall@K, nDCG |
| Good chunk is buried in candidates | Cross-encoder reranking | MRR, nDCG, precision@K |
| Matching sentence lacks conditions | Parent-child retrieval | Faithfulness, citation support |
| Chunks are ambiguous | Contextual retrieval | Recall@K, human relevance |
| Top-K contains too much noise | Context compression | Faithfulness, token count |
| Several systems hold knowledge | Query routing | Correct-source rate |
| Retrieval is weak | Corrective retrieval / abstention | Unsupported-answer rate |
| Task needs multiple dependent searches | Agentic RAG | Task success, latency, cost |

## 1. Query rewriting

Transform the original question into a clearer retrieval query while retaining its intent. Useful for pronouns, conversational follow-ups and user vocabulary that differs from document wording.

Risk: the rewrite can change intent. Preserve the original query and evaluate generated rewrites.

## 2. Multi-query retrieval

Generate alternative searches for distinct aspects or phrasings, retrieve for each, then deduplicate and fuse rankings (for example, Reciprocal Rank Fusion).

Useful for broad questions. Costs more retrieval calls and may introduce noisy candidates.

## 3. Hybrid search

Combine dense semantic retrieval with sparse lexical retrieval such as BM25. Merge rankings with RRF or calibrated score fusion.

Useful when semantic intent and exact terms both matter. Tune the two channels and evaluate them against dense-only and sparse-only baselines.

## 4. Reranking

A cross-encoder reads query and candidate text together and scores relevance. It usually reranks a retrieved candidate set (e.g., retrieve 30, rerank, pass the best 5).

It improves ordering, not corpus recall: a relevant chunk absent from the candidate set cannot be recovered by the reranker.

## 5. Parent-child retrieval

Index small child units for precise matching. Store a stable parent reference. On a child hit, fetch its parent section or a controlled surrounding window.

Useful when section conditions, definitions or exceptions are elsewhere in the parent. Avoid passing enormous parents to the LLM; select a relevant window.

## 6. Contextual retrieval

Before embedding/indexing, attach concise document context (title, section path, policy jurisdiction, etc.) to the chunk representation. Keep original text and provenance separately.

Useful when snippets are ambiguous out of context. Do not invent context or use an LLM-generated context as authoritative content.

## 7. Context compression

Select relevant sentences or summarize retrieved material. Prefer preserving exact policy language for eligibility, limits, dates and exceptions. Summaries must retain citations to original spans.

Useful for long contexts, but compression can drop important qualifiers. Compare answers against uncompressed evidence.

## 8. HyDE

Ask an LLM for a hypothetical passage that might answer the question, embed that passage and use it as a retrieval query. Then discard the hypothetical as evidence and ground the final answer only in retrieved documents.

Useful where query and corpus language differ. Risk: hallucinated hypothetical details can steer search incorrectly.

## 9. Query routing

Classify a query to a collection or tool: HR policies, insurance plan, SQL, ticketing API or technical documentation. A router can use rules, a classifier or an LLM with constrained outputs.

Useful in multi-source systems. Add a safe “uncertain / clarify” route and evaluate routing accuracy.

## 10. Corrective RAG

Evaluate retrieved evidence. If weak, retry with another query/retriever, use an approved fallback, ask for clarification or abstain. The grader itself can be wrong; monitor false confidence.

## 11. Agentic RAG

A controlled agent plans and executes multiple retrieval or tool steps, checks intermediate evidence and composes a result. Use when the question genuinely requires dependent actions or multiple sources.

Avoid for simple FAQs: agent loops add latency, cost and operational complexity. Bound tool permissions, steps, retries and budgets.

## Suggested enterprise policy assistant baseline

1. Parse with layout-aware extraction; OCR scanned pages.
2. Preserve policy ID, version, effective dates, status, section and page.
3. Use structure-aware recursive chunks as a baseline.
4. Enforce ACLs and filter to active policy versions.
5. Retrieve dense + BM25 candidates.
6. Rerank candidate chunks.
7. Expand to parent section selectively.
8. Assemble exact evidence and citations.
9. Require grounded answers or abstention.
10. Evaluate against representative policy questions.

Only retain optimizations that improve measured outcomes without unacceptable cost or latency.

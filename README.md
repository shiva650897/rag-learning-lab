# RAG Learning Lab

A practical repository for learning Retrieval-Augmented Generation, advanced retrieval and production design.

> **Scenario:** ABC Technologies has fictional HR, insurance, reimbursement and IT policies. Sample documents are synthetic.

## Learning path
1. Read `notes/01_rag_fundamentals.md`.
2. Explore the Mermaid diagrams in `diagrams/`.
3. Run ingestion and retrieval.
4. Experiment with hybrid search, parent-child retrieval and reranking.
5. Study [Hierarchical Enrichment & Retrieval](notes/03_hierarchical_enrichment_and_retrieval.md) and its [architecture diagram](diagrams/hierarchical_rag.mmd).

## Quick start
Python 3.10–3.12 supported; CI uses Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m rag_lab.ingest_and_index
python -m rag_lab.ask "How many days of annual leave are available?" --k 3
```

First ingestion downloads the local embedding model. The demo rebuilds its local Chroma collection on each run; the database is stored in ignored `chroma_db/`.

Run checks with `pytest -q` and `bash scripts/smoke_test.sh`.

The starter demonstrates local Sentence Transformers embeddings, Chroma indexing and retrieval. It does not yet call an LLM to generate a final natural-language answer; connect an LLM provider separately.

## Structure
- `notes/` — fundamentals, advanced retrieval and hierarchical enrichment
- `diagrams/` — Mermaid architecture diagrams
- `sample_docs/` — fictional policies
- `src/rag_lab/` — ingestion, retrieval and prompting code
- `tests/` — deterministic unit tests
- `scripts/` — end-to-end smoke test
- `.github/workflows/` — lightweight CI
- `exercises/` — hands-on tasks

## Engineering principles
- Retrieval is not authorization: enforce ACLs before returning chunks.
- Preserve document ID, version, section, page and effective date.
- Filter superseded policy versions.
- Treat retrieved text as untrusted; defend against prompt injection.
- Evaluate Recall@K, MRR/nDCG, faithfulness, citation correctness, latency and cost.
- Never commit secrets or confidential company documents.

Educational starter only; validate dependency versions and security before production use.

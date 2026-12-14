# RAG Learning Lab

A practical, step-by-step repository for learning Retrieval-Augmented Generation (RAG), Advanced RAG and production considerations.

> **Learning scenario:** ABC Technologies has fictional HR, insurance, reimbursement and IT policies. All sample documents are synthetic.

## Learning path
1. Read `notes/01_rag_fundamentals.md`.
2. Explore the Mermaid diagrams in `diagrams/`.
3. Run ingestion and retrieval.
4. Experiment with hybrid search, parent-child retrieval and reranking.
5. Evaluate retrieval quality before adding complexity.

## Quick start
Python 3.10+ is recommended.
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
PYTHONPATH=src python -m rag_lab.ingest_and_index
PYTHONPATH=src python -m rag_lab.ask "How many days of annual leave are available?"
```

The starter uses local sentence-transformer embeddings and Chroma. It demonstrates ingestion and retrieval; connect an LLM provider separately for answer generation.

## Project structure
- `notes/` — fundamentals and advanced RAG notes
- `diagrams/` — architecture and vector-search diagrams
- `sample_docs/` — fictional company policies
- `src/rag_lab/` — ingestion, retrieval and prompting code
- `tests/` — starter tests
- `exercises/` — hands-on learning tasks

## Engineering principles
- Retrieval is not authorization: enforce document ACLs before returning chunks.
- Use compatible embedding models and preprocessing at indexing and query time.
- Store provenance: document ID, version, section, page and effective date.
- Filter superseded policy versions explicitly.
- Treat retrieved text as untrusted input; defend against prompt injection.
- Evaluate Recall@K, MRR/nDCG, faithfulness, citation correctness, latency and cost.
- Do not put secrets or confidential company documents in this learning repository.

Educational starter only; validate dependency versions and security before production use.

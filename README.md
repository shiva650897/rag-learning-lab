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
Python 3.10–3.12 is supported; Python 3.11 is used in CI.
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m rag_lab.ingest_and_index
python -m rag_lab.ask "How many days of annual leave are available?" --k 3
```

The first ingestion downloads the local embedding model and may take a few minutes. Re-running ingestion rebuilds the demo Chroma collection so chunks are not duplicated. The local vector database is written to `chroma_db/` (ignored by Git).

Run automated checks and the ingestion/retrieval smoke test with:
```bash
pytest -q
bash scripts/smoke_test.sh
```

The starter uses local Sentence Transformers embeddings and Chroma through the maintained LangChain integrations (`langchain-huggingface` and `langchain-chroma`). It demonstrates document ingestion, vector indexing and query-time retrieval. It does **not** yet call an LLM to generate a final natural-language answer; connect an LLM provider separately for generation.

## Project structure
- `notes/` — fundamentals and advanced RAG notes
- `diagrams/` — architecture and vector-search diagrams
- `sample_docs/` — fictional company policies
- `src/rag_lab/` — ingestion, retrieval and prompting code
- `tests/` — unit tests for chunking and retrieval helpers
- `scripts/` — end-to-end ingestion/retrieval smoke test
- `.github/workflows/` — CI workflow for tests and pipeline smoke checks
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

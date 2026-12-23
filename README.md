# RAG Learning Lab

A practical repository for learning Retrieval-Augmented Generation, advanced retrieval and production design.

> **Scenario:** ABC Technologies has fictional HR, insurance, reimbursement and IT policies. Sample documents are synthetic.

## Learning path
1. Read `notes/01_rag_fundamentals.md`.
2. Explore the Mermaid diagrams in `diagrams/`.
3. Run standard ingestion and retrieval.
4. Run the offline hierarchy builder: `python scripts/build_hierarchy.py`.
5. Read [Hierarchical Enrichment & Retrieval](notes/03_hierarchical_enrichment_and_retrieval.md) and view [its architecture](diagrams/hierarchical_rag.mmd).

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
python scripts/build_hierarchy.py
```

The first embedding run downloads the local Sentence Transformers model. The hierarchy builder performs local enrichment and MiniBatchKMeans clustering, then writes `chroma_db/hierarchy_index.json`. This generated index is ignored by Git. It does not call a paid LLM API.

Run checks with `pytest -q` and `bash scripts/smoke_test.sh`.

## Structure
- `notes/` — fundamentals, advanced retrieval and hierarchical enrichment
- `diagrams/` — Mermaid architecture diagrams
- `sample_docs/` — fictional policies
- `src/rag_lab/` — ingestion, retrieval and enrichment code
- `scripts/` — ingestion smoke test and hierarchy builder
- `tests/` — deterministic unit tests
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

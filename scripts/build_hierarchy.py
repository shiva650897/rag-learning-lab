"""Build an offline hierarchy from sample_docs and save it locally."""
from __future__ import annotations

import json
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

from rag_lab.ingestion.chunk_documents import make_chunks
from rag_lab.ingestion.load_documents import load_text_documents
from rag_lab.retrieval.hierarchical_enrichment import create_hierarchy

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    documents = load_text_documents(ROOT / "sample_docs")
    chunks = make_chunks(documents, chunk_size=700, chunk_overlap=120)
    model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    texts = [chunk.page_content for chunk in chunks]
    vectors = model.embed_documents(texts)
    records = [{"id": f"{chunk.metadata.get('document_id', 'doc')}-{i}", "text": chunk.page_content,
                "metadata": {**chunk.metadata, "start_index": chunk.metadata.get("start_index", 0)}}
               for i, chunk in enumerate(chunks)]
    hierarchy = create_hierarchy(records, vectors, max_clusters=8, min_cluster_size=2)
    output = ROOT / "chroma_db" / "hierarchy_index.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(hierarchy, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built {hierarchy['cluster_count']} representatives for {hierarchy['chunk_count']} chunks.")
    print(f"Saved local hierarchy: {output}")
    for representative in hierarchy["representatives"]:
        print(f"- {representative['id']}: {representative['label']} ({representative['chunk_count']} chunks)")


if __name__ == "__main__":
    main()

"""Ask a question against the offline hierarchy and print source evidence."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from rag_lab.retrieval.hierarchical_query import retrieve_hierarchical

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "chroma_db" / "hierarchy_index.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hierarchical RAG evidence retrieval")
    parser.add_argument("question", help="Question to retrieve source evidence for")
    parser.add_argument("--groups", type=int, default=3, help="Representative groups to inspect")
    parser.add_argument("--k", type=int, default=5, help="Original chunks to return")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("question must not be empty")
    if not INDEX_PATH.exists():
        raise SystemExit("Hierarchy index not found. Run: python scripts/build_hierarchy.py")
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    embedder = HuggingFaceEmbeddings(model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})
    query_vector = embedder.embed_query(args.question)
    hits = retrieve_hierarchical(query_vector, index, top_groups=args.groups, top_chunks=args.k)
    if not hits:
        print("No evidence found.")
        return
    print(f"Question: {args.question}\n")
    for hit in hits:
        metadata = hit.get("metadata", {})
        print(f"--- Rank {hit['rank']} | cosine={hit['score']:.3f} | group={hit['routed_group']} ---")
        print(f"Source: {metadata.get('source', 'unknown')} | document: {metadata.get('document_id', 'unknown')} | offset: {metadata.get('start_index', 'n/a')}")
        print(hit["text"])
        print()


if __name__ == "__main__":
    main()

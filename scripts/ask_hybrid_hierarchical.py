"""Hybrid hierarchical retrieval with optional local CrossEncoder reranking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from rag_lab.retrieval.hybrid_hierarchical import (
    make_cross_encoder_reranker,
    retrieve_hybrid_hierarchical,
)

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "chroma_db" / "hierarchy_index.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid hierarchical RAG evidence retrieval")
    parser.add_argument("question", help="Question to retrieve source evidence for")
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true", help="Download/load the optional local CrossEncoder")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("question must not be empty")
    if not INDEX_PATH.exists():
        raise SystemExit("Hierarchy index not found. Run: python scripts/build_hierarchy.py")

    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    embedder = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    query_vector = embedder.embed_query(args.question)
    reranker = make_cross_encoder_reranker(args.reranker_model) if args.rerank else None
    hits = retrieve_hybrid_hierarchical(
        args.question, query_vector, index,
        top_groups=args.groups, top_chunks=args.k, reranker=reranker,
    )
    if not hits:
        print("No evidence found.")
        return
    print(f"Question: {args.question}\n")
    for hit in hits:
        metadata = hit.get("metadata", {})
        print(
            f"--- Rank {hit['rank']} | dense={hit['dense_score']:.3f} "
            f"| BM25={hit['bm25_score']:.3f} | RRF={hit['rrf_score']:.4f} "
            f"| group={hit['routed_group']} ---"
        )
        if "rerank_score" in hit:
            print(f"CrossEncoder score: {hit['rerank_score']:.3f}")
        print(
            f"Source: {metadata.get('source', 'unknown')} | "
            f"document: {metadata.get('document_id', 'unknown')} | "
            f"offset: {metadata.get('start_index', 'n/a')}"
        )
        print(hit["text"])
        print()


if __name__ == "__main__":
    main()

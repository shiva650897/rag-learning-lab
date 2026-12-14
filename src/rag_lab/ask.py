"""Query-time retrieval. Demonstrates that a query is required for vector search."""
from pathlib import Path
import argparse
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parents[2]
DB_DIR = ROOT / "chroma_db"
COLLECTION = "abc_policy_chunks"

def retrieve(question: str, k: int = 5) -> None:
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if not DB_DIR.exists():
        raise RuntimeError("Index not found. Run: python -m rag_lab.ingest_and_index")
    embedder = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embedder,
        collection_name=COLLECTION,
    )
    # similarity_search_with_relevance_scores embeds `question`, searches the index,
    # and returns the top-k documents with normalized relevance values.
    hits = store.similarity_search_with_relevance_scores(question, k=k)
    for rank, (doc, score) in enumerate(hits, start=1):
        print(f"\n--- Rank {rank} | relevance={score:.3f} ---")
        print("Source:", doc.metadata.get("source"))
        print("Document ID:", doc.metadata.get("document_id"))
        print(doc.page_content)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", help="Natural-language question to retrieve evidence for")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    retrieve(args.question, args.k)

if __name__ == "__main__":
    main()

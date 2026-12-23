"""Offline pipeline: load -> chunk -> embed -> persist to Chroma."""
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rag_lab.ingestion.chunk_documents import make_chunks
from rag_lab.ingestion.load_documents import load_text_documents

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "sample_docs"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "abc_policy_chunks"


def main() -> None:
    # This compact local model runs embeddings locally; first run downloads weights.
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    source_docs = load_text_documents(DOCS)
    chunks = make_chunks(source_docs, chunk_size=700, chunk_overlap=120)

    # Rebuild this demo collection on each ingestion run to avoid duplicate chunks.
    # This intentionally replaces only the local learning index, never source files.
    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    existing_names = {
        collection if isinstance(collection, str) else collection.name
        for collection in client.list_collections()
    }
    if COLLECTION in existing_names:
        client.delete_collection(COLLECTION)

    store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        client=client,
        collection_name=COLLECTION,
    )
    print(f"Indexed {len(chunks)} chunks from {len(source_docs)} documents.")
    print(f"Database directory: {DB_DIR}")
    print("Vector store ready:", store._collection.name)


if __name__ == "__main__":
    main()

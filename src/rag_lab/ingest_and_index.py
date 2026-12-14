"""Offline pipeline: load -> chunk -> embed -> persist to Chroma."""
from pathlib import Path
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from rag_lab.ingestion.load_documents import load_text_documents
from rag_lab.ingestion.chunk_documents import make_chunks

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
    # Chroma persists the vectors and metadata under DB_DIR.
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(DB_DIR),
        collection_name=COLLECTION,
    )
    print(f"Indexed {len(chunks)} chunks from {len(source_docs)} documents.")
    print(f"Database directory: {DB_DIR}")
    print("Vector store ready:", store._collection.name)

if __name__ == "__main__":
    main()

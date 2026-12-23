from langchain_core.documents import Document
import pytest
from rag_lab.ingestion.chunk_documents import make_chunks

def test_chunks_keep_metadata():
    docs = [Document(page_content=("Policy sentence. " * 100), metadata={"source": "policy.txt"})]
    chunks = make_chunks(docs, chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "policy.txt" for c in chunks)

def test_invalid_overlap():
    with pytest.raises(ValueError):
        make_chunks([Document(page_content="text")], chunk_size=10, chunk_overlap=10)

"""Split documents with recursive, structure-aware separators."""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def make_chunks(
    documents: list[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Create overlapping chunks and preserve source metadata.

    Character counts are used here for a simple reproducible example. For production,
    consider token-aware limits and document-specific structure.
    """
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > chunk_overlap >= 0")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)

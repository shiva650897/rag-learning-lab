"""Load UTF-8 sample policy files. Extend with PDF/DOCX loaders for real corpora."""
from pathlib import Path
from langchain_core.documents import Document

def load_text_documents(folder: str | Path) -> list[Document]:
    """Read each .txt file and attach provenance metadata."""
    root = Path(folder)
    docs = []
    for path in sorted(root.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(
            page_content=text,
            metadata={
                "source": path.name,
                "document_id": path.stem,
                "version": "sample",
                "status": "active",
                "department": "sample",
            },
        ))
    if not docs:
        raise FileNotFoundError(f"No .txt sample documents found in {root.resolve()}")
    return docs

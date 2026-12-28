"""Split long articles into chunks; each chunk gets a stable id (`<doc_id>#<start>`)."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 120
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        base_id = chunk.metadata["doc_id"]
        start = chunk.metadata.get("start_index", 0)
        chunk.metadata["doc_id"] = f"{base_id}#{start}"
    return chunks

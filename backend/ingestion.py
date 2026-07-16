"""
Handles turning an uploaded file (PDF or .txt/.md) into embedded,
metadata-tagged chunks inside the shared Chroma collection.
"""
from __future__ import annotations

import os
import uuid
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def _load_raw(file_path: str) -> List[Document]:
    """Loads a file into LangChain Document objects based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext in (".txt", ".md"):
        return TextLoader(file_path, encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Upload a .pdf, .txt, or .md file.")


def chunk_document(file_path: str, filename: str) -> Tuple[str, List[Document]]:
    """
    Loads + splits a document and tags every chunk with metadata needed
    later for citations: doc_id, source filename, chunk_id, page number.

    Returns (doc_id, list_of_chunk_documents)
    """
    raw_docs = _load_raw(file_path)
    if not raw_docs:
        raise ValueError("No extractable text found in the uploaded file.")

    doc_id = str(uuid.uuid4())[:8]
    split_docs = _splitter.split_documents(raw_docs)

    for i, chunk in enumerate(split_docs):
        chunk.metadata["doc_id"] = doc_id
        chunk.metadata["source"] = filename
        chunk.metadata["chunk_id"] = f"{doc_id}-{i}"
        # PyPDFLoader already sets 'page'; TextLoader won't have one.
        chunk.metadata.setdefault("page", None)

    return doc_id, split_docs

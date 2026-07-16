"""
Pydantic schemas shared across the API layer.
Kept in their own module so main.py and rag_engine.py can both import
without circular-import headaches.
"""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    doc_id: str
    message: str


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Client-generated UUID for this chat thread")
    message: str = Field(..., min_length=1)


class Citation(BaseModel):
    source: str
    chunk_id: str
    text: str
    score: float
    page: Optional[int] = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: List[Citation]
    used_web_search: bool
    query_rewritten: Optional[str] = None


class HistoryTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    turns: List[HistoryTurn]


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: List[DocumentInfo]

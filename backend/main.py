"""
FastAPI backend for the Trader Knowledge Base RAG app.

Run with:
    uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import os
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import rag_engine
from schemas import (
    UploadResponse,
    ChatRequest,
    ChatResponse,
    Citation,
    HistoryResponse,
    HistoryTurn,
    DocumentsResponse,
    DocumentInfo,
)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_SIZE_MB = 20

app = FastAPI(title="Trader Knowledge Base RAG API", version="1.0.0")

# Local dev origins are always allowed. Add your deployed frontend URL via
# the CORS_ORIGINS env var (comma-separated) once you deploy to Vercel, e.g.
# CORS_ORIGINS=https://your-app.vercel.app
_default_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
_extra_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(status_code=400, detail=f"File too large ({size_mb:.1f}MB). Max {MAX_FILE_SIZE_MB}MB.")

    safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    dest_path = os.path.join(rag_engine.UPLOAD_DIR, safe_name)
    with open(dest_path, "wb") as f:
        f.write(contents)

    try:
        result = rag_engine.ingest_file(dest_path, file.filename)
    except ValueError as exc:
        os.remove(dest_path)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        os.remove(dest_path)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return UploadResponse(
        filename=file.filename,
        chunks_indexed=result["chunks_indexed"],
        doc_id=result["doc_id"],
        message=f"Indexed {result['chunks_indexed']} chunks from {file.filename}.",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    try:
        result = rag_engine.run_chat(req.session_id, req.message)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Chat generation failed: {exc}") from exc

    citations = [Citation(**c) for c in result["citations"]]
    return ChatResponse(
        session_id=req.session_id,
        answer=result["answer"],
        citations=citations,
        used_web_search=result["used_web_search"],
        query_rewritten=result["query_rewritten"],
    )


@app.get("/history/{session_id}", response_model=HistoryResponse)
def history(session_id: str):
    turns = rag_engine.get_history(session_id)
    return HistoryResponse(
        session_id=session_id,
        turns=[HistoryTurn(role=t["role"], content=t["content"]) for t in turns],
    )


@app.get("/documents", response_model=DocumentsResponse)
def documents():
    docs = rag_engine.list_documents()
    return DocumentsResponse(documents=[DocumentInfo(**d) for d in docs])

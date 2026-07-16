"""
The actual RAG brain of the app.

Pipeline, mirroring the Day 1-6 roadmap concepts:
  1. HuggingFace sentence-transformer embeddings -> Chroma (persistent) vector store
  2. Conversational query rewriting (so "what about FVGs?" resolves using history)
  3. MMR retrieval for diversity, over-fetching candidates
  4. CrossEncoder reranking for precision
  5. LangGraph StateGraph that AGENTICALLY decides: are the retrieved chunks
     good enough to answer from, or should it fall back to live Tavily web
     search (e.g. "what's gold trading at right now" isn't in anyone's PDF)
  6. Groq LLaMA 3.1 generates the final answer, grounded in whichever
     context was selected, with citations threaded back to the caller.
"""
from __future__ import annotations

import os
import math
from typing import List, Dict, Any, TypedDict, Optional

import numpy as np
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from tavily import TavilyClient
from langgraph.graph import StateGraph, END

from ingestion import chunk_document
from llm_pool import groq_pool

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploaded_docs")
CONFIDENCE_THRESHOLD = float(os.getenv("DOC_CONFIDENCE_THRESHOLD", "0.35"))

os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Singletons (loaded once at process start, reused across requests)
# ---------------------------------------------------------------------------

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="trader_kb",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# llm is now the key-rotating pool (see llm_pool.py) — call llm.invoke(...) exactly
# like before, it transparently rotates keys and retries on 429s.
llm = groq_pool

tavily_client: Optional[TavilyClient] = None
if os.getenv("TAVILY_API_KEY"):
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# In-memory chat history store: session_id -> [{"role": ..., "content": ...}]
# Swap for Redis/Postgres if you need durability across restarts.
_chat_histories: Dict[str, List[Dict[str, str]]] = {}


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def ingest_file(file_path: str, filename: str) -> Dict[str, Any]:
    doc_id, chunks = chunk_document(file_path, filename)
    if not chunks:
        raise ValueError("Document produced zero chunks.")
    vectorstore.add_documents(chunks)
    return {"doc_id": doc_id, "chunks_indexed": len(chunks)}


def list_documents() -> List[Dict[str, Any]]:
    """Aggregates the raw Chroma collection into per-document counts."""
    raw = vectorstore.get(include=["metadatas"])
    counts: Dict[str, Dict[str, Any]] = {}
    for meta in raw.get("metadatas", []):
        doc_id = meta.get("doc_id", "unknown")
        source = meta.get("source", "unknown")
        if doc_id not in counts:
            counts[doc_id] = {"doc_id": doc_id, "filename": source, "chunks": 0}
        counts[doc_id]["chunks"] += 1
    return list(counts.values())


# ---------------------------------------------------------------------------
# LangGraph state + nodes
# ---------------------------------------------------------------------------

class RagState(TypedDict):
    session_id: str
    question: str
    chat_history: List[Dict[str, str]]
    rewritten_query: str
    reranked_docs: List[Dict[str, Any]]
    top_score: float
    used_web_search: bool
    web_context: str
    answer: str
    citations: List[Dict[str, Any]]


def node_rewrite_query(state: RagState) -> RagState:
    """Turns a follow-up question into a standalone query using chat history."""
    history = state["chat_history"]
    if not history:
        state["rewritten_query"] = state["question"]
        return state

    history_text = "\n".join(f"{t['role']}: {t['content']}" for t in history[-6:])
    prompt = (
        "Given the conversation history and a follow-up question, rewrite the "
        "follow-up into a standalone question that contains all necessary "
        "context. If it's already standalone, return it unchanged. "
        "Return ONLY the rewritten question, nothing else.\n\n"
        f"History:\n{history_text}\n\n"
        f"Follow-up question: {state['question']}"
    )
    result = llm.invoke([HumanMessage(content=prompt)])
    state["rewritten_query"] = result.content.strip().strip('"')
    return state


def node_retrieve(state: RagState) -> RagState:
    """MMR retrieval over-fetches, then a CrossEncoder reranks for precision."""
    query = state["rewritten_query"]

    candidates: List[Document] = vectorstore.max_marginal_relevance_search(
        query, k=6, fetch_k=20, lambda_mult=0.5
    )

    if not candidates:
        state["reranked_docs"] = []
        state["top_score"] = 0.0
        return state

    pairs = [[query, c.page_content] for c in candidates]
    raw_scores = reranker.predict(pairs)
    # Squash cross-encoder logits into a 0-1 confidence via sigmoid
    conf_scores = [1 / (1 + math.exp(-float(s))) for s in raw_scores]

    ranked = sorted(
        zip(candidates, conf_scores), key=lambda pair: pair[1], reverse=True
    )[:4]

    state["reranked_docs"] = [
        {
            "text": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "chunk_id": doc.metadata.get("chunk_id", "n/a"),
            "page": doc.metadata.get("page"),
            "score": round(score, 4),
        }
        for doc, score in ranked
    ]
    state["top_score"] = ranked[0][1] if ranked else 0.0
    return state


def route_after_retrieve(state: RagState) -> str:
    """The agentic decision: are the docs good enough, or do we need the web?"""
    if state["top_score"] >= CONFIDENCE_THRESHOLD and state["reranked_docs"]:
        return "generate_from_docs"
    if tavily_client is not None:
        return "web_search"
    return "generate_from_docs"  # no Tavily key configured -> best effort with what we have


def node_web_search(state: RagState) -> RagState:
    query = state["rewritten_query"]
    try:
        results = tavily_client.search(query=query, max_results=4, search_depth="advanced")
        snippets = []
        for r in results.get("results", []):
            snippets.append(f"[{r.get('title', 'source')}]({r.get('url', '')}): {r.get('content', '')}")
        state["web_context"] = "\n\n".join(snippets)
    except Exception as exc:  # noqa: BLE001
        state["web_context"] = f"(web search failed: {exc})"
    state["used_web_search"] = True
    return state


SYSTEM_PROMPT = (
    "You are the assistant inside a Trader Knowledge Base RAG app. The user "
    "studies Smart Money Concepts (CHoCH, BOS, Order Blocks, FVG, Liquidity). "
    "Answer using ONLY the provided context. If the context doesn't contain "
    "the answer, say so plainly instead of guessing. Be concise and precise; "
    "use trading terminology correctly. Never fabricate a citation."
)


def node_generate_from_docs(state: RagState) -> RagState:
    context = "\n\n---\n\n".join(d["text"] for d in state["reranked_docs"]) or "(no relevant document chunks found)"
    prompt = (
        f"Context from uploaded documents:\n{context}\n\n"
        f"Question: {state['question']}\n\n"
        "Answer using only the context above."
    )
    result = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
    state["answer"] = result.content.strip()
    state["citations"] = state["reranked_docs"]
    state["used_web_search"] = False
    return state


def node_generate_from_web(state: RagState) -> RagState:
    prompt = (
        f"Live web search results:\n{state['web_context']}\n\n"
        f"Question: {state['question']}\n\n"
        "Answer using only the web results above, and mention that this "
        "came from a live web search rather than the user's uploaded documents."
    )
    result = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
    state["answer"] = result.content.strip()
    # Represent web sources using the same citation shape the frontend expects
    state["citations"] = [
        {"text": state["web_context"][:400], "source": "Live web search (Tavily)", "chunk_id": "web", "page": None, "score": 1.0}
    ]
    return state


def _build_graph():
    graph = StateGraph(RagState)
    graph.add_node("rewrite_query", node_rewrite_query)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("web_search", node_web_search)
    graph.add_node("generate_from_docs", node_generate_from_docs)
    graph.add_node("generate_from_web", node_generate_from_web)

    graph.set_entry_point("rewrite_query")
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"generate_from_docs": "generate_from_docs", "web_search": "web_search"},
    )
    graph.add_edge("web_search", "generate_from_web")
    graph.add_edge("generate_from_docs", END)
    graph.add_edge("generate_from_web", END)
    return graph.compile()


_compiled_graph = _build_graph()


# ---------------------------------------------------------------------------
# Public entrypoint used by main.py
# ---------------------------------------------------------------------------

def run_chat(session_id: str, question: str) -> Dict[str, Any]:
    history = _chat_histories.setdefault(session_id, [])

    initial_state: RagState = {
        "session_id": session_id,
        "question": question,
        "chat_history": history,
        "rewritten_query": "",
        "reranked_docs": [],
        "top_score": 0.0,
        "used_web_search": False,
        "web_context": "",
        "answer": "",
        "citations": [],
    }

    final_state = _compiled_graph.invoke(initial_state)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": final_state["answer"]})

    return {
        "answer": final_state["answer"],
        "citations": final_state["citations"],
        "used_web_search": final_state["used_web_search"],
        "query_rewritten": final_state["rewritten_query"] if final_state["rewritten_query"] != question else None,
    }


def get_history(session_id: str) -> List[Dict[str, str]]:
    return _chat_histories.get(session_id, [])

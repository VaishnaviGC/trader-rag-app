# Trader Knowledge Base — Full-Stack Agentic RAG App

Day 7 portfolio project: a RAG app for querying your Smart Money Concepts notes
(CHoCH, BOS, Order Blocks, FVG, Liquidity), with an **agentic fallback to live
web search** when your documents don't have the answer.

**Live demo:** _add your deployed URL here after deploying_

---

## RAG Pipeline

1. **Ingestion** — PDFs/TXT/MD are loaded, split with `RecursiveCharacterTextSplitter`
   (800 chars, 120 overlap), and embedded with
   `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace) into a persistent
   **ChromaDB** collection. Every chunk is tagged with `doc_id`, `source`,
   `chunk_id`, and `page` for citation tracing.
2. **Conversational query rewriting** — follow-up questions ("what about
   FVGs then?") are rewritten into standalone queries using the last 6 turns
   of chat history, via Groq LLaMA 3.1.
3. **Retrieval** — MMR search (`fetch_k=20 → k=6`) for diverse candidates,
   then a **CrossEncoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks
   pairs for precision, keeping the top 4.
4. **Agentic routing (LangGraph `StateGraph`)** — if the top reranked
   confidence score is below a threshold (default `0.35`), the graph routes
   to a **Tavily** live web search node instead of answering from possibly
   irrelevant chunks. Otherwise it answers strictly from the retrieved
   context.
5. **Generation** — Groq LLaMA 3.1 generates the final answer, grounded only
   in the selected context (docs or web), and every response returns its
   exact source chunks (or web result) back to the frontend for citation
   display.

## Tech Stack

| Layer | Tech |
|---|---|
| Backend | FastAPI, LangChain, LangGraph, ChromaDB, HuggingFace embeddings, Groq LLaMA 3.1, Tavily |
| Frontend | React 18 + Vite, plain CSS (trading-terminal design system) |
| Deploy | Frontend → Vercel, Backend → Railway/Render |

## API Endpoints

- `POST /upload` — upload a `.pdf`/`.txt`/`.md`, chunks it, embeds it, indexes into Chroma
- `POST /chat` — `{session_id, message}` → runs the LangGraph pipeline, returns answer + citations
- `GET /history/{session_id}` — full chat history for a session
- `GET /documents` — list of indexed documents with chunk counts

## Local Setup

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # then fill in GROQ_API_KEY and TAVILY_API_KEY
uvicorn main:app --reload --port 8000
```

Get free API keys:
- Groq: https://console.groq.com/keys
- Tavily: https://app.tavily.com

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173`. The Vite dev server proxies `/api/*` to the
FastAPI backend on port 8000 (see `vite.config.js`).

## Production RAG Checklist

- [x] **API key rotation** — swap `ChatGroq(model=...)` for a small
      round-robin wrapper across multiple `GROQ_API_KEY` values if you hit
      rate limits (same pattern you used in TubeLens with `GROQ_KEY_1/2/3`).
- [x] **Error handling** — `/upload` and `/chat` both catch and surface
      structured errors instead of raw 500s; Tavily failures degrade
      gracefully instead of crashing the graph.
- [x] **Chunk caching** — Chroma persists to disk (`CHROMA_PERSIST_DIR`), so
      re-uploading the same session doesn't re-embed from scratch across
      restarts.
- [ ] **Durable chat history** — currently in-memory per process (`dict` in
      `rag_engine.py`). Swap for Redis or Postgres before scaling past one
      backend instance.
- [ ] **Auth** — no auth layer yet; add an API key or JWT check on `/upload`
      and `/chat` before a public deploy.

## Deploy

**Frontend (Vercel):**
```bash
cd frontend
vercel deploy --prod
```
Set the build output's API base URL via an environment variable or a Vercel
rewrite rule pointing `/api/*` at your Railway/Render backend URL.

**Backend (Railway or Render):**
- Push `backend/` as the service root
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Set `GROQ_API_KEY`, `TAVILY_API_KEY`, `CHROMA_PERSIST_DIR` as environment
  variables (use a persistent volume for `CHROMA_PERSIST_DIR` if the
  platform supports it, otherwise the index rebuilds on every deploy)

## Repo Structure

```
trader-rag-app/
├── backend/
│   ├── main.py           # FastAPI routes
│   ├── rag_engine.py      # LangGraph pipeline, retrieval, generation
│   ├── ingestion.py       # document loading + chunking
│   ├── schemas.py         # Pydantic models
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── App.jsx
    │   ├── api.js
    │   ├── index.css
    │   └── components/
    │       ├── FileUpload.jsx
    │       ├── ChatWindow.jsx
    │       ├── MessageBubble.jsx
    │       └── CitationsPanel.jsx
    └── package.json
```

###Output ScreenShots

###CHAT
![CHAT](screenshots/chat.png)

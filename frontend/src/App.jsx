import { useState } from "react";
import FileUpload from "./components/FileUpload";
import ChatWindow from "./components/ChatWindow";
import CitationsPanel from "./components/CitationsPanel";

function makeSessionId() {
  return crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}`;
}

export default function App() {
  const [sessionId] = useState(makeSessionId);
  const [documents, setDocuments] = useState([]);
  const [citations, setCitations] = useState([]);

  return (
    <div className="app-shell">
      <header className="status-bar">
        <div className="brand">
          <span className="status-dot" />
          TRADER KB · RAG TERMINAL
        </div>
        <div className="divider" />
        <span>session: {sessionId.slice(0, 8)}</span>
        <div className="divider" />
        <span>groq · llama-3.1</span>
        <div className="divider" />
        <span>chroma · mmr + cross-encoder</span>
        <span className="spacer">v1.0</span>
      </header>

      <div className="main-layout">
        <FileUpload documents={documents} setDocuments={setDocuments} />
        <ChatWindow
          sessionId={sessionId}
          documentsCount={documents.length}
          onNewCitations={setCitations}
        />
        <CitationsPanel citations={citations} />
      </div>
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import { sendChatMessage } from "../api";
import MessageBubble from "./MessageBubble";

export default function ChatWindow({ sessionId, documentsCount, onNewCitations }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const scrollRef = useRef(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, loading]);

  const send = async () => {
    const text = input.trim();
    if (!text || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setInput("");
    setLoading(true);
    setError(null);

    try {
      const res = await sendChatMessage(sessionId, text);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          usedWebSearch: res.used_web_search,
          queryRewritten: res.query_rewritten,
        },
      ]);
      onNewCitations(res.citations || []);
    } catch (err) {
      setError(err.message || "Something went wrong talking to the backend.");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  return (
    <section className="panel chat-panel">
      <div className="panel-header">
        Session Chat {documentsCount > 0 ? `· ${documentsCount} docs indexed` : "· no docs indexed"}
      </div>

      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="empty-state">
            <div className="glyph">▲▼</div>
            <p>
              Upload your SMC notes, then ask about CHoCH, BOS, Order Blocks, FVGs, or
              liquidity concepts. If it's not in your docs, the agent will pull live web
              results instead.
            </p>
          </div>
        )}

        {messages.map((m, i) => (
          <MessageBubble key={i} {...m} />
        ))}

        {loading && (
          <div className="msg assistant">
            <span className="typing-dots">
              <span></span><span></span><span></span>
            </span>
          </div>
        )}

        {error && (
          <div className="msg assistant" style={{ borderColor: "var(--bear)", color: "var(--bear)" }}>
            {error}
          </div>
        )}
      </div>

      <div className="chat-input-row">
        <textarea
          placeholder="Ask about an order block, a FVG, or anything in your docs…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button className="send-btn" onClick={send} disabled={loading || !input.trim()}>
          Send
        </button>
      </div>
    </section>
  );
}

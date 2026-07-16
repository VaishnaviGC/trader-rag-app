export default function MessageBubble({ role, content, usedWebSearch, queryRewritten }) {
  return (
    <div className={`msg ${role}`}>
      <div>{content}</div>
      {role === "assistant" && (usedWebSearch || queryRewritten) && (
        <div className="msg-meta">
          {usedWebSearch && <span className="web-badge">LIVE WEB SEARCH</span>}
          {queryRewritten && <span title={queryRewritten}>rewritten query used</span>}
        </div>
      )}
    </div>
  );
}

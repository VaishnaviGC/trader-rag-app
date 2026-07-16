export default function CitationsPanel({ citations }) {
  return (
    <section className="panel citations-panel">
      <div className="panel-header">Source Chunks Used</div>

      {(!citations || citations.length === 0) && (
        <div className="citations-empty">
          Citations for the last answer will appear here — showing exactly which
          chunk (or live web result) backed the response.
        </div>
      )}

      {citations?.map((c, i) => (
        <div className="citation-card" key={`${c.chunk_id}-${i}`}>
          <div className="cc-head">
            <span className="cc-source" title={c.source}>
              {c.source}
              {c.page !== null && c.page !== undefined ? ` · p.${c.page + 1}` : ""}
            </span>
            <span>{Math.round(c.score * 100)}%</span>
          </div>
          <div className="confidence-bar">
            <div className="fill" style={{ width: `${Math.min(100, Math.round(c.score * 100))}%` }} />
          </div>
          <div className="cc-body">{c.text}</div>
        </div>
      ))}
    </section>
  );
}

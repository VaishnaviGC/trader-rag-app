import { useCallback, useRef, useState } from "react";
import { uploadDocument, fetchDocuments } from "../api";

export default function FileUpload({ documents, setDocuments }) {
  const [dragging, setDragging] = useState(false);
  const [status, setStatus] = useState(null); // { type: 'success'|'error', message }
  const [busy, setBusy] = useState(false);
  const inputRef = useRef(null);

  const refreshDocs = useCallback(async () => {
    try {
      const data = await fetchDocuments();
      setDocuments(data.documents);
    } catch {
      /* non-fatal on refresh */
    }
  }, [setDocuments]);

  const handleFile = useCallback(
    async (file) => {
      if (!file) return;
      setBusy(true);
      setStatus(null);
      try {
        const res = await uploadDocument(file);
        setStatus({ type: "success", message: res.message });
        await refreshDocs();
      } catch (err) {
        setStatus({ type: "error", message: err.message || "Upload failed." });
      } finally {
        setBusy(false);
      }
    },
    [refreshDocs]
  );

  return (
    <section className="panel">
      <div className="panel-header">Knowledge Base</div>

      <div
        className={`upload-zone${dragging ? " dragging" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFile(e.dataTransfer.files?.[0]);
        }}
      >
        <div className="upload-icon">{busy ? "···" : "↑"}</div>
        <p>{busy ? "Indexing…" : "Drop a PDF / TXT / MD, or click to browse"}</p>
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.txt,.md"
          hidden
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
      </div>

      {status && (
        <div className={`upload-status ${status.type}`}>
          {status.type === "error" ? "✕ " : "✓ "}
          {status.message}
        </div>
      )}

      <div className="doc-list">
        {documents.length === 0 && (
          <p style={{ color: "var(--text-muted)", fontSize: 12, padding: "0 4px" }}>
            No documents indexed yet.
          </p>
        )}
        {documents.map((doc) => (
          <div className="doc-row" key={doc.doc_id}>
            <span className="doc-name" title={doc.filename}>
              {doc.filename}
            </span>
            <span className="doc-chunks">{doc.chunks} chunks</span>
          </div>
        ))}
      </div>
    </section>
  );
}

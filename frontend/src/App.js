import { useState, useEffect, useRef, useCallback } from "react";
import axios from "axios";
import "./App.css";

const API = process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";
const API_KEY = process.env.REACT_APP_API_KEY || "dev-key-12345";
const SESSION_ID = `session_${Math.random().toString(36).slice(2, 9)}`;

const authHeaders = { "X-API-Key": API_KEY };

export default function App() {
  const [messages, setMessages] = useState([
    { role: "bot", text: "👋 Hi there! How can I help you today?", sources: [], trace: [] },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [agentTrace, setAgentTrace] = useState([]);
  const [files, setFiles] = useState([]);
  const [uploadedDocs, setUploadedDocs] = useState([]);
  const [selectedDoc, setSelectedDoc] = useState("");
  const [uploadStatus, setUploadStatus] = useState("");
  const [compareDoc1, setCompareDoc1] = useState("");
  const [compareDoc2, setCompareDoc2] = useState("");
  const [urlInput, setUrlInput] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingText, agentTrace]);

  const fetchDocs = useCallback(async () => {
    try {
      const res = await axios.get(`${API}/documents`, { headers: authHeaders });
      setUploadedDocs(res.data.docs || []);
    } catch (_) {}
  }, []);

  const handleUpload = async () => {
    if (!files.length) return;
    const formData = new FormData();
    for (let f of files) formData.append("files", f);
    setUploadStatus("⏳ Uploading...");
    try {
      await axios.post(`${API}/upload`, formData, { headers: authHeaders });
      setUploadStatus("⏳ Processing in background...");
      pollStatus();
    } catch (e) {
      setUploadStatus("❌ Upload failed: " + (e.response?.data?.detail || e.response?.data?.error || e.message));
    }
  };

  const handleUrlUpload = async () => {
    const urls = urlInput.split("\n").map(u => u.trim()).filter(Boolean);
    if (!urls.length) return;
    setUploadStatus("⏳ Loading URLs...");
    try {
      await axios.post(`${API}/upload/url`, urls, { headers: { ...authHeaders, "Content-Type": "application/json" } });
      setUploadStatus("⏳ Processing URLs in background...");
      setUrlInput("");
      pollStatus(60);
    } catch (e) {
      setUploadStatus("❌ URL load failed: " + (e.response?.data?.detail || e.message));
    }
  };

  const pollStatus = (maxAttempts = 60) => {
    let attempts = 0;
    const interval = setInterval(async () => {
      attempts++;
      try {
        const res = await axios.get(`${API}/status`, { headers: authHeaders });
        const { status, message } = res.data;
        if (status === "done") {
          setUploadStatus("✅ " + message);
          fetchDocs();
          clearInterval(interval);
        } else if (status === "error") {
          setUploadStatus("❌ " + message);
          clearInterval(interval);
        } else if (attempts > maxAttempts) {
          setUploadStatus("❌ Upload timed out. Please try again.");
          clearInterval(interval);
        } else {
          setUploadStatus("⏳ " + (message || "Processing..."));
        }
      } catch (_) {}
    }, 1000);
  };

  // ── Streaming send ──────────────────────────────────────────────────────

  const sendMessage = async () => {
    const query = input.trim();
    if (!query || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: query, sources: [], trace: [] }]);
    setLoading(true);
    setStreamingText("");
    setAgentTrace(["🔧 Routing query..."]);

    try {
      const res = await axios.post(
        `${API}/chat?query=${encodeURIComponent(query)}${selectedDoc ? `&selected_doc=${encodeURIComponent(selectedDoc)}` : ""}`,
        null,
        { headers: { ...authHeaders, "x-session-id": SESSION_ID }, timeout: 300000 }
      );
      const trace = res.data.trace || [];
      const sources = res.data.sources || [];
      const answer = res.data.response || res.data.error || "No response.";
      setAgentTrace(trace);
      setMessages((prev) => [...prev, { role: "bot", text: answer, sources, trace }]);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: "⚠️ Error: " + e.message, sources: [], trace: [] },
      ]);
    }

    setLoading(false);
    setStreamingText("");
    setAgentTrace([]);
  };

  // ── Streaming send (SSE version — use this for pure Q&A) ───────────────

  const sendStreaming = async () => {
    const query = input.trim();
    if (!query || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: query, sources: [], trace: [] }]);
    setLoading(true);
    setStreamingText("");
    setAgentTrace([]);  // clear trace so streaming bubble shows immediately

    const url = `${API}/chat/stream?query=${encodeURIComponent(query)}${
      selectedDoc ? `&selected_doc=${encodeURIComponent(selectedDoc)}` : ""
    }&x_session_id=${SESSION_ID}`;

    try {
      const response = await fetch(url, { headers: authHeaders });

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";
      let finalSources = [];
      let finalMode = "general";
      let isDone = false;

      while (!isDone) {
        const { done, value } = await reader.read();
        if (done) break;
        const text = decoder.decode(value, { stream: true });
        const lines = text.split("\n").filter((l) => l.startsWith("data: "));
        for (const line of lines) {
          const data = line.slice(6).trim();  // remove "data: " prefix
          if (data === "[DONE]") { isDone = true; break; }
          try {
            const parsed = JSON.parse(data);
            if (parsed.token !== undefined) {
              accumulated += parsed.token;
              setStreamingText(accumulated);
            }
            if (parsed.done) {
              finalSources = parsed.sources || [];
              finalMode = parsed.mode || "general";
            }
          } catch (_) {}
        }
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text: accumulated || "No response received.",
          sources: finalSources,
          trace: [],
          mode: finalMode,
        },
      ]);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: "Error: " + e.message, sources: [], trace: [] },
      ]);
    }

    setLoading(false);
    setStreamingText("");
    setAgentTrace([]);
  };

  const removeDoc = async (name) => {
    try {
      await axios.delete(`${API}/documents/remove?name=${encodeURIComponent(name)}`, { headers: authHeaders });
      if (selectedDoc === name) setSelectedDoc("");
      fetchDocs();
    } catch (_) {}
  };


  const handleCompare = async () => {
    if (!compareDoc1 || !compareDoc2) return;
    setMessages((prev) => [
      ...prev,
      { role: "user", text: `Compare: ${compareDoc1} vs ${compareDoc2}`, sources: [], trace: [] },
    ]);
    setLoading(true);
    try {
      const res = await axios.post(`${API}/compare?doc1=${compareDoc1}&doc2=${compareDoc2}`, null, { headers: authHeaders, timeout: 300000 });
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: res.data.response || "No response.", sources: [], trace: [] },
      ]);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: "⚠️ Error: " + e.message, sources: [], trace: [] },
      ]);
    }
    setLoading(false);
  };

  const formatText = (text) =>
    text.split("\n").map((line, i) => (
      <span key={i}>
        {line.startsWith("📄") || line.startsWith("📚") ? (
          <span className="source-line">{line}</span>
        ) : (
          line
        )}
        <br />
      </span>
    ));

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="logo">📄 DocAI</div>

        <div className="sidebar-section">
          <p className="section-label">UPLOAD DOCUMENTS</p>
          <label className="file-label">
            {files.length ? `${files.length} file(s) selected` : "Choose PDFs"}
            <input
              type="file"
              multiple
              accept=".pdf"
              onChange={(e) => setFiles(e.target.files)}
              hidden
            />
          </label>
          <button className="btn-primary" onClick={handleUpload}>
            Upload
          </button>
        </div>

        <div className="sidebar-section">
          <p className="section-label">LOAD FROM URL</p>
          <textarea
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="Paste URLs (one per line)"
            rows={3}
            style={{ width: "100%", fontSize: "12px", borderRadius: "6px", padding: "6px", resize: "vertical" }}
          />
          <button className="btn-primary" onClick={handleUrlUpload}>
            Load URLs
          </button>
          {uploadStatus && <p className="status-msg">{uploadStatus}</p>}
        </div>

        <div className="sidebar-section">
          <p className="section-label">FILTER BY DOCUMENT</p>
          <select value={selectedDoc} onChange={(e) => setSelectedDoc(e.target.value)}>
            <option value="">All Documents</option>
            {uploadedDocs.map((d, i) => (
              <option key={i} value={d}>
                {d}
              </option>
            ))}
          </select>
          <button className="btn-ghost" onClick={fetchDocs}>
            ↻ Refresh List
          </button>
        </div>

        <div className="sidebar-section">
          <p className="section-label">COMPARE DOCUMENTS</p>
          <select value={compareDoc1} onChange={(e) => setCompareDoc1(e.target.value)}>
            <option value="">Select Doc 1</option>
            {uploadedDocs.map((d, i) => (
              <option key={i} value={d}>
                {d}
              </option>
            ))}
          </select>
          <select value={compareDoc2} onChange={(e) => setCompareDoc2(e.target.value)}>
            <option value="">Select Doc 2</option>
            {uploadedDocs.map((d, i) => (
              <option key={i} value={d}>
                {d}
              </option>
            ))}
          </select>
          <button className="btn-primary" onClick={handleCompare}>
            Compare
          </button>
        </div>

        <div className="sidebar-docs">
          <p className="section-label">UPLOADED DOCS</p>
          {uploadedDocs.length === 0 && <p className="no-docs">No documents yet</p>}
          {uploadedDocs.map((d, i) => (
            <div key={i} className="doc-chip" onClick={() => setSelectedDoc(d === selectedDoc ? "" : d)}>
              <span className={selectedDoc === d ? "dot active" : "dot"} />
              <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis" }}>{d}</span>
              <span
                onClick={(e) => { e.stopPropagation(); removeDoc(d); }}
                style={{ marginLeft: 6, cursor: "pointer", color: "#e55", fontWeight: "bold", fontSize: 14 }}
                title="Remove"
              >×</span>
            </div>
          ))}
        </div>
      </aside>

      {/* Main */}
      <main className="main">
        <header className="chat-header">
          <h2>AI Document Assistant</h2>
          <span className="badge">RAG · Agent · Hybrid Retrieval</span>
        </header>

        <div className="chat-window">
          {messages.map((m, i) => (
            <div key={i} className={`bubble-wrap ${m.role}`}>
              <div className={`bubble ${m.role}`}>
                {m.role === "bot" && <span className="avatar">🤖</span>}
                <div className="bubble-content">
                  <div className="bubble-text">{formatText(m.text)}</div>
                  {/* Agent trace per message */}
                  {m.trace && m.trace.length > 0 && (
                    <div className="trace-block">
                      {m.trace.map((t, ti) => (
                        <div key={ti} className="trace-step">
                          {t}
                        </div>
                      ))}
                    </div>
                  )}
                  {/* Sources per message */}
                  {m.sources && m.sources.length > 0 && (
                    <div className="sources-block">
                      <span className="sources-label">📚 Sources</span>
                      {m.sources.map((s, si) => (
                        <div key={si} className="source-line">
                          {s}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
                {m.role === "user" && <span className="avatar">👤</span>}
              </div>
            </div>
          ))}

          {/* Live streaming bubble */}
          {loading && streamingText && (
            <div className="bubble-wrap bot">
              <div className="bubble bot">
                <span className="avatar">🤖</span>
                <div className="bubble-text streaming">{streamingText}</div>
              </div>
            </div>
          )}

          {/* Waiting for first token */}
          {loading && !streamingText && agentTrace.length === 0 && (
            <div className="bubble-wrap bot">
              <div className="bubble bot">
                <span className="avatar">🤖</span>
                <div className="typing"><span /><span /><span /></div>
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        <div className="input-row">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && sendStreaming()}
            placeholder={
              selectedDoc ? `Ask about ${selectedDoc}...` : "Ask anything about your documents..."
            }
          />
          <button onClick={sendStreaming} disabled={loading} title="Stream answer token by token">
            {loading ? "..." : "⚡ Stream"}
          </button>
          <button onClick={sendMessage} disabled={loading} title="Agent mode with reasoning trace">
            {loading ? "..." : "🧠 Agent"}
          </button>
        </div>

        <p className="hint">
          ⚡ Stream = fast token-by-token · 🧠 Agent = multi-step reasoning with trace
        </p>
      </main>
    </div>
  );
}

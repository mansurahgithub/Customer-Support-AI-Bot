import React, { useState, useEffect, useRef } from "react";
import axios from "axios";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8001";

const SAMPLE_COMPLAINTS = [
  "My product arrived late and damaged. Can I get a refund?",
  "I was charged twice for the same order. Please help.",
  "The app keeps crashing and I cannot complete my purchase.",
  "My return pickup was not done even after three attempts.",
  "I applied a coupon code but the discount was not applied.",
  "I cannot log into my account. I think it was hacked.",
];

function ScoreBadge({ score }) {
  const pct = Math.min(100, Math.round((score / 5) * 100));
  const color =
    pct >= 60 ? "#00e5a0" : pct >= 30 ? "#f5c542" : "#ff6b6b";
  return (
    <div className="score-badge" title={`BM25 Score: ${score}`}>
      <div className="score-bar-track">
        <div
          className="score-bar-fill"
          style={{ width: `${pct}%`, background: color }}
        />
      </div>
      <span className="score-value" style={{ color }}>
        {score}
      </span>
    </div>
  );
}

function DocCard({ doc, rank }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`doc-card ${open ? "open" : ""}`}>
      <div className="doc-header" onClick={() => setOpen(!open)}>
        <div className="doc-rank">#{rank}</div>
        <div className="doc-info">
          <span className="doc-title">{doc.title}</span>
          <span className="doc-category">{doc.category}</span>
        </div>
        <ScoreBadge score={doc.score} />
        <span className="doc-chevron">{open ? "▲" : "▼"}</span>
      </div>
      {open && (
        <div className="doc-body">
          <div className="doc-section">
            <h5>Known Issues</h5>
            <ul>
              {doc.relevant_issues.slice(0, 5).map((issue, i) => (
                <li key={i}>{issue}</li>
              ))}
            </ul>
          </div>
          <div className="doc-section">
            <h5>Standard Solutions</h5>
            <ul>
              {doc.relevant_solutions.slice(0, 5).map((sol, i) => (
                <li key={i}>{sol}</li>
              ))}
            </ul>
          </div>
          {doc.sample_responses?.length > 0 && (
            <div className="doc-section">
              <h5>Sample Responses</h5>
              {doc.sample_responses.slice(0, 2).map((r, i) => (
                <p key={i} className="sample-response">
                  "{r}"
                </p>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function PromptViewer({ prompt }) {
  const [show, setShow] = useState(false);
  return (
    <div className="prompt-viewer">
      <button className="toggle-btn" onClick={() => setShow(!show)}>
        {show ? "Hide Prompt" : "View Prompt Used"} {show ? "▲" : "▼"}
      </button>
      {show && <pre className="prompt-pre">{prompt}</pre>}
    </div>
  );
}

function ParamTag({ label, value }) {
  return (
    <span className="param-tag">
      <span className="param-label">{label}</span>
      <span className="param-value">{value}</span>
    </span>
  );
}

export default function App() {
  const [complaint, setComplaint] = useState("");
  const [mode, setMode] = useState("strict");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [copied, setCopied] = useState(false);
  const [apiStatus, setApiStatus] = useState("checking");
  const textareaRef = useRef(null);

  useEffect(() => {
    axios
      .get(`${API_BASE}/health`)
      .then(() => setApiStatus("online"))
      .catch(() => setApiStatus("offline"));
  }, []);

  const handleSubmit = async () => {
    if (!complaint.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const { data } = await axios.post(`${API_BASE}/generate`, {
        complaint: complaint.trim(),
        mode,
        top_k: 3,
      });
      setResult(data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          "Could not connect to backend. Make sure the server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSample = (sample) => {
    setComplaint(sample);
    textareaRef.current?.focus();
  };

  const handleCopy = () => {
    if (result?.response) {
      navigator.clipboard.writeText(result.response);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && e.ctrlKey) handleSubmit();
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-left">
          <div className="logo">
            <span className="logo-icon">◈</span>
            <span className="logo-text">SupportAI</span>
          </div>
          <p className="tagline">
            BM25 + LLM Powered Customer Response Generator
          </p>
        </div>
        <div className="header-right">
          <div className={`api-status api-status--${apiStatus}`}>
            <span className="status-dot" />
            Backend {apiStatus}
          </div>
        </div>
      </header>

      <main className="main">
        <div className="panel panel--input">
          {/* Complaint input */}
          <div className="section-title">Customer Complaint</div>

          <div className="samples-row">
            <span className="samples-label">Try:</span>
            {SAMPLE_COMPLAINTS.slice(0, 3).map((s, i) => (
              <button
                key={i}
                className="sample-chip"
                onClick={() => handleSample(s)}
              >
                {s.slice(0, 40)}…
              </button>
            ))}
          </div>

          <textarea
            ref={textareaRef}
            className="complaint-input"
            placeholder="Describe the customer's issue here… (Ctrl+Enter to submit)"
            value={complaint}
            onChange={(e) => setComplaint(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={5}
          />

          {/* Mode selector */}
          <div className="mode-row">
            <div className="section-title mode-title">Response Mode</div>
            <div className="mode-cards">
              {[
                {
                  id: "strict",
                  label: "Strict",
                  icon: "⚖",
                  desc: "Policy-only · temp 0.2",
                },
                {
                  id: "friendly",
                  label: "Friendly",
                  icon: "💬",
                  desc: "Empathetic · temp 0.7",
                },
              ].map(({ id, label, icon, desc }) => (
                <div
                  key={id}
                  className={`mode-card ${mode === id ? "selected" : ""}`}
                  onClick={() => setMode(id)}
                >
                  <span className="mode-icon">{icon}</span>
                  <span className="mode-name">{label}</span>
                  <span className="mode-desc">{desc}</span>
                </div>
              ))}
            </div>
          </div>

          <button
            className={`submit-btn ${loading ? "loading" : ""}`}
            onClick={handleSubmit}
            disabled={loading || !complaint.trim()}
          >
            {loading ? (
              <>
                <span className="spinner" /> Generating…
              </>
            ) : (
              <>Generate Response ▶</>
            )}
          </button>

          {error && <div className="error-box">{error}</div>}
        </div>

        {/* Output panel */}
        {result && (
          <div className="panel panel--output">
            {/* Response */}
            <div className="section-title">
              AI Generated Response
              {result.fallback && (
                <span className="fallback-badge">Fallback Mode</span>
              )}
            </div>

            <div
              className={`response-box ${result.fallback ? "fallback" : result.mode}`}
            >
              <p className="response-text">{result.response}</p>
              <button className="copy-btn" onClick={handleCopy}>
                {copied ? "✓ Copied!" : "Copy"}
              </button>
            </div>

            {/* Parameters */}
            <div className="params-row">
              <ParamTag label="Mode" value={result.mode} />
              <ParamTag
                label="Temperature"
                value={result.parameters.temperature}
              />
              <ParamTag
                label="Max Tokens"
                value={result.parameters.max_tokens}
              />
              <ParamTag label="Model" value={result.parameters.model || "Sarvam"} />
            </div>

            {/* Retrieved Docs */}
            <div className="section-title">
              Retrieved Policy Documents
              <span className="doc-count">
                {result.retrieved_docs.length} retrieved
              </span>
            </div>
            <div className="docs-list">
              {result.retrieved_docs.map((doc, i) => (
                <DocCard key={i} doc={doc} rank={i + 1} />
              ))}
            </div>

            {/* Prompt used */}
            <PromptViewer prompt={result.prompt_used} />
          </div>
        )}

        {/* Landing state */}
        {!result && !loading && (
          <div className="panel panel--empty">
            <div className="empty-icon">◈</div>
            <p className="empty-title">Enter a complaint to get started</p>
            <p className="empty-sub">
              The system retrieves relevant policies using BM25 and generates a
              contextual response via Sarvam AI.
            </p>
            <div className="flow-steps">
              {[
                { icon: "✏", label: "Enter Complaint" },
                { icon: "⟳", label: "BM25 Retrieval" },
                { icon: "◉", label: "LLM Generation" },
                { icon: "✓", label: "Policy Response" },
              ].map(({ icon, label }, i) => (
                <React.Fragment key={i}>
                  <div className="flow-step">
                    <div className="flow-icon">{icon}</div>
                    <span>{label}</span>
                  </div>
                  {i < 3 && <div className="flow-arrow">→</div>}
                </React.Fragment>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

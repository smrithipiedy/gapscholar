import React, { useEffect, useState } from "react";

const PIPELINE_AGENTS = [
  { id: "reader", label: "1. Reader" },
  { id: "planner", label: "2. Planner" },
  { id: "citation_scout", label: "3. Citation Scout" },
  { id: "critic_0", label: "4a. Critic 1" },
  { id: "critic_1", label: "4b. Critic 2" },
  { id: "critic_2", label: "4c. Critic 3" },
  { id: "defender", label: "5. Defender" },
  { id: "novelty_checker", label: "6. Novelty" },
  { id: "ranker", label: "7. Ranker" },
];

const ACTIVE_RUN_KEY = "gapscholar_active_run_id";

function confidenceBadgeClass(level) {
  if (level === "high") return "ok";
  if (level === "low") return "bad";
  return "warn";
}

function noveltyBadgeClass(status) {
  if (status === "no match found") return "ok";
  if (status === "likely solved") return "bad";
  return "warn";
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [file, setFile] = useState(null);
  const [url, setUrl] = useState("");
  const [cutoffDate, setCutoffDate] = useState("");
  const [runMode, setRunMode] = useState("verified");
  const [liveModel, setLiveModel] = useState({ state: "ready", model: "", provider: "" });

  const [running, setRunning] = useState(false);
  const [baselineLoading, setBaselineLoading] = useState(false);
  const [error, setError] = useState("");

  const [agentStatuses, setAgentStatuses] = useState({});
  const [lensNames, setLensNames] = useState({});
  const [gapProgress, setGapProgress] = useState({});
  const [activityLog, setActivityLog] = useState([]);
  const [result, setResult] = useState(null);
  const [baseline, setBaseline] = useState(null);
  const [runLog, setRunLog] = useState(null);
  const [activeTab, setActiveTab] = useState("gaps");

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((data) => {
        setHealth(data);
        setLiveModel({
          state: data.api_key_configured ? (data.model_state || "ready") : "error",
          model: data.model || "",
          provider: data.provider || "",
        });
      })
      .catch(() => {
        setHealth({ status: "offline", api_key_configured: false });
        setLiveModel({ state: "offline", model: "", provider: "" });
      });
  }, []);

  // Poll /api/health lightly while a run is active so mid-call fallback shows immediately.
  useEffect(() => {
    if (!running && !baselineLoading) return;
    const id = setInterval(() => {
      fetch("/api/health")
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (data) {
            setLiveModel({
              state: data.model_state || "running",
              model: data.model || "",
              provider: data.provider || "",
            });
          }
        })
        .catch(() => {});
    }, 1500);
    return () => clearInterval(id);
  }, [running, baselineLoading]);

  function buildFormData() {
    const fd = new FormData();
    if (file) fd.append("file", file);
    if (url.trim()) fd.append("url", url.trim());
    if (cutoffDate) fd.append("cutoff_date", cutoffDate);
    fd.append("run_mode", runMode);
    return fd;
  }

  function applySseEvent(eventName, payload) {
    if (eventName === "start") {
      setLiveModel({
        state: payload.model_state || "running",
        model: payload.model || "",
        provider: payload.provider || "",
      });
      const ing = payload.ingestion;
      const ingNote = ing
        ? ` [${ing.publisher}${ing.doi ? ` · DOI ${ing.doi}` : ""} · ${ing.source_type}${ing.oa_source ? ` via ${ing.oa_source}` : ""}]`
        : "";
      setActivityLog((prev) => [
        ...prev,
        `Started run ${payload.run_id} — "${payload.paper_title}" (${payload.num_pages} pages)${ingNote}`,
      ]);
    } else if (eventName === "lenses") {
      const map = {};
      (payload.lenses || []).forEach((l, i) => {
        map[`critic_${i}`] = l.name;
      });
      setLensNames(map);
    } else if (eventName === "agent_update") {
      if (payload.model) {
        setLiveModel({
          state: payload.model_state || "running",
          model: payload.model,
          provider: payload.provider || "",
        });
      }
      const chipId =
        payload.agent === "critic" && payload.critic_index !== undefined
          ? `critic_${payload.critic_index}`
          : payload.agent;
      setAgentStatuses((prev) => ({
        ...prev,
        [chipId]: { status: payload.status, message: payload.message },
      }));
      if (payload.status === "done" || payload.status === "failed") {
        setActivityLog((prev) => [
          ...prev,
          `[${chipId}] ${payload.message} (${payload.tokens ?? 0} tokens, ${((payload.elapsed_ms ?? 0) / 1000).toFixed(1)}s)`,
        ]);
      } else if (payload.status === "running") {
        setActivityLog((prev) => [...prev, `[${chipId}] ${payload.message}`]);
      }
    } else if (eventName === "agent_progress") {
      setGapProgress((prev) => ({
        ...prev,
        [payload.agent]: {
          completed: payload.completed,
          total: payload.total,
          status: payload.status,
          gap_id: payload.gap_id,
        },
      }));
      if (payload.status === "done" || payload.status === "failed") {
        setActivityLog((prev) => [
          ...prev,
          `[${payload.agent}] ${payload.completed}/${payload.total} — ${payload.gap_id}: ${payload.status}${payload.error ? ` (${payload.error})` : ""}`,
        ]);
      }
    } else if (eventName === "result") {
      setResult(payload);
      try { sessionStorage.removeItem(ACTIVE_RUN_KEY); } catch {}
      const parts = (payload.model || "").split(":");
      setLiveModel((prev) => ({
        state: "ready",
        provider: parts.length > 1 ? parts[0] : prev.provider,
        model: parts.length > 1 ? parts.slice(1).join(":") : payload.model,
      }));
      fetch(`/api/logs/${payload.run_id}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((logData) => setRunLog(logData))
        .catch(() => {});
    } else if (eventName === "error") {
      try { sessionStorage.removeItem(ACTIVE_RUN_KEY); } catch {}
      setLiveModel((prev) => ({
        state: "error",
        model: payload.model || prev.model,
        provider: payload.provider || prev.provider,
      }));
      setError(payload.message || "Pipeline failed.");
    }
  }

  async function subscribeToRun(runId) {
    const resp = await fetch(`/api/runs/${runId}/events`);
    if (!resp.ok) {
      throw new Error(`Could not stream run events (HTTP ${resp.status})`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const lines = frame.split("\n");
        let eventName = "message";
        let dataRaw = "";
        for (const line of lines) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
        }
        if (!dataRaw) continue;
        applySseEvent(eventName, JSON.parse(dataRaw));
      }
    }
  }

  // Recover an in-progress or completed run after a page refresh.
  useEffect(() => {
    let savedId = null;
    try { savedId = sessionStorage.getItem(ACTIVE_RUN_KEY); } catch {}
    if (!savedId) return;
    fetch(`/api/runs/${savedId}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((rec) => {
        if (!rec) {
          try { sessionStorage.removeItem(ACTIVE_RUN_KEY); } catch {}
          return;
        }
        setAgentStatuses({});
        setLensNames({});
        setGapProgress({});
        setActivityLog([]);
        if (rec.status === "running") {
          setRunning(true);
          subscribeToRun(savedId)
            .catch((err) => setError(err.message || "Lost connection to run."))
            .finally(() => setRunning(false));
        } else {
          (rec.events || []).forEach((ev) => applySseEvent(ev.event, ev.data));
        }
      })
      .catch(() => {});
  }, []);

  async function handleAnalyze(e) {
    e.preventDefault();
    setError("");
    if (!file && !url.trim()) {
      setError("Please upload a PDF file or enter a public research paper link.");
      return;
    }

    setRunning(true);
    setResult(null);
    setRunLog(null);
    setAgentStatuses({});
    setLensNames({});
    setGapProgress({});
    setActivityLog([]);
    setActiveTab("gaps");

    try {
      const fd = buildFormData();
      fd.append("mode", "full");
      const resp = await fetch("/api/runs", {
        method: "POST",
        body: fd,
      });

      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server returned HTTP ${resp.status}`);
      }

      const { run_id } = await resp.json();
      try { sessionStorage.setItem(ACTIVE_RUN_KEY, run_id); } catch {}
      await subscribeToRun(run_id);
    } catch (err) {
      setError(err.message || "Request failed.");
    } finally {
      setRunning(false);
    }
  }

  async function handleBaseline() {
    setError("");
    if (!file && !url.trim()) {
      setError("Please upload a PDF file or enter a public PDF / arXiv link first.");
      return;
    }
    setBaselineLoading(true);
    setLiveModel((prev) => ({ ...prev, state: "running" }));
    try {
      const resp = await fetch("/api/baseline", {
        method: "POST",
        body: buildFormData(),
      });
      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server returned HTTP ${resp.status}`);
      }
      const data = await resp.json();
      setBaseline(data);
      setActiveTab("baseline");
      setLiveModel((prev) => ({ ...prev, state: "ready" }));
    } catch (err) {
      setLiveModel((prev) => ({ ...prev, state: "error" }));
      setError(err.message || "Baseline request failed.");
    } finally {
      setBaselineLoading(false);
    }
  }

  function handleDownloadMarkdown() {
    if (!result?.markdown_report) return;
    const blob = new Blob([result.markdown_report], { type: "text/markdown;charset=utf-8" });
    const href = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = href;
    a.download = `gapscholar-${result.run_id}.md`;
    a.click();
    URL.revokeObjectURL(href);
  }

  return (
    <main className="app-shell">
      <header className="header">
        <div className="brand">
          <h1>
            <span className="brand-mark" aria-hidden="true">G</span>
            GapScholar
          </h1>
          <p>One research paper in, ranked and code-verified research gaps out.</p>
        </div>
        {health && (() => {
          const stateLabel = {
            ready: "Ready",
            running: "Running",
            fallback: "Fallback",
            error: "Error",
            offline: "Offline",
          }[liveModel.state] || "Ready";
          const pillCls =
            liveModel.state === "ready"
              ? "ok"
              : liveModel.state === "fallback" || liveModel.state === "running"
              ? "warn"
              : "warn";
          const text =
            liveModel.state === "offline"
              ? "Backend offline"
              : !health.api_key_configured
              ? "No API key in .env"
              : `${stateLabel} · ${liveModel.model || health.model}`;
          return <div className={`status-pill ${pillCls}`} aria-live="polite">{text}</div>;
        })()}
      </header>

      <section className="card" aria-label="Paper input">
        <form onSubmit={handleAnalyze}>
          <div className="input-grid">
            <div>
              <label className="field-label" htmlFor="pdf-file">
                Upload PDF (max {health?.max_pdf_mb ?? 50} MB)
              </label>
              <div className="dropzone">
                <input
                  id="pdf-file"
                  type="file"
                  accept="application/pdf,.pdf"
                  onChange={(e) => {
                    setFile(e.target.files?.[0] || null);
                    if (e.target.files?.[0]) setUrl("");
                  }}
                />
                {file && (
                  <button
                    type="button"
                    className="btn"
                    style={{ padding: "3px 8px", fontSize: "0.75rem" }}
                    onClick={() => setFile(null)}
                  >
                    Clear
                  </button>
                )}
              </div>
              <p className="form-hint">Verified with magic bytes and parsed page-by-page via PyMuPDF.</p>
            </div>

            <div>
              <label className="field-label" htmlFor="pdf-url">
                Or paste research paper link (DOI, publisher page, arXiv, PMC, PDF)
              </label>
              <input
                id="pdf-url"
                type="url"
                className="url-input"
                placeholder="https://doi.org/10.xxxx/... or https://arxiv.org/abs/2401.12345"
                value={url}
                onChange={(e) => {
                  setUrl(e.target.value);
                  if (e.target.value) setFile(null);
                }}
              />
              <p className="form-hint">
                Detects publisher &amp; DOI, checks full-text HTML/XML, looks for authorized open-access copies, or falls back to PDF. Restricted papers prompt for an authorized upload.
              </p>
            </div>
          </div>

          <div className="controls-row">
            <div className="mode-select">
              <label htmlFor="cutoff-date"><strong>Cutoff date (optional):</strong></label>
              <input
                id="cutoff-date"
                type="date"
                className="url-input"
                style={{ width: "auto", padding: "5px 8px", fontSize: "0.84rem" }}
                value={cutoffDate}
                onChange={(e) => setCutoffDate(e.target.value)}
              />
              <label htmlFor="run-mode" style={{ marginLeft: 10 }}><strong>Verification:</strong></label>
              <select
                id="run-mode"
                className="url-input"
                style={{ width: "auto", padding: "5px 8px", fontSize: "0.84rem" }}
                value={runMode}
                onChange={(e) => setRunMode(e.target.value)}
              >
                <option value="verified">Verified mode</option>
                <option value="quick">Quick (unverified candidates)</option>
              </select>
            </div>

            <div className="btn-group">
              <button
                type="button"
                className="btn"
                disabled={running || baselineLoading}
                onClick={handleBaseline}
              >
                {baselineLoading ? "Running baseline..." : "Single-Prompt Baseline"}
              </button>
              <button
                type="submit"
                className="btn primary"
                disabled={running || baselineLoading}
              >
                {running ? "Analyzing..." : "Run Multi-Agent Pipeline"}
              </button>
            </div>
          </div>
        </form>
      </section>

      {error && (
        <div className="alert" role="alert">
          <strong>Error:</strong> {error}
        </div>
      )}

      {(running || activityLog.length > 0) && (
        <section className="card" aria-label="Live agent status" aria-live="polite">
          <div className="pipeline-title">
            <span>Live Agent Pipeline</span>
            {result && (
              <span style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                {result.total_tokens.toLocaleString()} tokens · {(result.elapsed_ms / 1000).toFixed(2)}s
              </span>
            )}
          </div>
          <div className="pipeline-steps">
            {PIPELINE_AGENTS.map((a) => {
              const info = agentStatuses[a.id];
              const prog = gapProgress[a.id];
              const status = info?.status || "waiting";
              const cls =
                status === "done"
                  ? "done"
                  : status === "running"
                  ? "active"
                  : status === "failed"
                  ? "bad"
                  : "";
              const label = lensNames[a.id] ? `${a.label}: ${lensNames[a.id]}` : a.label;
              let sub = "Idle";
              if (status === "done") sub = prog?.total ? `Done (${prog.completed}/${prog.total})` : "Done";
              else if (status === "failed") sub = "Failed";
              else if (status === "running") {
                sub = prog?.total ? `Running (${prog.completed}/${prog.total} gaps)...` : "Running...";
              } else if (running) {
                sub = "Waiting...";
              }
              return (
                <div key={a.id} className={`step-chip ${cls}`}>
                  <strong>{label}</strong>
                  <span>{sub}</span>
                </div>
              );
            })}
          </div>
          {activityLog.length > 0 && (
            <div className="activity-log">
              {activityLog.map((line, idx) => (
                <div key={idx} className="activity-line">{line}</div>
              ))}
            </div>
          )}
        </section>
      )}

      {(result || baseline) && (
        <section className="card">
          {result && (
            <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 12, marginBottom: 14 }}>
              <div>
                <h2 style={{ margin: 0, fontSize: "1.25rem" }}>{result.paper_title}</h2>
                <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: "0.9rem" }}>
                  {result.summary}
                </p>
                <div className="metrics-strip">
                  <span className="metric-pill">Pages: {result.num_pages}</span>
                  <span className="metric-pill">Top Gaps: {result.top_gaps.length}</span>
                  <span className="metric-pill">Rejected: {result.rejected_gaps.length}</span>
                  <span className="metric-pill">Mode: {result.mode}</span>
                </div>
              </div>
              <div>
                <button type="button" className="btn" onClick={handleDownloadMarkdown}>
                  Download Markdown (.md)
                </button>
              </div>
            </div>
          )}

          <div className="tabs-bar" role="tablist" aria-label="Analysis results">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={activeTab === "gaps"}
              onClick={() => setActiveTab("gaps")}
            >
              Gap Cards ({result?.top_gaps.length ?? 0})
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={activeTab === "rejected"}
              onClick={() => setActiveTab("rejected")}
            >
              Rejected ({result?.rejected_gaps.length ?? 0})
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={activeTab === "papers"}
              onClick={() => setActiveTab("papers")}
            >
              Related Papers (
              {(result?.citation_scout?.related_papers?.length ?? 0) +
                (result?.citation_scout?.citing_papers?.length ?? 0)}
              )
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={activeTab === "baseline"}
              onClick={() => setActiveTab("baseline")}
            >
              Single-Prompt Baseline {baseline ? `(${baseline.gaps.length})` : ""}
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={activeTab === "logs"}
              onClick={() => setActiveTab("logs")}
            >
              Agent JSON Log
            </button>
          </div>

          {activeTab === "gaps" && (
            <div role="tabpanel">
              {!result?.top_gaps?.length ? (
                <p style={{ color: "var(--text-muted)" }}>
                  {result ? "No gaps survived verification." : "Run the multi-agent pipeline to see ranked gaps."}
                </p>
              ) : (
                result.top_gaps.map((gap) => (
                  <article key={gap.gap_id} className="gap-card">
                    <div className="gap-header">
                      <h3 className="gap-title">
                        <span className="gap-rank">{gap.rank}</span>
                        {gap.title}
                      </h3>
                      <div className="badges">
                        {gap.output_type && (
                          <span className="badge">
                            {gap.output_type === "improvement_opportunity"
                              ? "Improvement"
                              : gap.output_type === "research_hypothesis"
                              ? "Hypothesis"
                              : "Research Gap"}
                          </span>
                        )}
                        <span className="badge">{gap.lens_name}</span>
                        <span
                          className={`badge ${
                            gap.verification_status === "verified_in_paper"
                              ? "ok"
                              : gap.verification_status === "rejected"
                              ? "bad"
                              : "warn"
                          }`}
                        >
                          Paper:{" "}
                          {gap.verification_status === "verified_in_paper"
                            ? "Verified in paper"
                            : gap.verification_status === "rejected"
                            ? "Rejected"
                            : "Needs human check"}
                        </span>
                        <span className={`badge ${noveltyBadgeClass(gap.novelty_status)}`}>
                          Novelty: {gap.novelty_status}
                          {gap.check_scope === "abstract_only" ? " (abstract-only)" : ""}
                        </span>
                        <span className={`badge ${confidenceBadgeClass(gap.confidence)}`}>
                          Confidence: {gap.confidence}
                        </span>
                        {gap.revision_count > 0 && (
                          <span className="badge warn">Revised {gap.revision_count}×</span>
                        )}
                      </div>
                    </div>

                    <div className="gap-section">
                      <strong>Problem:</strong> {gap.problem}
                    </div>

                    {gap.why_it_matters && (
                      <div className="gap-section">
                        <strong>Why it matters:</strong> {gap.why_it_matters}
                      </div>
                    )}

                    <div className="gap-section">
                      <strong>Evidence (code-verified):</strong>
                      {gap.evidence.map((ev, i) => (
                        <blockquote key={i} className="quote-box">
                          “{ev.quote}” — <strong>p.{ev.page}</strong>{" "}
                          <span className={`badge ${ev.verified ? "ok" : "bad"}`} style={{ marginLeft: 6 }}>
                            {ev.verified ? "✓ Verified" : "✗ Unverified"}
                          </span>
                        </blockquote>
                      ))}
                    </div>

                    {gap.defender_challenge && (
                      <div className="gap-section">
                        <strong>Defender check:</strong> {gap.defender_challenge}
                      </div>
                    )}

                    <div className="gap-section">
                      <strong>Closest work (API-verified citations):</strong>
                      {gap.closest_work?.length ? (
                        <ul className="citation-list">
                          {gap.closest_work.map((p) => (
                            <li key={p.paper_id}>
                              {p.url ? (
                                <a href={p.url} target="_blank" rel="noreferrer">{p.title}</a>
                              ) : (
                                p.title
                              )}
                              {p.year ? ` (${p.year})` : ""} · <span>{p.source_api}</span>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <span style={{ color: "var(--text-muted)" }}> None returned by APIs.</span>
                      )}
                      {gap.novelty_rationale && (
                        <p style={{ margin: "4px 0 0", fontSize: "0.84rem", color: "var(--text-muted)" }}>
                          {gap.novelty_rationale}
                        </p>
                      )}
                    </div>

                    <div className="gap-section">
                      <strong>Suggested experiment:</strong> {gap.suggested_experiment}
                      {(gap.compute_needed || gap.difficulty) && (
                        <div className="form-hint" style={{ marginTop: 4 }}>
                          {gap.compute_needed ? `Compute: ${gap.compute_needed}` : ""}
                          {gap.compute_needed && gap.difficulty ? " · " : ""}
                          {gap.difficulty ? `Difficulty: ${gap.difficulty}` : ""}
                        </div>
                      )}
                    </div>

                    <div className="scores-row">
                      <span>Evidence: <strong>{gap.evidence_score}/5</strong></span>
                      <span>Novelty: <strong>{gap.novelty_score}/5</strong></span>
                      <span>Feasibility: <strong>{gap.feasibility_score}/5</strong></span>
                      <span>Overall: <strong>{gap.overall_score.toFixed(2)}/5</strong></span>
                      {gap.ranking_note && <span>— {gap.ranking_note}</span>}
                    </div>
                  </article>
                ))
              )}
              <p className="footnote">
                Note: Novelty is labeled <code>no match found</code>, <code>partial overlap</code>, or{" "}
                <code>likely solved</code> against Semantic Scholar, OpenAlex, and arXiv — never “proven novel”.
              </p>
            </div>
          )}

          {activeTab === "rejected" && (
            <div role="tabpanel">
              {!result?.rejected_gaps?.length ? (
                <p style={{ color: "var(--text-muted)" }}>No gaps were rejected in this run.</p>
              ) : (
                result.rejected_gaps.map((rg, idx) => (
                  <details key={`${rg.gap_id}-${idx}`} className="rejected-item" open={idx < 3}>
                    <summary>
                      <span>{rg.title}</span>
                      <span className="badge bad">{rg.stage}</span>
                    </summary>
                    <p style={{ margin: "8px 0 0", fontSize: "0.88rem" }}>
                      <strong>Reason:</strong> {rg.reason}
                    </p>
                    {rg.evidence?.length > 0 && (
                      <div style={{ marginTop: 8 }}>
                        {rg.evidence.map((ev, i) => (
                          <blockquote key={i} className="quote-box">
                            “{ev.quote}” — p.{ev.page} ({ev.match_note || (ev.verified ? "verified" : "failed")})
                          </blockquote>
                        ))}
                      </div>
                    )}
                  </details>
                ))
              )}
            </div>
          )}

          {activeTab === "papers" && (
            <div role="tabpanel">
              {(() => {
                const papers = [
                  ...(result?.citation_scout?.related_papers || []),
                  ...(result?.citation_scout?.citing_papers || []),
                ];
                if (!papers.length) {
                  return <p style={{ color: "var(--text-muted)" }}>No related papers retrieved yet.</p>;
                }
                return (
                  <ul className="citation-list">
                    {papers.map((p) => (
                      <li key={p.paper_id} style={{ marginBottom: 8 }}>
                        {p.url ? (
                          <a href={p.url} target="_blank" rel="noreferrer">{p.title}</a>
                        ) : (
                          p.title
                        )}
                        {p.publication_date || p.year ? ` (${p.publication_date || p.year})` : ""} ·{" "}
                        <span className="badge">{p.relation}</span>{" "}
                        <span className="badge">{p.source_api}</span>
                      </li>
                    ))}
                  </ul>
                );
              })()}
            </div>
          )}

          {activeTab === "baseline" && (
            <div role="tabpanel">
              {!baseline ? (
                <p style={{ color: "var(--text-muted)" }}>
                  Click <strong>Single-Prompt Baseline</strong> above to compare one prompt against the multi-agent pipeline on the same paper.
                </p>
              ) : (
                <>
                  <div className="metrics-strip" style={{ marginBottom: 14 }}>
                    <span className="metric-pill">Tokens: {baseline.total_tokens.toLocaleString()}</span>
                    <span className="metric-pill">Time: {(baseline.elapsed_ms / 1000).toFixed(2)}s</span>
                    <span className="metric-pill">
                      Verified quotes: {baseline.verified_quote_count}/{baseline.gaps.length}
                    </span>
                  </div>
                  {result && (
                    <div className="gap-card" style={{ background: "#f8fafc" }}>
                      <strong>Side-by-Side Comparison</strong>
                      <div className="scores-row" style={{ borderTop: "none", marginTop: 6, paddingTop: 0 }}>
                        <span>Multi-Agent: <strong>{result.top_gaps.length} verified gaps</strong> ({result.rejected_gaps.length} rejected), {result.total_tokens.toLocaleString()} tok, {(result.elapsed_ms / 1000).toFixed(1)}s</span>
                        <span>Single-Prompt: <strong>{baseline.gaps.length} gaps</strong> ({baseline.verified_quote_count} verified quotes), {baseline.total_tokens.toLocaleString()} tok, {(baseline.elapsed_ms / 1000).toFixed(1)}s</span>
                      </div>
                    </div>
                  )}
                  {baseline.gaps.map((g, i) => (
                    <article key={i} className="gap-card">
                      <div className="gap-header">
                        <h3 className="gap-title">
                          <span className="gap-rank">{i + 1}</span>
                          {g.title}
                        </h3>
                        <span className={`badge ${confidenceBadgeClass(g.confidence)}`}>
                          Confidence: {g.confidence}
                        </span>
                      </div>
                      <p className="gap-section"><strong>Problem:</strong> {g.problem}</p>
                      {g.evidence_quote && (
                        <blockquote className="quote-box">
                          “{g.evidence_quote}” {g.evidence_page ? `— p.${g.evidence_page}` : ""}{" "}
                          {g.quote_verified !== null && (
                            <span className={`badge ${g.quote_verified ? "ok" : "bad"}`} style={{ marginLeft: 6 }}>
                              {g.quote_verified ? "✓ Verified" : "✗ Unverified"}
                            </span>
                          )}
                        </blockquote>
                      )}
                      {g.suggested_experiment && (
                        <p className="gap-section"><strong>Suggested experiment:</strong> {g.suggested_experiment}</p>
                      )}
                    </article>
                  ))}
                </>
              )}
            </div>
          )}

          {activeTab === "logs" && (
            <div role="tabpanel">
              {runLog ? (
                <pre className="json-view">{JSON.stringify(runLog, null, 2)}</pre>
              ) : (
                <p style={{ color: "var(--text-muted)" }}>Run the pipeline to inspect per-agent inputs, outputs, tokens, and timing.</p>
              )}
            </div>
          )}
        </section>
      )}
    </main>
  );
}

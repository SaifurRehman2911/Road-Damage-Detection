import React, { useEffect, useState } from "react";
import { fetchReportsList, formatType, updateReportStatus, verifyAdminPassword } from "../api";

const STATUSES = ["unverified", "verified", "rejected", "repaired"];

export default function AdminView() {
  const [password, setPassword] = useState(() => sessionStorage.getItem("rw_admin_pw") || "");
  const [pwInput, setPwInput] = useState("");
  const [authed, setAuthed] = useState(Boolean(sessionStorage.getItem("rw_admin_pw")));
  const [statusFilter, setStatusFilter] = useState("all");
  const [reports, setReports] = useState([]);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  async function loadReports(filterVal = statusFilter) {
    setLoading(true);
    setError("");
    try {
      const data = await fetchReportsList({ status: filterVal, limit: 100 });
      setReports(data.items || []);
    } catch (err) {
      setError(err.message || "Could not load reports.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (authed) {
      loadReports(statusFilter);
    }
  }, [authed, statusFilter]);

  async function handleLogin(e) {
    e.preventDefault();
    setError("");
    setNotice("");
    try {
      await verifyAdminPassword(pwInput);
      sessionStorage.setItem("rw_admin_pw", pwInput);
      setPassword(pwInput);
      setAuthed(true);
      setPwInput("");
    } catch (err) {
      setError(err.message || "Invalid admin password.");
    }
  }

  function handleLogout() {
    sessionStorage.removeItem("rw_admin_pw");
    setPassword("");
    setAuthed(false);
    setReports([]);
  }

  async function handleChangeStatus(id, newStatus) {
    setBusyId(id);
    setError("");
    setNotice("");
    try {
      const updated = await updateReportStatus(id, newStatus, password);
      setReports((prev) => prev.map((r) => (r.id === id ? updated : r)));
      setNotice(`Report #${id} updated to "${newStatus}".`);
    } catch (err) {
      if ((err.message || "").toLowerCase().includes("invalid admin password")) {
        handleLogout();
      }
      setError(err.message || "Failed to update status.");
    } finally {
      setBusyId(null);
    }
  }

  if (!authed) {
    return (
      <div className="card" style={{ maxWidth: 440, margin: "24px auto" }}>
        <h2 style={{ marginTop: 0 }}>Admin Moderation Sign-In</h2>
        <p style={{ color: "var(--muted)", fontSize: "0.9rem" }}>
          Review incoming reports and transition their workflow state (<code>unverified</code> →{" "}
          <code>verified</code> / <code>rejected</code> / <code>repaired</code>). Password is read from{" "}
          <code>ADMIN_PASSWORD</code> in <code>.env</code>.
        </p>
        {error && <div className="alert alert-err">{error}</div>}
        <form onSubmit={handleLogin}>
          <label style={{ display: "block", fontWeight: 700, fontSize: "0.86rem", marginBottom: 6 }}>
            Admin Password
          </label>
          <input
            type="password"
            className="input"
            value={pwInput}
            onChange={(e) => setPwInput(e.target.value)}
            placeholder="Enter ADMIN_PASSWORD"
            required
            style={{ marginBottom: 12 }}
          />
          <button type="submit" className="btn btn-primary" style={{ width: "100%" }}>
            Unlock Admin Panel
          </button>
        </form>
      </div>
    );
  }

  return (
    <div>
      <div className="card" style={{ marginBottom: 14, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10, justifyContent: "space-between" }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.18rem" }}>Admin Report Moderation</h2>
          <div style={{ fontSize: "0.84rem", color: "var(--muted)" }}>
            All AI detections start as <strong>unverified</strong>. Verify, reject, or mark repaired below.
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <select className="select" style={{ width: "auto" }} value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="all">All Statuses</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>{s.toUpperCase()}</option>
            ))}
          </select>
          <button className="btn btn-secondary" onClick={() => loadReports(statusFilter)} disabled={loading}>
            Refresh
          </button>
          <button className="btn btn-danger" onClick={handleLogout}>
            Sign Out
          </button>
        </div>
      </div>

      {error && <div className="alert alert-err">{error}</div>}
      {notice && <div className="alert alert-ok">{notice}</div>}

      <div className="card table-wrap">
        {loading ? (
          <p style={{ color: "var(--muted)" }}>Loading reports...</p>
        ) : reports.length === 0 ? (
          <p style={{ color: "var(--muted)" }}>No reports match this status filter.</p>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Photo</th>
                <th>Hazard &amp; Severity</th>
                <th>Location &amp; Notes</th>
                <th>Current Status</th>
                <th>Set Status</th>
              </tr>
            </thead>
            <tbody>
              {reports.map((r) => (
                <tr key={r.id}>
                  <td>
                    <strong>#{r.id}</strong>
                    {r.is_demo && (
                      <div>
                        <span className="badge sev-none" style={{ marginTop: 4 }}>DEMO</span>
                      </div>
                    )}
                  </td>
                  <td>
                    <img src={r.thumb_url} alt={`Report ${r.id}`} loading="lazy" className="thumb-img" />
                  </td>
                  <td>
                    <div style={{ fontWeight: 700 }}>{formatType(r.damage_type)}</div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
                      <span className={`badge sev-${r.worst_severity}`}>{r.worst_severity}</span>
                      <span className="ai-chip">{Math.round((r.max_confidence || 0) * 100)}% conf</span>
                    </div>
                    <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 3 }}>
                      Confirmations: {r.confirmations} · Privacy: {r.privacy_status}
                    </div>
                  </td>
                  <td style={{ maxWidth: 260 }}>
                    <div style={{ fontSize: "0.8rem", fontFamily: "monospace" }}>
                      {r.latitude.toFixed(5)}, {r.longitude.toFixed(5)}
                    </div>
                    <div style={{ fontSize: "0.82rem", color: "var(--slate)", marginTop: 3 }}>
                      {r.notes || <span style={{ color: "var(--muted)" }}>No notes</span>}
                    </div>
                  </td>
                  <td>
                    <span className={`badge st-${r.status}`}>{r.status}</span>
                  </td>
                  <td>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {STATUSES.map((st) => (
                        <button
                          key={st}
                          className={`btn ${r.status === st ? "btn-primary" : "btn-secondary"}`}
                          style={{ minHeight: 34, padding: "4px 10px", fontSize: "0.78rem" }}
                          disabled={busyId === r.id || r.status === st}
                          onClick={() => handleChangeStatus(r.id, st)}
                        >
                          {st}
                        </button>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

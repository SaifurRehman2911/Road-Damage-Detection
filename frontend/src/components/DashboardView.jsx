import React, { useEffect, useState } from "react";
import { fetchReportsList, formatType } from "../api";

export default function DashboardView({ refreshTick }) {
  const [filters, setFilters] = useState({
    severity: "all",
    damage_type: "all",
    status: "all",
    date_from: "",
    date_to: "",
  });
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(null);

  async function load(f = filters) {
    setLoading(true);
    setError("");
    try {
      const res = await fetchReportsList({ ...f, limit: 100 });
      setData(res);
    } catch (err) {
      setError(err.message || "Could not load reports.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load(filters);
  }, [filters, refreshTick]);

  function exportQuery() {
    const qs = new URLSearchParams();
    for (const k of ["severity", "damage_type", "status", "date_from", "date_to"]) {
      if (filters[k] && filters[k] !== "all") qs.set(k, filters[k]);
    }
    const s = qs.toString();
    return s ? `?${s}` : "";
  }

  const counts = data?.counts || {
    total_reports: 0,
    total_confirmations: 0,
    by_severity: { severe: 0, moderate: 0, mild: 0, none: 0 },
    by_status: { unverified: 0, verified: 0, rejected: 0, repaired: 0 },
  };
  const items = data?.items || [];

  return (
    <div>
      <div className="kpi-row">
        <div className="kpi" style={{ borderTopColor: "#1d4ed8" }}>
          <div className="val">{counts.total_reports}</div>
          <div className="lbl">Total Reports</div>
        </div>
        <div className="kpi" style={{ borderTopColor: "#dc2626" }}>
          <div className="val">{counts.by_severity?.severe ?? 0}</div>
          <div className="lbl">Severe</div>
        </div>
        <div className="kpi" style={{ borderTopColor: "#ea580c" }}>
          <div className="val">{counts.by_severity?.moderate ?? 0}</div>
          <div className="lbl">Moderate</div>
        </div>
        <div className="kpi" style={{ borderTopColor: "#16a34a" }}>
          <div className="val">{counts.by_severity?.mild ?? 0}</div>
          <div className="lbl">Mild</div>
        </div>
        <div className="kpi" style={{ borderTopColor: "#0f172a" }}>
          <div className="val">{counts.total_confirmations}</div>
          <div className="lbl">Confirmations (25m Merged)</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 14 }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "end" }}>
          <div style={{ minWidth: 140 }}>
            <label style={{ display: "block", fontSize: "0.76rem", fontWeight: 700, color: "var(--muted)", marginBottom: 4 }}>
              Severity
            </label>
            <select
              className="select"
              value={filters.severity}
              onChange={(e) => setFilters((f) => ({ ...f, severity: e.target.value }))}
            >
              <option value="all">All Severities</option>
              <option value="severe">Severe</option>
              <option value="moderate">Moderate</option>
              <option value="mild">Mild</option>
              <option value="none">None</option>
            </select>
          </div>

          <div style={{ minWidth: 155 }}>
            <label style={{ display: "block", fontSize: "0.76rem", fontWeight: 700, color: "var(--muted)", marginBottom: 4 }}>
              Hazard Type
            </label>
            <select
              className="select"
              value={filters.damage_type}
              onChange={(e) => setFilters((f) => ({ ...f, damage_type: e.target.value }))}
            >
              <option value="all">All Types</option>
              <option value="severe_pothole">Severe Pothole</option>
              <option value="pothole">Pothole</option>
              <option value="speed_breaker">Speed Breaker</option>
              <option value="unpaved_road">Unpaved Road</option>
              <option value="none">No Damage (none)</option>
            </select>
          </div>

          <div style={{ minWidth: 140 }}>
            <label style={{ display: "block", fontSize: "0.76rem", fontWeight: 700, color: "var(--muted)", marginBottom: 4 }}>
              Status
            </label>
            <select
              className="select"
              value={filters.status}
              onChange={(e) => setFilters((f) => ({ ...f, status: e.target.value }))}
            >
              <option value="all">All Statuses</option>
              <option value="unverified">Unverified</option>
              <option value="verified">Verified</option>
              <option value="rejected">Rejected</option>
              <option value="repaired">Repaired</option>
            </select>
          </div>

          <div style={{ minWidth: 145 }}>
            <label style={{ display: "block", fontSize: "0.76rem", fontWeight: 700, color: "var(--muted)", marginBottom: 4 }}>
              From Date
            </label>
            <input
              type="date"
              className="input"
              value={filters.date_from}
              onChange={(e) => setFilters((f) => ({ ...f, date_from: e.target.value }))}
            />
          </div>

          <div style={{ minWidth: 145 }}>
            <label style={{ display: "block", fontSize: "0.76rem", fontWeight: 700, color: "var(--muted)", marginBottom: 4 }}>
              To Date
            </label>
            <input
              type="date"
              className="input"
              value={filters.date_to}
              onChange={(e) => setFilters((f) => ({ ...f, date_to: e.target.value }))}
            />
          </div>

          <div style={{ marginLeft: "auto", display: "flex", gap: 8, flexWrap: "wrap" }}>
            <a
              className="btn btn-secondary"
              href={`/api/reports/export.csv${exportQuery()}`}
              download="roadwatch_pk_reports.csv"
              style={{ textDecoration: "none" }}
            >
              Export CSV
            </a>
            <a
              className="btn btn-primary"
              href={`/api/reports/export.geojson${exportQuery()}`}
              download="roadwatch_pk_reports.geojson"
              style={{ textDecoration: "none" }}
            >
              Export GeoJSON
            </a>
          </div>
        </div>
      </div>

      {error && <div className="alert alert-err">{error}</div>}

      <div className="card table-wrap">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
          <strong>Matching Reports ({data?.total ?? 0})</strong>
          <button className="btn btn-secondary" style={{ minHeight: 36, padding: "6px 12px" }} onClick={() => load(filters)}>
            Refresh
          </button>
        </div>

        {loading ? (
          <p style={{ color: "var(--muted)" }}>Loading reports...</p>
        ) : items.length === 0 ? (
          <p style={{ color: "var(--muted)" }}>No reports found matching the selected filters.</p>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Photo</th>
                <th>Hazard &amp; AI Confidence</th>
                <th>Severity</th>
                <th>Location</th>
                <th>Status</th>
                <th>Confirmations</th>
                <th>Reported</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
                <tr key={r.id}>
                  <td>
                    <img
                      src={r.thumb_url}
                      alt={`Report #${r.id}`}
                      loading="lazy"
                      className="thumb-img"
                    />
                  </td>
                  <td>
                    <div style={{ fontWeight: 700 }}>
                      #{r.id} · {formatType(r.damage_type)}
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
                      <span className="ai-chip">
                        {Math.round((r.max_confidence || 0) * 100)}% · AI estimate, unverified
                      </span>
                      {r.is_demo && <span className="badge sev-none">DEMO SAMPLE</span>}
                    </div>
                  </td>
                  <td>
                    <span className={`badge sev-${r.worst_severity}`}>{r.worst_severity}</span>
                  </td>
                  <td>
                    <div style={{ fontSize: "0.8rem", fontFamily: "monospace" }}>
                      {r.latitude.toFixed(5)}, {r.longitude.toFixed(5)}
                    </div>
                    <div style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                      via {r.location_source}
                      {r.accuracy_m ? ` (±${Math.round(r.accuracy_m)}m)` : ""}
                    </div>
                  </td>
                  <td>
                    <span className={`badge st-${r.status}`}>{r.status}</span>
                  </td>
                  <td>
                    <strong>{r.confirmations}</strong>
                  </td>
                  <td style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
                    {r.created_at ? new Date(r.created_at).toLocaleString() : "—"}
                  </td>
                  <td>
                    <button
                      className="btn btn-secondary"
                      style={{ minHeight: 34, padding: "4px 10px", fontSize: "0.8rem" }}
                      onClick={() => setSelected(r)}
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>
                Report #{selected.id} — {formatType(selected.damage_type)}
              </h3>
              <button className="btn btn-secondary" style={{ minHeight: 36, padding: "6px 12px" }} onClick={() => setSelected(null)}>
                Close
              </button>
            </div>
            <img
              src={selected.annotated_url}
              alt={`Annotated report ${selected.id}`}
              className="preview-img"
              style={{ marginBottom: 12 }}
            />
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
              <span className={`badge sev-${selected.worst_severity}`}>{selected.worst_severity}</span>
              <span className={`badge st-${selected.status}`}>{selected.status}</span>
              <span className="ai-chip">AI estimate, unverified</span>
              <span className="ai-chip">Privacy: {selected.privacy_status} (faces: {selected.faces_blurred}, plates: {selected.plates_blurred})</span>
              {selected.is_demo && <span className="badge sev-none">DEMO SAMPLE</span>}
            </div>
            {selected.notes && (
              <p style={{ margin: "6px 0 10px", fontSize: "0.9rem" }}>
                <strong>Notes:</strong> {selected.notes}
              </p>
            )}
            <div style={{ fontSize: "0.84rem", color: "var(--slate)" }}>
              <strong>Detections ({selected.detections?.length || 0}):</strong>
              {(!selected.detections || selected.detections.length === 0) ? (
                <p style={{ margin: "4px 0", color: "var(--muted)" }}>No automated detections (logged as none).</p>
              ) : (
                <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                  {selected.detections.map((d, idx) => (
                    <li key={idx}>
                      <strong>{formatType(d.class_name)}</strong> — {Math.round((d.confidence || 0) * 100)}% confidence
                      {d.severity ? ` (${d.severity})` : " (type label only)"} — <em>{d.ai_label || "AI estimate, unverified"}</em>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

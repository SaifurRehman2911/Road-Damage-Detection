import React, { useEffect, useState } from "react";
import { fetchMeta } from "./api";
import ReportView from "./components/ReportView";
import MapView from "./components/MapView";
import DashboardView from "./components/DashboardView";
import AdminView from "./components/AdminView";
import AboutView from "./components/AboutView";

const TABS = [
  { id: "report", label: "Report Damage" },
  { id: "map", label: "Live Map" },
  { id: "dashboard", label: "Dashboard" },
  { id: "admin", label: "Admin" },
  { id: "about", label: "How It Works" },
];

export default function App() {
  const [tab, setTab] = useState("report");
  const [meta, setMeta] = useState(null);
  const [mapFocus, setMapFocus] = useState(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    fetchMeta().then(setMeta).catch(() => {});
  }, []);

  function handleSubmitted(res) {
    setRefreshTick((t) => t + 1);
    if (res?.report) {
      setMapFocus({ lat: res.report.latitude, lng: res.report.longitude });
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" aria-hidden="true" />
          <span>RoadWatch PK</span>
          {meta && (
            <span className="model-pill" title={meta.model_display_name}>
              {meta.model_id} ({meta.model_mode})
            </span>
          )}
        </div>
        <nav className="nav-tabs" aria-label="Main navigation">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`nav-btn ${tab === t.id ? "active" : ""}`}
              onClick={() => setTab(t.id)}
              data-testid={`nav-${t.id}`}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      <div className="honesty-banner" role="note" data-testid="honesty-banner">
        <span className="honesty-tag">Research Prototype</span>
        <span>
          {meta?.disclaimer ||
            "Research prototype. Pothole detection is imperfect (test mAP50 about 66% overall, about 33% for potholes). Not for safety-critical use."}
        </span>
      </div>

      <main className={`main-content ${tab === "map" ? "full-bleed" : ""}`}>
        {tab === "report" && (
          <ReportView onReportSubmitted={handleSubmitted} />
        )}
        {tab === "map" && <MapView refreshKey={refreshTick} />}
        {tab === "dashboard" && <DashboardView refreshTick={refreshTick} />}
        {tab === "admin" && <AdminView />}
        {tab === "about" && <AboutView meta={meta} />}
      </main>
    </div>
  );
}

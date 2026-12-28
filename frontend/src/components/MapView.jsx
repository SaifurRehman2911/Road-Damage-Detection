import React, { useCallback, useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet.markercluster";
import { fetchMapReports, fetchReportDetail, formatType, severityColor } from "../api";

export default function MapView({ refreshKey }) {
  const mapElRef = useRef(null);
  const mapRef = useRef(null);
  const clusterRef = useRef(null);

  const [filters, setFilters] = useState({ severity: "all", damage_type: "all", status: "all" });
  const [stats, setStats] = useState({ count: 0, query_ms: 0 });
  const [loading, setLoading] = useState(false);

  const loadViewport = useCallback(async () => {
    const map = mapRef.current;
    const cluster = clusterRef.current;
    if (!map || !cluster) return;
    setLoading(true);
    try {
      const b = map.getBounds();
      const data = await fetchMapReports(
        {
          min_lat: b.getSouth(),
          max_lat: b.getNorth(),
          min_lng: b.getWest(),
          max_lng: b.getEast(),
        },
        filters
      );
      setStats({ count: data.count, query_ms: data.query_ms });
      cluster.clearLayers();
      const markers = [];
      for (const item of data.items) {
        const col = severityColor(item.sev);
        const icon = L.divIcon({
          className: "rw-dot-icon",
          html: `<div style="width:18px;height:18px;border-radius:50%;background:${col};border:2.5px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,0.45);"></div>`,
          iconSize: [18, 18],
          iconAnchor: [9, 9],
        });
        const m = L.marker([item.lat, item.lng], { icon });
        m.bindPopup(`<div style="min-width:220px;font-size:13px;">Loading report #${item.id}...</div>`, { maxWidth: 300 });
        m.on("popupopen", async () => {
          try {
            const det = await fetchReportDetail(item.id);
            const detList =
              det.detections.length === 0
                ? `<div style="color:#64748b;">No damage detected (none report)</div>`
                : det.detections
                    .map(
                      (d) =>
                        `<div><strong>${formatType(d.class_name)}</strong> ${
                          d.severity ? `[${d.severity}]` : ""
                        } — <strong>${Math.round(d.confidence * 100)}%</strong></div>`
                    )
                    .join("");
            const demoTag = det.is_demo
              ? `<span style="background:#e0e7ff;color:#3730a3;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:700;margin-left:4px;">DEMO SAMPLE</span>`
              : "";
            const html = `
              <div style="min-width:235px;font-family:system-ui,sans-serif;font-size:12.5px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                  <strong>Report #${det.id}${demoTag}</strong>
                  <span style="background:${col};color:#fff;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:700;text-transform:uppercase;">${det.worst_severity}</span>
                </div>
                <img src="${det.thumb_url}" loading="lazy" alt="Road hazard thumbnail"
                  style="width:100%;height:130px;object-fit:cover;border-radius:6px;background:#e2e8f0;margin-bottom:6px;" />
                <div style="margin-bottom:4px;">${detList}</div>
                <div style="font-size:11px;color:#475569;margin-bottom:4px;">AI estimate, unverified • Status: <strong>${det.status}</strong> • Confirmations: <strong>${det.confirmations}</strong></div>
                ${det.notes ? `<div style="font-size:11.5px;color:#334155;margin-bottom:4px;">"${det.notes}"</div>` : ""}
                <div style="font-size:10.5px;color:#64748b;">${new Date(det.created_at).toLocaleString()}</div>
              </div>
            `;
            m.setPopupContent(html);
          } catch {
            m.setPopupContent(`<div>Report #${item.id} — failed to load details.</div>`);
          }
        });
        markers.push(m);
      }
      cluster.addLayers(markers);
    } finally {
      setLoading(false);
    }
  }, [filters]);

  useEffect(() => {
    if (!mapElRef.current || mapRef.current) return;
    const map = L.map(mapElRef.current, { preferCanvas: true }).setView([31.5497, 74.3436], 12);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    }).addTo(map);
    const cluster = L.markerClusterGroup({
      chunkedLoading: true,
      maxClusterRadius: 45,
      disableClusteringAtZoom: 17,
    });
    map.addLayer(cluster);
    mapRef.current = map;
    clusterRef.current = cluster;

    return () => {
      map.remove();
      mapRef.current = null;
      clusterRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    loadViewport();
    map.on("moveend", loadViewport);
    return () => {
      map.off("moveend", loadViewport);
    };
  }, [loadViewport, refreshKey]);

  return (
    <div className="full-map-wrap">
      <div className="map-controls">
        <select className="select" aria-label="Filter by severity" value={filters.severity} onChange={(e) => setFilters((f) => ({ ...f, severity: e.target.value }))}>
          <option value="all">All Severities</option>
          <option value="severe">Severe (Red)</option>
          <option value="moderate">Moderate / Hazard (Orange)</option>
          <option value="mild">Mild (Green)</option>
          <option value="none">No Damage (Grey)</option>
        </select>
        <select className="select" aria-label="Filter by damage type" value={filters.damage_type} onChange={(e) => setFilters((f) => ({ ...f, damage_type: e.target.value }))}>
          <option value="all">All Types</option>
          <option value="severe_pothole">Severe Pothole</option>
          <option value="pothole">Pothole</option>
          <option value="speed_breaker">Speed Breaker</option>
          <option value="unpaved_road">Unpaved Road</option>
          <option value="none">No Damage</option>
        </select>
        <select className="select" aria-label="Filter by status" value={filters.status} onChange={(e) => setFilters((f) => ({ ...f, status: e.target.value }))}>
          <option value="all">All Statuses</option>
          <option value="unverified">Unverified</option>
          <option value="verified">Verified</option>
          <option value="repaired">Repaired</option>
          <option value="rejected">Rejected</option>
        </select>
        <span style={{ fontSize: "0.84rem", color: "var(--slate)", fontWeight: 600 }} data-testid="map-stats">
          {loading ? "Loading viewport..." : `${stats.count} in view (${stats.query_ms} ms)`}
        </span>
        <div className="legend-bar">
          <span><i className="leg-dot" style={{ background: "#dc2626" }} />Severe</span>
          <span><i className="leg-dot" style={{ background: "#ea580c" }} />Moderate / Hazard</span>
          <span><i className="leg-dot" style={{ background: "#16a34a" }} />Mild</span>
          <span><i className="leg-dot" style={{ background: "#64748b" }} />None</span>
        </div>
      </div>
      <div ref={mapElRef} className="full-map-box" data-testid="live-map" />
    </div>
  );
}

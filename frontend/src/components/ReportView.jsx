import React, { useEffect, useRef, useState } from "react";
import L from "leaflet";
import {
  analyzePhoto,
  compressImageClient,
  formatType,
  readClientExifGps,
  submitReport,
} from "../api";

const LAHORE_DEFAULT = { lat: 31.5497, lng: 74.3436 };

export default function ReportView({ onReportSubmitted }) {
  const fileRef = useRef(null);
  const mapElRef = useRef(null);
  const mapObjRef = useRef(null);
  const markerRef = useRef(null);
  const circleRef = useRef(null);

  const [analyzing, setAnalyzing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [submitInfo, setSubmitInfo] = useState(null);

  const [loc, setLoc] = useState({
    lat: LAHORE_DEFAULT.lat,
    lng: LAHORE_DEFAULT.lng,
    accuracy: null,
    source: "pin",
    statusText: "Acquiring GPS location...",
  });
  const [notes, setNotes] = useState("");

  // 1) Request Browser Geolocation (high accuracy) on mount
  const requestBrowserLocation = () => {
    if (!("geolocation" in navigator)) {
      setLoc((prev) => ({
        ...prev,
        source: "pin",
        statusText: "Browser GPS unavailable — drag pin on map or use photo EXIF GPS.",
      }));
      return;
    }
    setLoc((prev) => ({ ...prev, statusText: "Requesting high-accuracy GPS..." }));
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLoc({
          lat: Number(pos.coords.latitude.toFixed(6)),
          lng: Number(pos.coords.longitude.toFixed(6)),
          accuracy: Math.round(pos.coords.accuracy || 15),
          source: "gps",
          statusText: `Browser GPS locked (±${Math.round(pos.coords.accuracy || 15)} m). Drag pin to fine-tune.`,
        });
      },
      () => {
        setLoc((prev) => ({
          ...prev,
          source: prev.source === "exif" ? "exif" : "pin",
          statusText:
            prev.source === "exif"
              ? prev.statusText
              : "GPS denied or unavailable — using draggable map pin (or photo EXIF GPS).",
        }));
      },
      { enableHighAccuracy: true, timeout: 8000, maximumAge: 30000 }
    );
  };

  useEffect(() => {
    requestBrowserLocation();
  }, []);

  // 2) Initialize compact draggable Leaflet pin map
  useEffect(() => {
    if (!mapElRef.current || mapObjRef.current) return;
    const map = L.map(mapElRef.current, { zoomControl: true }).setView([loc.lat, loc.lng], 15);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    }).addTo(map);

    const pinIcon = L.divIcon({
      className: "rw-drag-pin",
      html: `<div style="width:22px;height:22px;border-radius:50%;background:#1d4ed8;border:3px solid #fff;box-shadow:0 2px 6px rgba(0,0,0,0.45);"></div>`,
      iconSize: [22, 22],
      iconAnchor: [11, 11],
    });
    const marker = L.marker([loc.lat, loc.lng], { draggable: true, icon: pinIcon }).addTo(map);
    marker.on("dragend", () => {
      const p = marker.getLatLng();
      setLoc((prev) => ({
        ...prev,
        lat: Number(p.lat.toFixed(6)),
        lng: Number(p.lng.toFixed(6)),
        source: "pin",
        statusText: `Pin adjusted manually (${p.lat.toFixed(5)}, ${p.lng.toFixed(5)}).`,
      }));
    });
    map.on("click", (e) => {
      marker.setLatLng(e.latlng);
      setLoc((prev) => ({
        ...prev,
        lat: Number(e.latlng.lat.toFixed(6)),
        lng: Number(e.latlng.lng.toFixed(6)),
        source: "pin",
        statusText: `Pin placed on map (${e.latlng.lat.toFixed(5)}, ${e.latlng.lng.toFixed(5)}).`,
      }));
    });

    mapObjRef.current = map;
    markerRef.current = marker;
    return () => {
      map.remove();
      mapObjRef.current = null;
      markerRef.current = null;
      circleRef.current = null;
    };
  }, []);

  // Keep pin + accuracy radius synced when GPS / EXIF updates
  useEffect(() => {
    const map = mapObjRef.current;
    const marker = markerRef.current;
    if (!map || !marker) return;
    marker.setLatLng([loc.lat, loc.lng]);
    map.setView([loc.lat, loc.lng], Math.max(map.getZoom(), 15));
    if (circleRef.current) {
      circleRef.current.remove();
      circleRef.current = null;
    }
    if (loc.accuracy && loc.accuracy > 0) {
      circleRef.current = L.circle([loc.lat, loc.lng], {
        radius: loc.accuracy,
        color: "#2563eb",
        fillColor: "#3b82f6",
        fillOpacity: 0.14,
        weight: 1.5,
      }).addTo(map);
    }
  }, [loc.lat, loc.lng, loc.accuracy]);

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError("");
    setSubmitInfo(null);
    setAnalyzing(true);
    try {
      // 1) Read EXIF GPS client-side BEFORE canvas resize strips EXIF
      const clientExif = await readClientExifGps(file);
      // 2) Compress to max 1280px JPEG 0.80 on canvas
      let uploadFile = file;
      try {
        uploadFile = await compressImageClient(file, 1280, 0.8);
      } catch {
        uploadFile = file;
      }
      const data = await analyzePhoto(uploadFile);
      setResult(data);

      // Fallback to EXIF GPS only if browser GPS wasn't locked
      const exifGps = clientExif || data.exif_gps;
      if (exifGps && loc.source !== "gps") {
        setLoc({
          lat: exifGps.latitude,
          lng: exifGps.longitude,
          accuracy: 20,
          source: "exif",
          statusText: `Location extracted from photo EXIF GPS (${exifGps.latitude.toFixed(5)}, ${exifGps.longitude.toFixed(5)}). Drag pin to adjust.`,
        });
      }
    } catch (err) {
      setError(err.message || "Failed to analyze image.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!result?.analysis_token) return;
    setError("");
    setSubmitting(true);
    try {
      const resp = await submitReport({
        analysis_token: result.analysis_token,
        latitude: loc.lat,
        longitude: loc.lng,
        accuracy_m: loc.accuracy,
        location_source: loc.source,
        notes,
      });
      setSubmitInfo(resp);
      setResult(null);
      setNotes("");
      if (fileRef.current) fileRef.current.value = "";
      onReportSubmitted?.(resp);
    } catch (err) {
      setError(err.message || "Failed to submit report.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="grid-2">
      {/* Left: Photo Capture + AI Analysis */}
      <div className="card">
        <h2 style={{ marginTop: 0, marginBottom: 8 }}>Report Road Damage</h2>
        <p style={{ marginTop: 0, color: "var(--muted)", fontSize: "0.9rem" }}>
          Take or upload a road photo. Your browser resizes it to 1280px for fast AI analysis, and our server blurs faces &amp; number plates before saving.
        </p>

        {error && <div className="alert alert-err" role="alert">{error}</div>}
        {submitInfo && (
          <div className="alert alert-ok" role="status">
            {submitInfo.merged ? (
              <>
                <strong>Confirmed existing hazard #{submitInfo.report.id}!</strong> Merged within {submitInfo.merged_distance_m} m
                (confirmations: <strong>{submitInfo.report.confirmations}</strong>, worst severity: <strong>{submitInfo.report.worst_severity}</strong>, submitted in {submitInfo.submit_ms} ms).
              </>
            ) : (
              <>
                <strong>Report #{submitInfo.report.id} saved!</strong> Submitted in {submitInfo.submit_ms} ms (no second model run; privacy blurring running automatically).
              </>
            )}
          </div>
        )}

        <div className="dropzone" onClick={() => fileRef.current?.click()}>
          <input
            ref={fileRef}
            data-testid="photo-input"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            capture="environment"
            style={{ display: "none" }}
            onChange={handleFileChange}
          />
          <button type="button" className="btn btn-primary" disabled={analyzing}>
            {analyzing ? <><span className="spinner" /> Analyzing photo...</> : "Take Photo / Upload Image"}
          </button>
          <div style={{ marginTop: 8, fontSize: "0.82rem", color: "var(--muted)" }}>
            JPEG, PNG, or WebP • Max 10 MB • EXIF stripped before storage
          </div>
        </div>

        {result && (
          <div style={{ marginTop: 16 }}>
            <img
              src={result.annotated_image_data_url}
              alt="AI annotated road photo"
              className="preview-img"
              data-testid="annotated-preview"
            />
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", marginTop: 10 }}>
              <span className={`badge sev-${result.worst_severity}`}>
                Worst: {result.worst_severity}
              </span>
              <span className="ai-chip">AI estimate, unverified</span>
              <span style={{ fontSize: "0.8rem", color: "var(--muted)", marginLeft: "auto" }}>
                Model: {result.timing_ms.model_ms} ms • Total: {result.timing_ms.total_ms} ms
              </span>
            </div>

            {result.no_damage_detected ? (
              <div className="alert alert-info" style={{ marginTop: 10 }} data-testid="no-damage-msg">
                <strong>No damage detected.</strong> You can still submit this as a <code>none</code> report if needed.
              </div>
            ) : (
              <div style={{ marginTop: 10, display: "flex", flexDirection: "column", gap: 6 }}>
                {result.detections.map((d, idx) => (
                  <div
                    key={idx}
                    style={{
                      display: "flex", justifyContent: "space-between", alignItems: "center",
                      padding: "8px 10px", background: "#f8fafc", border: "1px solid var(--border)", borderRadius: 8,
                    }}
                  >
                    <div>
                      <strong>{formatType(d.class_name)}</strong>{" "}
                      {d.severity ? (
                        <span className={`badge sev-${d.severity}`}>{d.severity}</span>
                      ) : (
                        <span className="badge sev-moderate">type hazard</span>
                      )}
                    </div>
                    <div style={{ textAlign: "right", fontSize: "0.84rem" }}>
                      <strong>{Math.round(d.confidence * 100)}%</strong>{" "}
                      <span className="ai-chip">AI estimate, unverified</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Location Pin & Submit */}
      <form className="card" onSubmit={handleSubmit}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <h2 style={{ margin: 0 }}>Confirm Location &amp; Submit</h2>
          <button type="button" className="btn btn-secondary" style={{ minHeight: 38, padding: "6px 12px", fontSize: "0.84rem" }} onClick={requestBrowserLocation}>
            Use My GPS
          </button>
        </div>
        <div className="alert alert-info" style={{ fontSize: "0.84rem", marginBottom: 10 }} data-testid="loc-status">
          {loc.statusText}
        </div>
        <div ref={mapElRef} className="pin-map-box" />
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginTop: 10 }}>
          <div>
            <label style={{ fontSize: "0.78rem", color: "var(--muted)", fontWeight: 700 }}>Latitude</label>
            <input
              className="input"
              type="number"
              step="0.000001"
              value={loc.lat}
              onChange={(e) => setLoc((p) => ({ ...p, lat: parseFloat(e.target.value) || 0, source: "pin" }))}
            />
          </div>
          <div>
            <label style={{ fontSize: "0.78rem", color: "var(--muted)", fontWeight: 700 }}>Longitude</label>
            <input
              className="input"
              type="number"
              step="0.000001"
              value={loc.lng}
              onChange={(e) => setLoc((p) => ({ ...p, lng: parseFloat(e.target.value) || 0, source: "pin" }))}
            />
          </div>
        </div>

        <div style={{ marginTop: 12 }}>
          <label style={{ fontSize: "0.82rem", color: "var(--slate)", fontWeight: 700 }}>Optional Note (landmark, lane, depth)</label>
          <textarea
            className="textarea"
            placeholder="e.g., Near UET Gate 3, left lane heading toward GT Road..."
            maxLength={500}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </div>

        <button
          type="submit"
          data-testid="submit-report-btn"
          className="btn btn-success"
          style={{ width: "100%", marginTop: 14 }}
          disabled={!result || submitting}
        >
          {submitting ? <><span className="spinner" /> Submitting...</> : result ? "Submit Road Hazard Report" : "Upload & Analyze a Photo First"}
        </button>
        <p style={{ fontSize: "0.78rem", color: "var(--muted)", marginTop: 8, marginBottom: 0 }}>
          Reports within <strong>25 meters</strong> of the same hazard type are automatically merged (confirmations counter incremented, worst severity kept).
        </p>
      </form>
    </div>
  );
}

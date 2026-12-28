import React from "react";

function fmtPct(v, fallback) {
  if (v == null || Number.isNaN(Number(v))) return fallback;
  const num = Number(v);
  return `${(num <= 1 ? num * 100 : num).toFixed(2)}%`;
}

export default function AboutView({ meta }) {
  const m = meta || {};
  const metrics = m.reported_metrics || {};
  const thr = m.thresholds || {};
  const sev = thr.severity || {};

  return (
    <div className="grid-2">
      <div className="card">
        <h2 style={{ marginTop: 0 }}>How RoadWatch PK Works</h2>
        <ol style={{ paddingLeft: 20, lineHeight: 1.65, color: "var(--slate)" }}>
          <li>
            <strong>Capture or upload a road photo:</strong> Your browser reads any photo EXIF GPS metadata first,
            then resizes the photo to at most 1280px JPEG before uploading so mobile uploads stay fast and lightweight.
          </li>
          <li>
            <strong>Real-time ONNX hazard detection:</strong> The FastAPI backend runs our trained South Asian road
            damage model directly with ONNX Runtime (no cloud APIs or paid services) and returns bounding boxes,
            confidence scores, and rule-based pothole severity.
          </li>
          <li>
            <strong>Confirm location &amp; submit:</strong> Location uses high-accuracy browser Geolocation first,
            falling back to photo EXIF GPS or a draggable OpenStreetMap pin. Submitting reuses the cached analysis
            token (no second inference pass) and merges duplicate reports within{" "}
            <strong>{thr.dedup_radius_m ?? 25} m</strong> of the same hazard type.
          </li>
          <li>
            <strong>Automatic privacy protection:</strong> Before persisting any photo, a background worker runs
            YuNet face detection and Pakistani number-plate contour blurring, strips all EXIF metadata, and never
            stores the unblurred original image.
          </li>
        </ol>

        <div className="alert alert-err" style={{ marginTop: 14 }}>
          <strong>Safety &amp; Honesty Notice:</strong>{" "}
          {m.disclaimer ||
            "Research prototype. Pothole detection is imperfect (test mAP50 about 66% overall, about 33% for potholes). Not for safety-critical use."}
          <div style={{ marginTop: 6, fontSize: "0.84rem" }}>
            Every detection is labeled <strong>"AI estimate, unverified"</strong> until a human reviewer verifies it in
            the Admin workflow. If nothing is detected, users can still log a <code>none</code> report.
          </div>
        </div>
      </div>

      <div className="card">
        <h2 style={{ marginTop: 0 }}>Model Card &amp; Configuration</h2>
        <table className="data-table" style={{ marginBottom: 14 }}>
          <tbody>
            <tr>
              <th>Active Model</th>
              <td><strong>{m.model_display_name || "YOLOv8s (FINAL v2, seed 42)"}</strong></td>
            </tr>
            <tr>
              <th>Model ID / Mode</th>
              <td><code>{m.model_id || "FINAL_yolov8s_seed42"}</code> ({m.model_mode || "accurate"})</td>
            </tr>
            <tr>
              <th>App Version &amp; Date</th>
              <td>v{m.app_version || "2.0.0"} · Model Date: {m.model_date || "2026-12-17"}</td>
            </tr>
            <tr>
              <th>Inference Settings</th>
              <td>
                <code>imgsz={thr.imgsz ?? 640}</code>, <code>conf={thr.conf_threshold ?? 0.25}</code>,{" "}
                <code>NMS IoU={thr.nms_iou_threshold ?? 0.50}</code>
              </td>
            </tr>
            <tr>
              <th>De-duplication Radius</th>
              <td>{thr.dedup_radius_m ?? 25} meters (same hazard family)</td>
            </tr>
          </tbody>
        </table>

        <h3 style={{ margin: "12px 0 8px", fontSize: "1rem" }}>Frozen Test-Set Performance (Honest Disclosure)</h3>
        <table className="data-table" style={{ marginBottom: 14 }}>
          <thead>
            <tr>
              <th>Metric / Class</th>
              <th>Reported Test AP50 / mAP50</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Overall mAP@0.50</strong></td>
              <td><strong>{fmtPct(metrics.test_map50, "66.25%")}</strong></td>
            </tr>
            <tr>
              <td>Pothole (class 0) — <em>Known weakness</em></td>
              <td><strong>{fmtPct(metrics.pothole_ap50, "33.27%")}</strong></td>
            </tr>
            <tr>
              <td>Severe Pothole (class 1)</td>
              <td><strong>{fmtPct(metrics.severe_pothole_ap50, "63.68%")}</strong></td>
            </tr>
            <tr>
              <td>Speed Breaker (class 2)</td>
              <td><strong>{fmtPct(metrics.speed_breaker_ap50, "96.54%")}</strong></td>
            </tr>
            <tr>
              <td>Unpaved Road (class 3)</td>
              <td><strong>{fmtPct(metrics.unpaved_road_ap50, "71.50%")}</strong></td>
            </tr>
          </tbody>
        </table>

        <h3 style={{ margin: "12px 0 6px", fontSize: "1rem" }}>Deterministic Severity Rules (ANNOTATION_GUIDE.md)</h3>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.86rem", lineHeight: 1.55, color: "var(--slate)" }}>
          <li>
            <strong>Severe:</strong> model predicts <code>severe_pothole</code> OR normalised box area{" "}
            <code>A = w*h ≥ {sev.severe_min_area ?? 0.035}</code> OR <code>w ≥ {sev.severe_min_width ?? 0.25}</code> OR (
            <code>yc ≥ {sev.severe_fg_min_yc ?? 0.55}</code> and <code>A ≥ {sev.severe_fg_min_area ?? 0.025}</code>).
          </li>
          <li>
            <strong>Moderate:</strong> pothole with <code>{sev.mild_max_area ?? 0.01} ≤ A &lt; {sev.severe_min_area ?? 0.035}</code> (not meeting severe rules).
          </li>
          <li>
            <strong>Mild:</strong> pothole with <code>A &lt; {sev.mild_max_area ?? 0.01}</code>.
          </li>
          <li>
            <strong>Speed Breaker &amp; Unpaved Road:</strong> assigned type labels without a pothole severity score.
          </li>
        </ul>
      </div>
    </div>
  );
}

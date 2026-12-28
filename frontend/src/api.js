import exifr from "exifr";

/**
 * Reads GPS coordinates directly in the browser BEFORE canvas compression strips EXIF.
 */
export async function readClientExifGps(file) {
  try {
    const gps = await exifr.gps(file);
    if (
      gps &&
      typeof gps.latitude === "number" &&
      typeof gps.longitude === "number" &&
      !Number.isNaN(gps.latitude) &&
      !Number.isNaN(gps.longitude)
    ) {
      return {
        latitude: Number(gps.latitude.toFixed(7)),
        longitude: Number(gps.longitude.toFixed(7)),
      };
    }
  } catch {
    // Non-JPEG or no EXIF GPS
  }
  return null;
}

/**
 * Resizes and compresses a phone photo client-side via HTML5 Canvas:
 * max 1280px long edge, JPEG quality 0.80 -> slashes upload size ~10x for instant /api/analyze!
 */
export async function compressImageClient(file, maxLongEdge = 1280, quality = 0.8) {
  const bitmap = await createImageBitmap(file);
  const { width, height } = bitmap;
  const longest = Math.max(width, height);
  const scale = longest > maxLongEdge ? maxLongEdge / longest : 1.0;
  const tw = Math.max(1, Math.round(width * scale));
  const th = Math.max(1, Math.round(height * scale));

  const canvas = document.createElement("canvas");
  canvas.width = tw;
  canvas.height = th;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, tw, th);
  bitmap.close();

  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error("Canvas JPEG compression failed."));
          return;
        }
        resolve(new File([blob], "upload.jpg", { type: "image/jpeg" }));
      },
      "image/jpeg",
      quality
    );
  });
}

async function handleJson(res) {
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export async function fetchMeta() {
  return handleJson(await fetch("/api/meta"));
}

export async function analyzePhoto(compressedFile) {
  const fd = new FormData();
  fd.append("file", compressedFile);
  return handleJson(await fetch("/api/analyze", { method: "POST", body: fd }));
}

export async function submitReport(payload) {
  return handleJson(
    await fetch("/api/reports", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function fetchMapReports(bounds, filters = {}) {
  const qs = new URLSearchParams({
    min_lat: String(bounds.min_lat),
    max_lat: String(bounds.max_lat),
    min_lng: String(bounds.min_lng),
    max_lng: String(bounds.max_lng),
    limit: "5000",
  });
  if (filters.severity && filters.severity !== "all") qs.set("severity", filters.severity);
  if (filters.damage_type && filters.damage_type !== "all") qs.set("damage_type", filters.damage_type);
  if (filters.status && filters.status !== "all") qs.set("status", filters.status);
  return handleJson(await fetch(`/api/reports/map?${qs.toString()}`));
}

export async function fetchReportsList(filters = {}) {
  const qs = new URLSearchParams({ limit: String(filters.limit || 60), offset: String(filters.offset || 0) });
  for (const k of ["severity", "damage_type", "status", "date_from", "date_to"]) {
    if (filters[k] && filters[k] !== "all") qs.set(k, filters[k]);
  }
  return handleJson(await fetch(`/api/reports?${qs.toString()}`));
}

export async function fetchReportDetail(id) {
  return handleJson(await fetch(`/api/reports/${id}`));
}

export async function verifyAdminPassword(password) {
  return handleJson(
    await fetch("/api/admin/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password }),
    })
  );
}

export async function updateReportStatus(id, status, password) {
  return handleJson(
    await fetch(`/api/admin/reports/${id}/status`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Password": password,
      },
      body: JSON.stringify({ status }),
    })
  );
}

export function severityColor(sev) {
  if (sev === "severe") return "#dc2626";
  if (sev === "moderate") return "#ea580c";
  if (sev === "mild") return "#16a34a";
  return "#64748b";
}

export function formatType(t) {
  if (!t || t === "none") return "No Damage";
  return t.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

"""
v2_03b_active_annotator_server.py
Upgraded Active-Learning Local Browser YOLO Annotator (v2) supporting:
  - VAL (268 images) ordered by active-learning priority (T1 detected/silver -> T2 uncertain -> T3 bg)
  - TEST (267 images) ordered by active-learning priority
  - IAA 10% (54 double-annotation images: 27 val + 27 test) saved separately in
    data/v2/manual_review/iaa_annotator2_{val,test}/ for blinded second-pass Cohen's kappa & mean IoU!
  - Displays each image's Tier badge, city, E1/E2 confidence, and Cabin/Non-Dashcam warning.
  - Auto-promotes pothole -> severe_pothole per measurable ANNOTATION_GUIDE.md rule.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_DS = PROJECT_ROOT / "data" / "dataset"
V2_REV = PROJECT_ROOT / "data" / "v2" / "manual_review"
QUEUE_FILE = V2_REV / "active_queue.json"
PROGRESS_FILE = V2_REV / "review_progress_v2.json"


def load_queue() -> dict:
    if not QUEUE_FILE.exists():
        raise FileNotFoundError(f"Run scripts/v2_03_active_learning_queue.py first ({QUEUE_FILE} missing).")
    return json.loads(QUEUE_FILE.read_text(encoding="utf-8"))


def load_progress() -> dict[str, list[str]]:
    if PROGRESS_FILE.exists():
        try:
            d = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
            return {"val": list(d.get("val", [])), "test": list(d.get("test", [])), "iaa": list(d.get("iaa", []))}
        except Exception:
            pass
    return {"val": [], "test": [], "iaa": []}


def save_progress(prog: dict[str, list[str]]) -> None:
    PROGRESS_FILE.write_text(json.dumps(prog, indent=2), encoding="utf-8")


def resolve_paths(mode: str, item_id: str) -> tuple[Path, Path]:
    """mode: 'val' | 'test' | 'iaa' (where iaa item_id is '<val|test>:<stem>')."""
    if mode == "iaa":
        sp, stem = item_id.split(":", 1)
        return V1_DS / "images" / sp / f"{stem}.jpg", V2_REV / f"iaa_annotator2_{sp}" / f"{stem}.txt"
    return V1_DS / "images" / mode / f"{item_id}.jpg", V2_REV / f"verified_{mode}" / f"{item_id}.txt"


def read_boxes(txt: Path) -> list[dict]:
    boxes = []
    if txt.exists():
        for ln in txt.read_text(encoding="utf-8").strip().splitlines():
            p = ln.strip().split()
            if len(p) == 5:
                boxes.append({"cls": int(p[0]), "xc": float(p[1]), "yc": float(p[2]), "w": float(p[3]), "h": float(p[4])})
    return boxes


def write_boxes(txt: Path, boxes: list[dict]) -> None:
    txt.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for b in boxes:
        c = int(b["cls"])
        xc = max(0.0, min(1.0, float(b["xc"])))
        yc = max(0.0, min(1.0, float(b["yc"])))
        w = max(0.001, min(1.0, float(b["w"])))
        h = max(0.001, min(1.0, float(b["h"])))
        lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PakRoad v2 Active-Learning Annotator (VAL / TEST / IAA 10%)</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --amber: #f59e0b; --red: #ef4444; --blue: #3b82f6; --green: #10b981; --purple: #a855f7;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); }
  .brand { font-weight: 700; font-size: 14px; display: flex; align-items: center; gap: 10px; }
  .tabs { display: flex; gap: 6px; }
  .tab { padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: transparent; color: var(--text); cursor: pointer; font-weight: 600; font-size: 12.5px; }
  .tab.active { background: var(--blue); border-color: var(--blue); }
  .tab.iaa.active { background: var(--purple); border-color: var(--purple); }
  .stats { font-size: 12.5px; color: var(--muted); display: flex; gap: 12px; align-items: center; }
  .badge { padding: 3px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 700; background: #0b1220; border: 1px solid var(--border); }
  .badge.t1 { border-color: var(--red); color: #fca5a5; }
  .badge.t2 { border-color: var(--amber); color: #fcd34d; }
  .badge.t3 { border-color: var(--muted); color: var(--muted); }
  .badge.warn { border-color: #f97316; color: #fdba74; background: rgba(249,115,22,0.15); }
  .badge.done { border-color: var(--green); color: var(--green); }
  main { display: flex; flex: 1; min-height: 0; }
  .canvas-wrap { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 12px; position: relative; overflow: hidden; background: #020617; }
  canvas { max-width: 100%; max-height: 100%; cursor: crosshair; border: 1px solid var(--border); border-radius: 4px; }
  .topbar-info { position: absolute; top: 10px; left: 14px; right: 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px; pointer-events: none; font-size: 12px; }
  .pill { background: rgba(15,23,42,0.88); padding: 4px 10px; border-radius: 6px; border: 1px solid var(--border); display: flex; gap: 8px; align-items: center; }
  aside { width: 325px; background: var(--panel); border-left: 1px solid var(--border); padding: 14px; display: flex; flex-direction: column; gap: 11px; overflow-y: auto; }
  h3 { margin: 0 0 6px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .cls-btn { width: 100%; text-align: left; padding: 8px 11px; margin-bottom: 5px; border-radius: 6px; border: 2px solid var(--border); background: #0f172a; color: var(--text); cursor: pointer; display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 13px; }
  .cls-btn.active[data-cls="0"] { border-color: var(--amber); background: rgba(245,158,11,0.16); }
  .cls-btn.active[data-cls="1"] { border-color: var(--red); background: rgba(239,68,68,0.16); }
  .cls-btn.active[data-cls="2"] { border-color: var(--blue); background: rgba(59,130,246,0.16); }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 7px; }
  .nav-row { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
  .btn { padding: 8px 9px; border-radius: 6px; border: 1px solid var(--border); background: #0f172a; color: var(--text); cursor: pointer; font-size: 12.5px; font-weight: 600; }
  .btn:hover { background: #26354d; }
  .btn.primary { background: var(--green); border-color: var(--green); color: #052e16; }
  .btn.danger { border-color: #7f1d1d; color: #fca5a5; }
  .box-list { display: flex; flex-direction: column; gap: 5px; max-height: 175px; overflow-y: auto; }
  .box-item { display: flex; justify-content: space-between; align-items: center; padding: 6px 8px; border-radius: 5px; background: #0f172a; border: 1px solid var(--border); font-size: 12px; cursor: pointer; }
  .box-item.selected { border-color: #fff; background: #1e3a5f; }
  .rule-box { font-size: 11.5px; color: var(--muted); background: #0f172a; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); line-height: 1.45; }
  .kbd { background: #334155; padding: 1px 5px; border-radius: 4px; font-family: monospace; font-size: 11px; color: #fff; }
  .progress-bar { width: 100%; height: 7px; background: #0f172a; border-radius: 99px; overflow: hidden; margin-top: 4px; }
  .progress-fill { height: 100%; background: var(--green); transition: width 0.2s; }
  .status-msg { font-size: 11.5px; color: var(--green); min-height: 15px; }
  label.chk { display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--text); cursor: pointer; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>PakRoad v2 Active Annotator</span>
    <div class="tabs">
      <button class="tab active" id="tab-val" onclick="switchMode('val')">VAL (0/0)</button>
      <button class="tab" id="tab-test" onclick="switchMode('test')">TEST (0/0)</button>
      <button class="tab iaa" id="tab-iaa" onclick="switchMode('iaa')">IAA 10% (0/0)</button>
    </div>
  </div>
  <div class="stats">
    <span id="header-counts">Boxes: P=0 S=0 C=0</span>
    <span class="badge" id="done-badge">Active-Learning Queue</span>
  </div>
</header>

<main>
  <div class="canvas-wrap" id="canvas-wrap">
    <div class="topbar-info">
      <div class="pill">
        <span id="img-title">Loading...</span>
        <span class="badge" id="tier-badge">T1</span>
        <span class="badge warn" id="cabin-badge" style="display:none;">CABIN / NON-DASHCAM</span>
      </div>
      <div class="pill">
        <span id="conf-info" style="color:#94a3b8;"></span>
        <span id="img-status">Unreviewed</span>
      </div>
    </div>
    <canvas id="cv"></canvas>
  </div>

  <aside>
    <div>
      <h3>1. Active Class (Click &amp; Drag)</h3>
      <button class="cls-btn active" data-cls="0" onclick="setClass(0)">
        <span><span class="dot" style="background:var(--amber)"></span>0: pothole</span><span class="kbd">1</span>
      </button>
      <button class="cls-btn" data-cls="1" onclick="setClass(1)">
        <span><span class="dot" style="background:var(--red)"></span>1: severe_pothole</span><span class="kbd">2</span>
      </button>
      <button class="cls-btn" data-cls="2" onclick="setClass(2)">
        <span><span class="dot" style="background:var(--blue)"></span>2: crack</span><span class="kbd">3</span>
      </button>
      <label class="chk" style="margin-top:5px;">
        <input type="checkbox" id="auto-severe" checked />
        Auto-promote pothole &rarr; severe_pothole per rule
      </label>
    </div>

    <div>
      <h3>2. Active-Learning Navigation</h3>
      <div class="nav-row" style="margin-bottom:7px;">
        <button class="btn" onclick="prevImg()">&larr; Prev (<span class="kbd">A</span>)</button>
        <button class="btn primary" onclick="markAndNext()">Reviewed &rarr; (<span class="kbd">Space</span>)</button>
      </div>
      <div class="nav-row">
        <button class="btn" onclick="jumpNextUnreviewed()">Next Unreviewed (<span class="kbd">U</span>)</button>
        <button class="btn danger" onclick="clearAllBoxes()">Clear Boxes (<span class="kbd">C</span>)</button>
      </div>
      <div class="progress-bar"><div class="progress-fill" id="prog-fill" style="width:0%"></div></div>
      <div class="status-msg" id="status-msg"></div>
    </div>

    <div>
      <h3>3. Boxes on Current Image (<span id="box-count">0</span>)</h3>
      <div class="box-list" id="box-list"></div>
      <div class="nav-row" style="margin-top:6px;">
        <button class="btn danger" onclick="deleteSelected()">Delete (<span class="kbd">Del</span>)</button>
        <button class="btn" onclick="undo()">Undo (<span class="kbd">Z</span>)</button>
      </div>
    </div>

    <div class="rule-box">
      <b>Queue Order:</b> <b>T1</b> (detected/silver boxes &mdash; fix mirror/shoulder/wiper FPs first!), <b>T2</b> (uncertain 0.08&ndash;0.25), <b>T3</b> (fast clean-road verify).<br/>
      <b>IAA 10% Tab:</b> Blinded second pass on 54 images (27 val + 27 test) for Cohen's &kappa; &amp; mean IoU.<br/>
      <b>Severe Pothole Rule:</b> area &ge; 3.5% OR width &ge; 25% OR (y<sub>c</sub> &ge; 0.55 &amp; area &ge; 2.5%).<br/>
      <b>Do NOT Label:</b> mirrors, dashboards, dirt shoulders, shadows, lane lines, manholes, cabin pillars.
    </div>
  </aside>
</main>

<script>
const CLASS_NAMES = ['pothole', 'severe_pothole', 'crack'];
const CLASS_COLORS = ['#f59e0b', '#ef4444', '#3b82f6'];

let state = {
  mode: 'val',
  items: { val: [], test: [], iaa: [] },
  meta: { val: {}, test: {} },
  reviewed: { val: new Set(), test: new Set(), iaa: new Set() },
  idx: { val: 0, test: 0, iaa: 0 },
  boxes: [], undoStack: [], selected: -1, activeCls: 0,
  imgEl: new Image(), imgLoaded: false,
  drawing: false, startX: 0, startY: 0, curX: 0, curY: 0,
};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  return await res.json();
}

async function init() {
  const d = await api('/api/state');
  state.items = d.items;
  state.meta = d.meta;
  state.reviewed.val = new Set(d.reviewed.val);
  state.reviewed.test = new Set(d.reviewed.test);
  state.reviewed.iaa = new Set(d.reviewed.iaa);
  const firstUnrev = state.items.val.findIndex(id => !state.reviewed.val.has(id));
  state.idx.val = firstUnrev >= 0 ? firstUnrev : 0;
  updateHeader();
  await loadCurrent();
}

function updateHeader() {
  for (const m of ['val', 'test', 'iaa']) {
    const done = state.reviewed[m].size, tot = state.items[m].length;
    const lbl = m === 'iaa' ? `IAA 10% (${done}/${tot})` : `${m.toUpperCase()} (${done}/${tot})`;
    const el = document.getElementById(`tab-${m}`);
    el.textContent = lbl;
    el.classList.toggle('active', state.mode === m);
  }
  const m = state.mode;
  const pct = state.items[m].length ? (100 * state.reviewed[m].size / state.items[m].length) : 0;
  document.getElementById('prog-fill').style.width = pct.toFixed(1) + '%';
  const badge = document.getElementById('done-badge');
  const allMain = state.reviewed.val.size === state.items.val.length && state.reviewed.test.size === state.items.test.length;
  if (allMain && state.items.val.length > 0) {
    badge.textContent = 'VAL & TEST VERIFIED — Ready to Freeze!';
    badge.className = 'badge done';
  } else {
    badge.textContent = `Reviewed: VAL ${state.reviewed.val.size}/${state.items.val.length} | TEST ${state.reviewed.test.size}/${state.items.test.length}`;
    badge.className = 'badge';
  }
}

async function switchMode(m) {
  state.mode = m;
  const firstUnrev = state.items[m].findIndex(id => !state.reviewed[m].has(id));
  if (state.idx[m] === 0 && firstUnrev >= 0) state.idx[m] = firstUnrev;
  updateHeader();
  await loadCurrent();
}

async function loadCurrent() {
  const m = state.mode;
  const list = state.items[m];
  if (!list.length) return;
  const i = Math.max(0, Math.min(list.length - 1, state.idx[m]));
  state.idx[m] = i;
  const itemId = list[i];

  const data = await api(`/api/labels?mode=${m}&id=${encodeURIComponent(itemId)}`);
  state.boxes = data.boxes || [];
  state.undoStack = [];
  state.selected = -1;
  state.imgLoaded = false;

  const sp = m === 'iaa' ? itemId.split(':')[0] : m;
  const stem = m === 'iaa' ? itemId.split(':')[1] : itemId;
  const info = (state.meta[sp] && state.meta[sp][stem]) || { tier: 3, tier_label: 'T3', city: '', cabin_warning: false, e1_conf: 0, e2_conf: 0 };

  document.getElementById('img-title').textContent = `${m.toUpperCase()} [${i + 1}/${list.length}] ${stem} (${info.city})`;
  const tb = document.getElementById('tier-badge');
  tb.textContent = m === 'iaa' ? 'IAA BLIND' : info.tier_label;
  tb.className = 'badge ' + (info.tier === 1 ? 't1' : (info.tier === 2 ? 't2' : 't3'));
  document.getElementById('cabin-badge').style.display = info.cabin_warning ? 'inline-block' : 'none';
  document.getElementById('conf-info').textContent = m === 'iaa' ? 'Annotator 2 pass' : `E1:${info.e1_conf.toFixed(2)} E2:${info.e2_conf.toFixed(2)}`;

  const isRev = state.reviewed[m].has(itemId);
  document.getElementById('img-status').textContent = isRev ? '✓ Reviewed' : 'Unreviewed';
  document.getElementById('img-status').style.color = isRev ? '#10b981' : '#f59e0b';

  state.imgEl = new Image();
  state.imgEl.onload = () => { state.imgLoaded = true; fitCanvas(); draw(); };
  state.imgEl.src = `/api/image?mode=${m}&id=${encodeURIComponent(itemId)}`;
  renderBoxList();
  updateHeader();
}

function fitCanvas() {
  const wrap = document.getElementById('canvas-wrap');
  const scale = Math.min((wrap.clientWidth - 28) / (state.imgEl.naturalWidth || 1280), (wrap.clientHeight - 56) / (state.imgEl.naturalHeight || 720));
  cv.width = Math.max(200, Math.floor((state.imgEl.naturalWidth || 1280) * scale));
  cv.height = Math.max(150, Math.floor((state.imgEl.naturalHeight || 720) * scale));
}
window.addEventListener('resize', () => { if (state.imgLoaded) { fitCanvas(); draw(); } });

function draw() {
  if (!state.imgLoaded) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(state.imgEl, 0, 0, cv.width, cv.height);
  state.boxes.forEach((b, idx) => {
    const x = (b.xc - b.w / 2) * cv.width, y = (b.yc - b.h / 2) * cv.height;
    const w = b.w * cv.width, h = b.h * cv.height;
    const col = CLASS_COLORS[b.cls] || '#fff';
    ctx.lineWidth = idx === state.selected ? 3.5 : 2.2;
    ctx.strokeStyle = idx === state.selected ? '#ffffff' : col;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = col + '28';
    ctx.fillRect(x, y, w, h);
    const lbl = `${CLASS_NAMES[b.cls]} (${(b.w * b.h * 100).toFixed(1)}%)`;
    ctx.font = 'bold 12px system-ui, sans-serif';
    const tw = ctx.measureText(lbl).width + 8;
    const ly = Math.max(18, y);
    ctx.fillStyle = col; ctx.fillRect(x, ly - 18, tw, 18);
    ctx.fillStyle = '#000'; ctx.fillText(lbl, x + 4, ly - 5);
  });
  if (state.drawing) {
    const x = Math.min(state.startX, state.curX), y = Math.min(state.startY, state.curY);
    ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.strokeStyle = CLASS_COLORS[state.activeCls];
    ctx.strokeRect(x, y, Math.abs(state.curX - state.startX), Math.abs(state.curY - state.startY));
    ctx.setLineDash([]);
  }
}

function renderBoxList() {
  const el = document.getElementById('box-list');
  document.getElementById('box-count').textContent = state.boxes.length;
  el.innerHTML = '';
  const cnt = [0, 0, 0];
  state.boxes.forEach((b, idx) => {
    cnt[b.cls]++;
    const div = document.createElement('div');
    div.className = 'box-item' + (idx === state.selected ? ' selected' : '');
    div.innerHTML = `<span><span class="dot" style="background:${CLASS_COLORS[b.cls]}"></span>${CLASS_NAMES[b.cls]} <small style="color:#94a3b8">${(b.w*b.h*100).toFixed(2)}%</small></span><button class="btn danger" style="padding:2px 6px;font-size:11px;" onclick="event.stopPropagation(); deleteIdx(${idx})">&times;</button>`;
    div.onclick = () => { state.selected = idx; renderBoxList(); draw(); };
    el.appendChild(div);
  });
  document.getElementById('header-counts').textContent = `Boxes: P=${cnt[0]} S=${cnt[1]} C=${cnt[2]}`;
}

function setClass(c) {
  state.activeCls = c;
  document.querySelectorAll('.cls-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.cls) === c));
  if (state.selected >= 0 && state.selected < state.boxes.length) {
    pushUndo(); state.boxes[state.selected].cls = c; saveCurrent(false); renderBoxList(); draw();
  }
}
function pushUndo() { state.undoStack.push(JSON.parse(JSON.stringify(state.boxes))); if (state.undoStack.length > 30) state.undoStack.shift(); }
function undo() { if (!state.undoStack.length) return; state.boxes = state.undoStack.pop(); state.selected = -1; saveCurrent(false); renderBoxList(); draw(); }
function deleteIdx(idx) { if (idx < 0 || idx >= state.boxes.length) return; pushUndo(); state.boxes.splice(idx, 1); state.selected = -1; saveCurrent(false); renderBoxList(); draw(); }
function deleteSelected() { if (state.selected >= 0) deleteIdx(state.selected); else if (state.boxes.length) deleteIdx(state.boxes.length - 1); }
function clearAllBoxes() { if (!state.boxes.length) return; pushUndo(); state.boxes = []; state.selected = -1; saveCurrent(false); renderBoxList(); draw(); }

async function saveCurrent(markReviewed = false) {
  const m = state.mode, itemId = state.items[m][state.idx[m]];
  await api('/api/labels', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: m, id: itemId, boxes: state.boxes, mark_reviewed: markReviewed }) });
  if (markReviewed) state.reviewed[m].add(itemId);
  document.getElementById('status-msg').textContent = `Saved (${state.boxes.length} boxes)`;
  updateHeader();
}
async function markAndNext() {
  await saveCurrent(true);
  const m = state.mode;
  if (state.idx[m] < state.items[m].length - 1) { state.idx[m]++; await loadCurrent(); }
  else { document.getElementById('status-msg').textContent = `Completed ${m.toUpperCase()} queue!`; await loadCurrent(); }
}
async function prevImg() { const m = state.mode; if (state.idx[m] > 0) { state.idx[m]--; await loadCurrent(); } }
async function jumpNextUnreviewed() {
  const m = state.mode, list = state.items[m];
  for (let off = 1; off <= list.length; off++) {
    const k = (state.idx[m] + off) % list.length;
    if (!state.reviewed[m].has(list[k])) { state.idx[m] = k; await loadCurrent(); return; }
  }
}

function getCanvasCoords(e) {
  const r = cv.getBoundingClientRect();
  return [Math.max(0, Math.min(cv.width, (e.clientX - r.left) * (cv.width / r.width))), Math.max(0, Math.min(cv.height, (e.clientY - r.top) * (cv.height / r.height)))];
}
cv.addEventListener('mousedown', (e) => { const [mx, my] = getCanvasCoords(e); state.startX = state.curX = mx; state.startY = state.curY = my; state.drawing = true; });
cv.addEventListener('mousemove', (e) => { if (!state.drawing) return; const [mx, my] = getCanvasCoords(e); state.curX = mx; state.curY = my; draw(); });
cv.addEventListener('mouseup', (e) => {
  if (!state.drawing) return;
  state.drawing = false;
  const [mx, my] = getCanvasCoords(e);
  if (Math.abs(mx - state.startX) < 6 || Math.abs(my - state.startY) < 6) {
    const nx = mx / cv.width, ny = my / cv.height;
    let hit = -1;
    state.boxes.forEach((b, idx) => { if (nx >= b.xc - b.w/2 && nx <= b.xc + b.w/2 && ny >= b.yc - b.h/2 && ny <= b.yc + b.h/2) hit = idx; });
    state.selected = hit; renderBoxList(); draw(); return;
  }
  const x1 = Math.min(state.startX, mx) / cv.width, y1 = Math.min(state.startY, my) / cv.height;
  const x2 = Math.max(state.startX, mx) / cv.width, y2 = Math.max(state.startY, my) / cv.height;
  const w = x2 - x1, h = y2 - y1, xc = x1 + w / 2, yc = y1 + h / 2;
  let cls = state.activeCls;
  if (cls === 0 && document.getElementById('auto-severe').checked) {
    const area = w * h;
    if (area >= 0.035 || w >= 0.25 || (yc >= 0.55 && area >= 0.025)) cls = 1;
  }
  pushUndo(); state.boxes.push({ cls, xc, yc, w, h }); state.selected = state.boxes.length - 1;
  saveCurrent(false); renderBoxList(); draw();
});

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === '1') setClass(0);
  else if (e.key === '2') setClass(1);
  else if (e.key === '3') setClass(2);
  else if (e.key === ' ' || e.key === 'ArrowRight' || e.key.toLowerCase() === 'd') { e.preventDefault(); markAndNext(); }
  else if (e.key === 'ArrowLeft' || e.key.toLowerCase() === 'a') { e.preventDefault(); prevImg(); }
  else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); deleteSelected(); }
  else if (e.key.toLowerCase() === 'c') clearAllBoxes();
  else if (e.key.toLowerCase() === 'z') undo();
  else if (e.key.toLowerCase() === 'u') jumpNextUnreviewed();
});
init();
</script>
</body>
</html>
"""


class V2AnnotatorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, obj, code: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/state":
            q = load_queue()
            prog = load_progress()
            iaa_items = [f"val:{s}" for s in q["iaa_subset"]["val"]] + [f"test:{s}" for s in q["iaa_subset"]["test"]]
            self._send_json(
                {
                    "items": {"val": q["order"]["val"], "test": q["order"]["test"], "iaa": iaa_items},
                    "meta": q["tiers"],
                    "reviewed": prog,
                }
            )
            return

        if parsed.path == "/api/labels":
            mode = (qs.get("mode") or ["val"])[0]
            item_id = (qs.get("id") or [""])[0]
            if mode not in ("val", "test", "iaa") or not item_id or ".." in item_id:
                self._send_json({"error": "bad params"}, 400)
                return
            _, txt = resolve_paths(mode, item_id)
            self._send_json({"boxes": read_boxes(txt)})
            return

        if parsed.path == "/api/image":
            mode = (qs.get("mode") or ["val"])[0]
            item_id = (qs.get("id") or [""])[0]
            if mode not in ("val", "test", "iaa") or not item_id or ".." in item_id:
                self.send_error(400)
                return
            img_p, _ = resolve_paths(mode, item_id)
            if not img_p.exists():
                self.send_error(404)
                return
            raw = img_p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(str(img_p))[0] or "image/jpeg")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(404)

    def do_POST(self):
        if urlparse(self.path).path == "/api/labels":
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            mode = body.get("mode")
            item_id = body.get("id")
            boxes = body.get("boxes", [])
            mark_rev = bool(body.get("mark_reviewed", False))
            if mode not in ("val", "test", "iaa") or not item_id or ".." in item_id:
                self._send_json({"error": "bad params"}, 400)
                return
            _, txt = resolve_paths(mode, item_id)
            write_boxes(txt, boxes)
            if mark_rev:
                prog = load_progress()
                if item_id not in prog[mode]:
                    prog[mode].append(item_id)
                    save_progress(prog)
            self._send_json({"ok": True})
            return
        self.send_error(404)


def main() -> int:
    parser = argparse.ArgumentParser(description="Start v2 Active-Learning YOLO Browser Annotator.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    load_queue()
    srv = ThreadingHTTPServer((args.host, args.port), V2AnnotatorHandler)
    print(f"[PakRoad v2 Active Annotator] Serving at http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

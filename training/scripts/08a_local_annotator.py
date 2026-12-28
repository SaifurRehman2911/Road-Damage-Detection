"""
08a_local_annotator.py
Lightweight, zero-dependency local web-based YOLO bounding-box annotator
for fast manual review & correction of val (268) and test (267) splits.

- Pre-loads RDD2022 pre-fill boxes from data/manual_review/{val,test}_cvat/obj_train_data/
- Auto-saves every edit directly in YOLO format into:
    data/manual_review/verified_val/*.txt
    data/manual_review/verified_test/*.txt
- Tracks per-image human review progress in data/manual_review/review_progress.json
- Implements live measurable severe_pothole rule indicator from ANNOTATION_GUIDE.md
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
REVIEW_DIR = PROJECT_ROOT / "data" / "manual_review"
PROGRESS_FILE = REVIEW_DIR / "review_progress.json"

VERIFIED_DIRS = {
    "val": REVIEW_DIR / "verified_val",
    "test": REVIEW_DIR / "verified_test",
}
PREFILL_DIRS = {
    "val": REVIEW_DIR / "val_cvat" / "obj_train_data",
    "test": REVIEW_DIR / "test_cvat" / "obj_train_data",
}
IMAGE_DIRS = {
    "val": DATASET_DIR / "images" / "val",
    "test": DATASET_DIR / "images" / "test",
}


def init_verified_dirs() -> None:
    """Seeds verified_val / verified_test with pre-filled predictions if not yet initialized."""
    for sp in ("val", "test"):
        vdir = VERIFIED_DIRS[sp]
        vdir.mkdir(parents=True, exist_ok=True)
        pdir = PREFILL_DIRS[sp]
        for img in sorted(IMAGE_DIRS[sp].glob("*.jpg")):
            dst = vdir / f"{img.stem}.txt"
            if not dst.exists():
                src = pdir / f"{img.stem}.txt"
                if src.exists():
                    shutil.copy2(src, dst)
                else:
                    dst.write_text("", encoding="utf-8")


def load_progress() -> dict[str, list[str]]:
    if PROGRESS_FILE.exists():
        try:
            data = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
            return {"val": list(data.get("val", [])), "test": list(data.get("test", []))}
        except Exception:
            pass
    return {"val": [], "test": []}


def save_progress(prog: dict[str, list[str]]) -> None:
    PROGRESS_FILE.write_text(json.dumps(prog, indent=2), encoding="utf-8")


def read_boxes(split: str, stem: str) -> list[dict]:
    txt = VERIFIED_DIRS[split] / f"{stem}.txt"
    boxes = []
    if txt.exists():
        for ln in txt.read_text(encoding="utf-8").strip().splitlines():
            parts = ln.strip().split()
            if len(parts) == 5:
                boxes.append(
                    {
                        "cls": int(parts[0]),
                        "xc": float(parts[1]),
                        "yc": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    }
                )
    return boxes


def write_boxes(split: str, stem: str, boxes: list[dict]) -> None:
    txt = VERIFIED_DIRS[split] / f"{stem}.txt"
    lines = []
    for b in boxes:
        c = int(b["cls"])
        xc = max(0.0, min(1.0, float(b["xc"])))
        yc = max(0.0, min(1.0, float(b["yc"])))
        w = max(0.001, min(1.0, float(b["w"])))
        h = max(0.001, min(1.0, float(b["h"])))
        lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def list_images(split: str) -> list[str]:
    return [p.stem for p in sorted(IMAGE_DIRS[split].glob("*.jpg"))]


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PakRoad YOLO Annotator — Val &amp; Test Human Review</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --amber: #f59e0b; --red: #ef4444; --blue: #3b82f6; --green: #10b981;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 10px; }
  .tabs { display: flex; gap: 8px; }
  .tab {
    padding: 6px 14px; border-radius: 6px; border: 1px solid var(--border);
    background: transparent; color: var(--text); cursor: pointer; font-weight: 600; font-size: 13px;
  }
  .tab.active { background: var(--blue); border-color: var(--blue); }
  .stats { font-size: 13px; color: var(--muted); display: flex; gap: 14px; align-items: center; }
  .badge { padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #0b1220; border: 1px solid var(--border); }
  .badge.done { border-color: var(--green); color: var(--green); }
  main { display: flex; flex: 1; min-height: 0; }
  .canvas-wrap {
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 12px; position: relative; overflow: hidden; background: #020617;
  }
  canvas { max-width: 100%; max-height: 100%; cursor: crosshair; border: 1px solid var(--border); border-radius: 4px; }
  .topbar-info {
    position: absolute; top: 10px; left: 14px; right: 14px; display: flex; justify-content: space-between;
    pointer-events: none; font-size: 12px;
  }
  .pill { background: rgba(15,23,42,0.86); padding: 4px 10px; border-radius: 6px; border: 1px solid var(--border); }
  aside {
    width: 310px; background: var(--panel); border-left: 1px solid var(--border);
    padding: 14px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto;
  }
  h3 { margin: 0 0 6px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .cls-btn {
    width: 100%; text-align: left; padding: 9px 12px; margin-bottom: 6px; border-radius: 6px;
    border: 2px solid var(--border); background: #0f172a; color: var(--text); cursor: pointer;
    display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 13px;
  }
  .cls-btn.active[data-cls="0"] { border-color: var(--amber); background: rgba(245,158,11,0.16); }
  .cls-btn.active[data-cls="1"] { border-color: var(--red); background: rgba(239,68,68,0.16); }
  .cls-btn.active[data-cls="2"] { border-color: var(--blue); background: rgba(59,130,246,0.16); }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 8px; }
  .nav-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .btn {
    padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: #0f172a;
    color: var(--text); cursor: pointer; font-size: 13px; font-weight: 600;
  }
  .btn:hover { background: #26354d; }
  .btn.primary { background: var(--green); border-color: var(--green); color: #052e16; }
  .btn.primary:hover { filter: brightness(1.08); }
  .btn.danger { border-color: #7f1d1d; color: #fca5a5; }
  .box-list { display: flex; flex-direction: column; gap: 5px; max-height: 190px; overflow-y: auto; }
  .box-item {
    display: flex; justify-content: space-between; align-items: center; padding: 6px 8px;
    border-radius: 5px; background: #0f172a; border: 1px solid var(--border); font-size: 12px; cursor: pointer;
  }
  .box-item.selected { border-color: #fff; background: #1e3a5f; }
  .rule-box { font-size: 12px; color: var(--muted); background: #0f172a; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); line-height: 1.45; }
  .kbd { background: #334155; padding: 1px 5px; border-radius: 4px; font-family: monospace; font-size: 11px; color: #fff; }
  .progress-bar { width: 100%; height: 7px; background: #0f172a; border-radius: 99px; overflow: hidden; margin-top: 4px; }
  .progress-fill { height: 100%; background: var(--green); transition: width 0.2s; }
  .status-msg { font-size: 12px; color: var(--green); min-height: 16px; }
  label.chk { display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--text); cursor: pointer; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>PakRoad YOLO Annotator</span>
    <div class="tabs">
      <button class="tab active" id="tab-val" onclick="switchSplit('val')">VAL (0/0)</button>
      <button class="tab" id="tab-test" onclick="switchSplit('test')">TEST (0/0)</button>
    </div>
  </div>
  <div class="stats">
    <span id="header-counts">Boxes: P=0 S=0 C=0</span>
    <span class="badge" id="done-badge">In Progress</span>
  </div>
</header>

<main>
  <div class="canvas-wrap" id="canvas-wrap">
    <div class="topbar-info">
      <span class="pill" id="img-title">Loading...</span>
      <span class="pill" id="img-status">Unreviewed</span>
    </div>
    <canvas id="cv"></canvas>
  </div>

  <aside>
    <div>
      <h3>1. Active Class (Click &amp; Drag to Draw)</h3>
      <button class="cls-btn active" data-cls="0" onclick="setClass(0)">
        <span><span class="dot" style="background:var(--amber)"></span>0: pothole</span><span class="kbd">1</span>
      </button>
      <button class="cls-btn" data-cls="1" onclick="setClass(1)">
        <span><span class="dot" style="background:var(--red)"></span>1: severe_pothole</span><span class="kbd">2</span>
      </button>
      <button class="cls-btn" data-cls="2" onclick="setClass(2)">
        <span><span class="dot" style="background:var(--blue)"></span>2: crack</span><span class="kbd">3</span>
      </button>
      <label class="chk" style="margin-top:6px;">
        <input type="checkbox" id="auto-severe" checked />
        Auto-promote pothole &rarr; severe_pothole per rule
      </label>
    </div>

    <div>
      <h3>2. Navigation (Auto-Saves Immediately)</h3>
      <div class="nav-row" style="margin-bottom:8px;">
        <button class="btn" onclick="prevImg()">&larr; Prev (<span class="kbd">A</span>)</button>
        <button class="btn primary" onclick="markAndNext()">Reviewed &rarr; (<span class="kbd">Space</span>)</button>
      </div>
      <div class="nav-row">
        <button class="btn" onclick="jumpNextUnreviewed()">Next Unreviewed (<span class="kbd">U</span>)</button>
        <button class="btn" onclick="jumpNextPrefilled()">Next Pre-filled (<span class="kbd">P</span>)</button>
      </div>
      <div class="progress-bar"><div class="progress-fill" id="prog-fill" style="width:0%"></div></div>
      <div class="status-msg" id="status-msg"></div>
    </div>

    <div>
      <h3>3. Boxes on Current Image (<span id="box-count">0</span>)</h3>
      <div class="box-list" id="box-list"></div>
      <div class="nav-row" style="margin-top:8px;">
        <button class="btn danger" onclick="deleteSelected()">Delete (<span class="kbd">Del</span>)</button>
        <button class="btn danger" onclick="clearAllBoxes()">Clear All (<span class="kbd">C</span>)</button>
      </div>
    </div>

    <div class="rule-box">
      <b>Severe Pothole Rule (ANNOTATION_GUIDE.md):</b><br/>
      Promoted from <code>pothole</code> if <b>area &ge; 3.5%</b>, OR <b>width &ge; 25%</b>, OR foreground (<b>y<sub>c</sub> &ge; 0.55</b> &amp; <b>area &ge; 2.5%</b>).<br/>
      <b>Skip / Keep Empty:</b> Intact roads, shadows, lane lines, manholes.<br/>
      <b>Keys:</b> <span class="kbd">1/2/3</span> class &middot; <span class="kbd">Space/D/&rarr;</span> save &amp; next &middot; <span class="kbd">A/&larr;</span> prev &middot; <span class="kbd">Del</span> delete &middot; <span class="kbd">Z</span> undo
    </div>
  </aside>
</main>

<script>
const CLASS_NAMES = ['pothole', 'severe_pothole', 'crack'];
const CLASS_COLORS = ['#f59e0b', '#ef4444', '#3b82f6'];

let state = {
  split: 'val',
  images: { val: [], test: [] },
  reviewed: { val: new Set(), test: new Set() },
  prefilled: { val: new Set(), test: new Set() },
  idx: { val: 0, test: 0 },
  boxes: [],
  undoStack: [],
  selected: -1,
  activeCls: 0,
  imgEl: new Image(),
  imgLoaded: false,
  drawing: false,
  startX: 0, startY: 0, curX: 0, curY: 0,
};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  return await res.json();
}

async function init() {
  const data = await api('/api/state');
  state.images.val = data.images.val;
  state.images.test = data.images.test;
  state.reviewed.val = new Set(data.reviewed.val);
  state.reviewed.test = new Set(data.reviewed.test);
  state.prefilled.val = new Set(data.prefilled.val);
  state.prefilled.test = new Set(data.prefilled.test);
  updateHeader();
  // Start at first unreviewed in val
  const firstUnrev = state.images.val.findIndex(id => !state.reviewed.val.has(id));
  state.idx.val = firstUnrev >= 0 ? firstUnrev : 0;
  await loadCurrent();
}

function updateHeader() {
  const vDone = state.reviewed.val.size, vTot = state.images.val.length;
  const tDone = state.reviewed.test.size, tTot = state.images.test.length;
  document.getElementById('tab-val').textContent = `VAL (${vDone}/${vTot})`;
  document.getElementById('tab-test').textContent = `TEST (${tDone}/${tTot})`;
  document.getElementById('tab-val').classList.toggle('active', state.split === 'val');
  document.getElementById('tab-test').classList.toggle('active', state.split === 'test');
  const sp = state.split;
  const pct = state.images[sp].length ? (100 * state.reviewed[sp].size / state.images[sp].length) : 0;
  document.getElementById('prog-fill').style.width = pct.toFixed(1) + '%';

  const badge = document.getElementById('done-badge');
  if (vDone === vTot && tDone === tTot && vTot > 0 && tTot > 0) {
    badge.textContent = 'ALL REVIEWED — Ready to Import!';
    badge.classList.add('done');
  } else {
    badge.textContent = `Total Reviewed: ${vDone + tDone} / ${vTot + tTot}`;
    badge.classList.remove('done');
  }
}

async function switchSplit(sp) {
  state.split = sp;
  const firstUnrev = state.images[sp].findIndex(id => !state.reviewed[sp].has(id));
  if (state.idx[sp] === 0 && firstUnrev >= 0) state.idx[sp] = firstUnrev;
  updateHeader();
  await loadCurrent();
}

async function loadCurrent() {
  const sp = state.split;
  const list = state.images[sp];
  if (!list.length) return;
  const i = Math.max(0, Math.min(list.length - 1, state.idx[sp]));
  state.idx[sp] = i;
  const stem = list[i];

  const data = await api(`/api/labels?split=${sp}&id=${encodeURIComponent(stem)}`);
  state.boxes = data.boxes || [];
  state.undoStack = [];
  state.selected = -1;
  state.imgLoaded = false;

  document.getElementById('img-title').textContent = `${sp.toUpperCase()} [${i + 1}/${list.length}] — ${stem}.jpg`;
  const isRev = state.reviewed[sp].has(stem);
  document.getElementById('img-status').textContent = isRev ? '✓ Reviewed' : 'Unreviewed';
  document.getElementById('img-status').style.color = isRev ? '#10b981' : '#f59e0b';

  state.imgEl = new Image();
  state.imgEl.onload = () => {
    state.imgLoaded = true;
    fitCanvas();
    draw();
  };
  state.imgEl.src = `/api/image?split=${sp}&id=${encodeURIComponent(stem)}`;
  renderBoxList();
  updateHeader();
}

function fitCanvas() {
  const wrap = document.getElementById('canvas-wrap');
  const maxW = wrap.clientWidth - 28;
  const maxH = wrap.clientHeight - 54;
  const iw = state.imgEl.naturalWidth || 1280;
  const ih = state.imgEl.naturalHeight || 720;
  const scale = Math.min(maxW / iw, maxH / ih);
  cv.width = Math.max(200, Math.floor(iw * scale));
  cv.height = Math.max(150, Math.floor(ih * scale));
}

window.addEventListener('resize', () => { if (state.imgLoaded) { fitCanvas(); draw(); } });

function draw() {
  if (!state.imgLoaded) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(state.imgEl, 0, 0, cv.width, cv.height);

  state.boxes.forEach((b, idx) => {
    const x = (b.xc - b.w / 2) * cv.width;
    const y = (b.yc - b.h / 2) * cv.height;
    const w = b.w * cv.width;
    const h = b.h * cv.height;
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
    ctx.fillStyle = col;
    ctx.fillRect(x, ly - 18, tw, 18);
    ctx.fillStyle = '#000';
    ctx.fillText(lbl, x + 4, ly - 5);
  });

  if (state.drawing) {
    const x = Math.min(state.startX, state.curX);
    const y = Math.min(state.startY, state.curY);
    const w = Math.abs(state.curX - state.startX);
    const h = Math.abs(state.curY - state.startY);
    const col = CLASS_COLORS[state.activeCls];
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = col;
    ctx.strokeRect(x, y, w, h);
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
    const areaPct = (b.w * b.h * 100).toFixed(2);
    div.innerHTML = `<span><span class="dot" style="background:${CLASS_COLORS[b.cls]}"></span>${CLASS_NAMES[b.cls]} <small style="color:#94a3b8">${areaPct}%</small></span><button class="btn danger" style="padding:2px 6px;font-size:11px;" onclick="event.stopPropagation(); deleteIdx(${idx})">&times;</button>`;
    div.onclick = () => { state.selected = idx; renderBoxList(); draw(); };
    el.appendChild(div);
  });
  document.getElementById('header-counts').textContent = `Current img boxes: P=${cnt[0]} S=${cnt[1]} C=${cnt[2]}`;
}

function setClass(c) {
  state.activeCls = c;
  document.querySelectorAll('.cls-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.cls) === c));
  if (state.selected >= 0 && state.selected < state.boxes.length) {
    pushUndo();
    state.boxes[state.selected].cls = c;
    saveCurrent(false);
    renderBoxList();
    draw();
  }
}

function pushUndo() {
  state.undoStack.push(JSON.parse(JSON.stringify(state.boxes)));
  if (state.undoStack.length > 30) state.undoStack.shift();
}

function undo() {
  if (!state.undoStack.length) return;
  state.boxes = state.undoStack.pop();
  state.selected = -1;
  saveCurrent(false);
  renderBoxList();
  draw();
}

function deleteIdx(idx) {
  if (idx < 0 || idx >= state.boxes.length) return;
  pushUndo();
  state.boxes.splice(idx, 1);
  state.selected = -1;
  saveCurrent(false);
  renderBoxList();
  draw();
}

function deleteSelected() {
  if (state.selected >= 0) deleteIdx(state.selected);
  else if (state.boxes.length > 0) deleteIdx(state.boxes.length - 1);
}

function clearAllBoxes() {
  if (!state.boxes.length) return;
  pushUndo();
  state.boxes = [];
  state.selected = -1;
  saveCurrent(false);
  renderBoxList();
  draw();
}

async function saveCurrent(markReviewed = false) {
  const sp = state.split;
  const stem = state.images[sp][state.idx[sp]];
  await api('/api/labels', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ split: sp, id: stem, boxes: state.boxes, mark_reviewed: markReviewed }),
  });
  if (markReviewed) state.reviewed[sp].add(stem);
  document.getElementById('status-msg').textContent = `Saved ${stem}.txt (${state.boxes.length} boxes)`;
  updateHeader();
}

async function markAndNext() {
  await saveCurrent(true);
  const sp = state.split;
  if (state.idx[sp] < state.images[sp].length - 1) {
    state.idx[sp]++;
    await loadCurrent();
  } else {
    document.getElementById('status-msg').textContent = `Reached end of ${sp.toUpperCase()}!`;
    await loadCurrent();
  }
}

async function prevImg() {
  const sp = state.split;
  if (state.idx[sp] > 0) {
    state.idx[sp]--;
    await loadCurrent();
  }
}

async function jumpNextUnreviewed() {
  const sp = state.split;
  const list = state.images[sp];
  for (let offset = 1; offset <= list.length; offset++) {
    const k = (state.idx[sp] + offset) % list.length;
    if (!state.reviewed[sp].has(list[k])) {
      state.idx[sp] = k;
      await loadCurrent();
      return;
    }
  }
  document.getElementById('status-msg').textContent = `All ${sp.toUpperCase()} images reviewed!`;
}

async function jumpNextPrefilled() {
  const sp = state.split;
  const list = state.images[sp];
  for (let offset = 1; offset <= list.length; offset++) {
    const k = (state.idx[sp] + offset) % list.length;
    if (state.prefilled[sp].has(list[k])) {
      state.idx[sp] = k;
      await loadCurrent();
      return;
    }
  }
}

function getCanvasCoords(e) {
  const r = cv.getBoundingClientRect();
  return [
    Math.max(0, Math.min(cv.width, (e.clientX - r.left) * (cv.width / r.width))),
    Math.max(0, Math.min(cv.height, (e.clientY - r.top) * (cv.height / r.height))),
  ];
}

cv.addEventListener('mousedown', (e) => {
  const [mx, my] = getCanvasCoords(e);
  // Check if clicking inside an existing box (only if shift not held & small click)
  state.startX = mx; state.startY = my; state.curX = mx; state.curY = my;
  state.drawing = true;
});

cv.addEventListener('mousemove', (e) => {
  if (!state.drawing) return;
  const [mx, my] = getCanvasCoords(e);
  state.curX = mx; state.curY = my;
  draw();
});

cv.addEventListener('mouseup', (e) => {
  if (!state.drawing) return;
  state.drawing = false;
  const [mx, my] = getCanvasCoords(e);
  const dx = Math.abs(mx - state.startX);
  const dy = Math.abs(my - state.startY);

  if (dx < 6 || dy < 6) {
    // Treat as box selection click
    const nx = mx / cv.width, ny = my / cv.height;
    let hit = -1;
    state.boxes.forEach((b, idx) => {
      if (nx >= b.xc - b.w/2 && nx <= b.xc + b.w/2 && ny >= b.yc - b.h/2 && ny <= b.yc + b.h/2) hit = idx;
    });
    state.selected = hit;
    renderBoxList();
    draw();
    return;
  }

  const x1 = Math.min(state.startX, mx) / cv.width;
  const y1 = Math.min(state.startY, my) / cv.height;
  const x2 = Math.max(state.startX, mx) / cv.width;
  const y2 = Math.max(state.startY, my) / cv.height;
  const w = x2 - x1, h = y2 - y1, xc = x1 + w / 2, yc = y1 + h / 2;

  let cls = state.activeCls;
  if (cls === 0 && document.getElementById('auto-severe').checked) {
    const area = w * h;
    if (area >= 0.035 || w >= 0.25 || (yc >= 0.55 && area >= 0.025)) {
      cls = 1;
    }
  }
  pushUndo();
  state.boxes.push({ cls, xc, yc, w, h });
  state.selected = state.boxes.length - 1;
  saveCurrent(false);
  renderBoxList();
  draw();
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
  else if (e.key.toLowerCase() === 'p') jumpNextPrefilled();
});

init();
</script>
</body>
</html>
"""


class AnnotatorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # quiet console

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
            prog = load_progress()
            imgs = {"val": list_images("val"), "test": list_images("test")}
            prefilled = {}
            for sp in ("val", "test"):
                prefilled[sp] = [
                    stem for stem in imgs[sp]
                    if (PREFILL_DIRS[sp] / f"{stem}.txt").exists()
                    and (PREFILL_DIRS[sp] / f"{stem}.txt").stat().st_size > 0
                ]
            self._send_json({"images": imgs, "reviewed": prog, "prefilled": prefilled})
            return

        if parsed.path == "/api/labels":
            sp = (qs.get("split") or ["val"])[0]
            stem = (qs.get("id") or [""])[0]
            if sp not in ("val", "test") or not stem or "/" in stem or "\\" in stem:
                self._send_json({"error": "invalid params"}, 400)
                return
            self._send_json({"boxes": read_boxes(sp, stem)})
            return

        if parsed.path == "/api/image":
            sp = (qs.get("split") or ["val"])[0]
            stem = (qs.get("id") or [""])[0]
            if sp not in ("val", "test") or not stem or "/" in stem or "\\" in stem:
                self.send_error(400)
                return
            img_path = IMAGE_DIRS[sp] / f"{stem}.jpg"
            if not img_path.exists():
                self.send_error(404)
                return
            raw = img_path.read_bytes()
            ctype = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/labels":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            sp = body.get("split")
            stem = body.get("id")
            boxes = body.get("boxes", [])
            mark_rev = bool(body.get("mark_reviewed", False))
            if sp not in ("val", "test") or not stem or "/" in stem or "\\" in stem:
                self._send_json({"error": "invalid params"}, 400)
                return
            write_boxes(sp, stem, boxes)
            if mark_rev:
                prog = load_progress()
                if stem not in prog[sp]:
                    prog[sp].append(stem)
                    save_progress(prog)
            self._send_json({"ok": True})
            return
        self.send_error(404)


def main() -> int:
    parser = argparse.ArgumentParser(description="Start local browser YOLO annotator for val & test splits.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    init_verified_dirs()
    server = ThreadingHTTPServer((args.host, args.port), AnnotatorHandler)
    print(f"[PakRoad Annotator] Serving at http://{args.host}:{args.port}/")
    print(f"  Verified val dir:  {VERIFIED_DIRS['val']}")
    print(f"  Verified test dir: {VERIFIED_DIRS['test']}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

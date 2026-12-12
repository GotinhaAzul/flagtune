// The Design editor: a small canvas for posters, posts and slides. Shapes,
// text and images on one artboard, with palettes that re-theme in one click
// and a local model that fills a template's text from a short brief.
import {
  FONTS, PALETTES, ROLES, SIZES, TEMPLATES, applyPalette, designText, elementSvg, newId, normalizeScene,
  parseDesign, parseSlots, sceneSvg, slotMessages, templateScene, textHeight,
} from '/work/design-format.js';
import { QUICK, cleanReply, rewriteMessages, wordDiff } from '/work/assist.js';
import { ModelBusy } from '/work/model.js';

const SVGNS = 'http://www.w3.org/2000/svg';
const MAX_HISTORY = 80;
const MAX_IMAGE_SIDE = 2400;
const TOOLS = [
  ['select', 'Select', 'V', 'M5 3l12 9-5 1 3 6-2 1-3-6-4 4Z'],
  ['text', 'Text', 'T', 'M5 5h14 M12 5v14 M9 19h6'],
  ['rect', 'Rectangle', 'R', 'M4 6h16v12H4Z'],
  ['ellipse', 'Ellipse', 'O', 'M12 5a8 7 0 1 0 0.01 0Z'],
  ['line', 'Line', 'L', 'M5 19 19 5'],
];
let fontFaces = null;

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}
const icon = d => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
const clone = value => JSON.parse(JSON.stringify(value));
const rotate = (x, y, deg) => { const r = deg * Math.PI / 180, c = Math.cos(r), s = Math.sin(r); return [x * c - y * s, x * s + y * c]; };

export function designContext(model) { return designText(model.scene); }

export async function openDesign(bytes) {
  const { scene, assets } = parseDesign(bytes);
  return { scene, assets, dirty: false, originalBytes: bytes, history: [], future: [] };
}

async function embeddedFonts() {
  if (fontFaces != null) return fontFaces;
  const faces = [];
  for (const [family, url] of [['Geist', '/lively/fonts/geist.woff2'], ['Geist Mono', '/lively/fonts/geist-mono.woff2']]) {
    try {
      const data = new Uint8Array(await (await fetch(url)).arrayBuffer());
      let bin = '';
      for (let i = 0; i < data.length; i += 0x8000) bin += String.fromCharCode(...data.subarray(i, i + 0x8000));
      faces.push(`@font-face{font-family:"${family}";src:url(data:font/woff2;base64,${btoa(bin)}) format("woff2");font-weight:100 900}`);
    } catch { /* Exports fall back to system fonts. */ }
  }
  return (fontFaces = faces.join(''));
}

export function mountDesign(root, options) {
  const { model, beforeSave, onSave, onUndo, complete, editableOriginal, fileName = 'design.design.svg' } = options;
  const abort = new AbortController();
  const listen = (node, event, fn, opts = {}) => node.addEventListener(event, fn, { ...opts, signal: abort.signal });
  let scene = model.scene, assets = model.assets;
  let selected = null, tool = 'select', zoom = 0, drag = null, editing = null, busy = false, destroyed = false;
  let undoAvailable = !!options.canUndo, aiRun = 0;

  // ---- Layout ----
  const wrap = el('div', { class: 'work-design', tabindex: '-1' });
  const toolbar = el('div', { class: 'design-toolbar', role: 'toolbar', 'aria-label': 'Design tools' });
  const status = el('p', { class: 'design-status', role: 'status' });
  const body = el('div', { class: 'design-body' });
  const stage = el('div', { class: 'design-stage' });
  const view = document.createElementNS(SVGNS, 'svg');
  view.setAttribute('class', 'design-canvas');
  view.setAttribute('role', 'img');
  view.setAttribute('aria-label', 'Design canvas');
  const layer = document.createElementNS(SVGNS, 'g');
  const overlay = document.createElementNS(SVGNS, 'g');
  overlay.setAttribute('class', 'design-overlay');
  view.append(layer, overlay);
  stage.append(view);
  const inspector = el('aside', { class: 'design-inspector', 'aria-label': 'Design properties' });
  body.append(stage, inspector);
  wrap.append(toolbar, status, body);
  root.replaceChildren(wrap);
  const say = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
  const report = error => { if (!destroyed && !(error instanceof ModelBusy)) say(error?.message || String(error), true); };

  const button = (parent, label, action, attrs = {}) => {
    const b = el('button', { type: 'button', ...attrs });
    if (attrs.icon) { b.innerHTML = icon(attrs.icon); b.removeAttribute('icon'); b.setAttribute('aria-label', label); b.title = attrs.title || label; }
    else b.textContent = label;
    listen(b, 'click', () => Promise.resolve().then(action).catch(report));
    parent.append(b);
    return b;
  };
  const saveButton = editableOriginal ? button(toolbar, 'Save', () => save(false), { title: 'Save to the original (Ctrl+S)' }) : null;
  if (complete && globalThis.FlagtuneWork) {
    button(toolbar, 'AI text', () => {
      if (!picker.hidden) { say('Choose a layout such as Title slide, then tap AI text again.'); return; }
      selected = null;
      drawOverlay();
      renderInspector();
      const form = inspector.querySelector('[data-slide-ai]');
      if (form) {
        form.scrollIntoView({ block: 'nearest' });
        form.querySelector('textarea')?.focus({ preventScroll: true });
      }
    }, { class: 'design-ai-shortcut' });
  }
  button(toolbar, 'SVG', () => save(true), { title: 'Download the design as SVG' });
  button(toolbar, 'PNG', () => exportImage('png'), { title: 'Export a PNG image' });
  button(toolbar, 'PDF', () => exportImage('pdf'), { title: 'Export a PDF' });
  const undoSave = editableOriginal ? button(toolbar, 'Undo save', async () => {
    busy = true; update();
    try { await onUndo?.(); } finally { busy = false; if (!destroyed) update(); }
  }) : null;
  toolbar.append(el('span', { class: 'design-sep' }));
  const toolButtons = {};
  for (const [id, label, key, path] of TOOLS) {
    toolButtons[id] = button(toolbar, label, () => setTool(id), { icon: path, title: `${label} (${key})` });
  }
  const imageInput = el('input', { type: 'file', accept: 'image/png,image/jpeg,image/webp,image/gif', hidden: '' });
  button(toolbar, 'Image', async () => {
    if (!globalThis.FlagtuneWork) { imageInput.click(); return; }
    const picked = await FlagtuneWork.pickImage();
    if (picked && !destroyed) await addImage(picked);
  }, { icon: 'M4 5h16v14H4Z M4 16l5-5 4 4 3-3 4 4 M15 9a1 1 0 1 0 .01 0', title: 'Add an image' });
  wrap.append(imageInput);
  toolbar.append(el('span', { class: 'design-sep' }));
  const undoButton = button(toolbar, 'Undo', () => undo(), { icon: 'M9 14 4 9l5-5 M4 9h10a6 6 0 0 1 0 12h-3', title: 'Undo (Ctrl+Z)' });
  const redoButton = button(toolbar, 'Redo', () => redo(), { icon: 'm15 14 5-5-5-5 M20 9H10a6 6 0 0 0 0 12h3', title: 'Redo (Ctrl+Shift+Z)' });
  toolbar.append(el('span', { class: 'design-sep' }));
  button(toolbar, 'Zoom out', () => setZoom(currentScale() / 1.25), { icon: 'M5 12h14', title: 'Zoom out' });
  const zoomLabel = button(toolbar, 'Fit', () => setZoom(0), { title: 'Fit to screen', class: 'design-zoom' });
  button(toolbar, 'Zoom in', () => setZoom(currentScale() * 1.25), { icon: 'M5 12h14 M12 5v14', title: 'Zoom in' });

  // ---- History ----
  const history = model.history, future = model.future;
  function snapshot() { return JSON.stringify(scene); }
  let pendingBefore = null;
  function begin() { pendingBefore ??= snapshot(); }
  function commit(label) {
    if (pendingBefore == null) return;
    const before = pendingBefore;
    pendingBefore = null;
    if (before === snapshot()) return;
    history.push(before);
    if (history.length > MAX_HISTORY) history.shift();
    future.length = 0;
    markDirty(label);
  }
  function change(fn, label) { begin(); fn(); commit(label); draw(); renderInspector(); }
  function restore(json) {
    scene = model.scene = normalizeScene(JSON.parse(json), assets);
    if (selected && !scene.elements.some(e => e.id === selected)) selected = null;
    model.dirty = true;
    draw(); renderInspector(); update();
  }
  function undo() { if (!history.length) return; future.push(snapshot()); restore(history.pop()); say('Undone.'); }
  function redo() { if (!future.length) return; history.push(snapshot()); restore(future.pop()); say('Redone.'); }
  function markDirty(label) {
    model.dirty = true;
    say(label || 'Unsaved changes');
    update();
  }
  function update() {
    if (saveButton) saveButton.disabled = busy || !model.dirty;
    if (undoSave) { undoSave.hidden = !undoAvailable; undoSave.disabled = busy; }
    undoButton.disabled = !history.length;
    redoButton.disabled = !future.length;
    for (const [id, b] of Object.entries(toolButtons)) b.setAttribute('aria-pressed', String(tool === id));
  }

  // ---- Drawing ----
  const element = () => scene.elements.find(e => e.id === selected) || null;
  function currentScale() {
    if (zoom) return zoom;
    const width = Math.max(120, stage.clientWidth - 48), height = Math.max(120, stage.clientHeight - 48);
    return Math.min(width / scene.width, height / scene.height, 2);
  }
  function setZoom(next) {
    zoom = next ? Math.min(8, Math.max(0.05, next)) : 0;
    layout();
  }
  function layout() {
    const scale = currentScale();
    view.setAttribute('viewBox', `0 0 ${scene.width} ${scene.height}`);
    view.style.width = scene.width * scale + 'px';
    view.style.height = scene.height * scale + 'px';
    zoomLabel.textContent = zoom ? Math.round(scale * 100) + '%' : 'Fit';
    drawOverlay();
  }
  function draw() {
    for (const e of scene.elements) if (e.type === 'text') e.h = textHeight(e);
    layer.innerHTML = `<rect width="${scene.width}" height="${scene.height}" fill="${scene.background}"/>` +
      scene.elements.map(e => elementSvg(e, assets)).join('');
    layout();
    picker.hidden = scene.elements.length > 0 || model.pickerDismissed;
  }
  function drawOverlay(guides = []) {
    const scale = currentScale(), e = element();
    const unit = 1 / scale;
    let html = guides.map(([x1, y1, x2, y2]) => `<line class="design-guide" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke-width="${unit}"/>`).join('');
    if (e && !editing) {
      const cx = e.x + e.w / 2, cy = e.y + e.h / 2, r = 5 * unit;
      const handles = e.type === 'text' || e.type === 'line' ? [[-1, 0], [1, 0]] : [[-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]];
      html += `<g transform="rotate(${e.rotation} ${cx} ${cy})"><rect class="design-box" x="${e.x}" y="${e.y}" width="${e.w}" height="${e.h}" stroke-width="${1.5 * unit}"/>`;
      if (!e.locked) {
        html += `<line class="design-box" x1="${cx}" y1="${e.y}" x2="${cx}" y2="${e.y - 26 * unit}" stroke-width="${1.5 * unit}"/>` +
          `<circle class="design-handle" data-rotate="1" cx="${cx}" cy="${e.y - 26 * unit}" r="${r}" stroke-width="${1.5 * unit}"/>` +
          handles.map(([hx, hy]) => `<rect class="design-handle" data-hx="${hx}" data-hy="${hy}" x="${cx + hx * e.w / 2 - r}" y="${cy + hy * e.h / 2 - r}" width="${2 * r}" height="${2 * r}" rx="${r / 3}" stroke-width="${1.5 * unit}"/>`).join('');
      }
      html += '</g>';
    }
    overlay.innerHTML = html;
  }

  // ---- Pointer ----
  function point(event) {
    const m = view.getScreenCTM().inverse();
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(m);
    return [p.x, p.y];
  }
  function hit(target) {
    for (let node = target; node && node !== view; node = node.parentNode) {
      const id = node.getAttribute?.('id');
      const found = id && scene.elements.find(e => e.id === id);
      if (found && !found.locked) return found;
    }
    return null;
  }
  function snapMove(e, x, y) {
    const scale = currentScale(), limit = 7 / scale, guides = [];
    const W = scene.width, H = scene.height;
    const xs = [[x + e.w / 2, W / 2, 'c'], [x, 0, 's'], [x + e.w, W, 'e']];
    for (const [v, target, kind] of xs) if (Math.abs(v - target) < limit) {
      x += target - v; guides.push([target, 0, target, H]); if (kind) break;
    }
    const ys = [[y + e.h / 2, H / 2], [y, 0], [y + e.h, H]];
    for (const [v, target] of ys) if (Math.abs(v - target) < limit) { y += target - v; guides.push([0, target, W, target]); break; }
    return [x, y, guides];
  }
  listen(view, 'pointerdown', event => {
    if (event.button !== 0 || editing) return;
    wrap.focus({ preventScroll: true });
    const [px, py] = point(event);
    const handle = event.target.closest?.('.design-handle');
    const e = element();
    if (handle && e) {
      begin();
      drag = handle.dataset.rotate
        ? { mode: 'rotate', e, cx: e.x + e.w / 2, cy: e.y + e.h / 2 }
        : { mode: 'resize', e, hx: Number(handle.dataset.hx), hy: Number(handle.dataset.hy), start: { ...e }, ratio: e.w / e.h };
    } else if (tool !== 'select') {
      begin();
      const made = create(tool, px, py);
      selected = made.id;
      drag = { mode: 'create', e: made, x0: px, y0: py, moved: false };
    } else {
      const found = hit(event.target);
      // The canvas redraws between clicks, so the browser never sends dblclick.
      const now = performance.now();
      if (found?.type === 'text' && lastDown?.id === found.id && now - lastDown.time < 450) {
        lastDown = null;
        event.preventDefault(); // Keep the browser from moving focus off the new text box.
        startEditing(found);
        return;
      }
      lastDown = found ? { id: found.id, time: now } : null;
      selected = found?.id || null;
      if (found) { begin(); drag = { mode: 'move', e: found, dx: px - found.x, dy: py - found.y }; }
      renderInspector();
    }
    if (drag) view.setPointerCapture(event.pointerId);
    drawOverlay();
  });
  listen(view, 'pointermove', event => {
    if (!drag) return;
    const [px, py] = point(event);
    const e = drag.e;
    let guides = [];
    if (drag.mode === 'move') {
      let x = px - drag.dx, y = py - drag.dy;
      if (!event.altKey) [x, y, guides] = snapMove(e, x, y);
      e.x = Math.round(x); e.y = Math.round(y);
    } else if (drag.mode === 'rotate') {
      let angle = Math.atan2(py - drag.cy, px - drag.cx) * 180 / Math.PI + 90;
      if (event.shiftKey) angle = Math.round(angle / 15) * 15;
      else for (const snap of [0, 90, 180, -90, -180]) if (Math.abs(angle - snap) < 3) angle = snap;
      e.rotation = Math.round(((angle + 540) % 360 - 180) * 10) / 10;
    } else if (drag.mode === 'resize') {
      resize(drag, px, py, event.shiftKey);
    } else if (drag.mode === 'create') {
      drag.moved ||= Math.hypot(px - drag.x0, py - drag.y0) > 4 / currentScale();
      if (drag.moved) {
        let w = Math.abs(px - drag.x0), h = Math.abs(py - drag.y0);
        if (event.shiftKey) w = h = Math.max(w, h);
        e.x = Math.round(Math.min(drag.x0, px)); e.y = Math.round(Math.min(drag.y0, py));
        e.w = Math.max(4, Math.round(w));
        if (e.type !== 'text' && e.type !== 'line') e.h = Math.max(4, Math.round(h));
        if (e.type === 'line') { e.w = Math.max(4, Math.round(Math.hypot(px - drag.x0, py - drag.y0))); e.rotation = Math.round(Math.atan2(py - drag.y0, px - drag.x0) * 1800 / Math.PI) / 10; e.x = Math.round((drag.x0 + px) / 2 - e.w / 2); e.y = Math.round((drag.y0 + py) / 2 - e.h / 2); }
      }
    }
    draw();
    drawOverlay(guides);
    renderInspector(true);
  });
  let lastDown = null;
  const finish = () => {
    if (!drag) return;
    const made = drag.mode === 'create' ? drag.e : null;
    drag = null;
    const changed = pendingBefore != null && pendingBefore !== snapshot();
    commit();
    if (!changed && !made) return;
    draw();
    renderInspector();
    if (made) {
      setTool('select');
      if (made.type === 'text') startEditing(made, true);
    }
  };
  listen(view, 'pointerup', finish);
  listen(view, 'pointercancel', finish);
  function resize(d, px, py, keep) {
    const s = d.start, e = d.e;
    const c0 = [s.x + s.w / 2, s.y + s.h / 2];
    const [qx, qy] = rotate(px - c0[0], py - c0[1], -s.rotation);
    let minX = -s.w / 2, maxX = s.w / 2, minY = -s.h / 2, maxY = s.h / 2;
    if (d.hx < 0) minX = Math.min(qx, maxX - 4); if (d.hx > 0) maxX = Math.max(qx, minX + 4);
    if (d.hy < 0) minY = Math.min(qy, maxY - 4); if (d.hy > 0) maxY = Math.max(qy, minY + 4);
    let w = maxX - minX, h = maxY - minY;
    if (keep && d.hx && d.hy && e.type !== 'text') {
      if (w / h > d.ratio) h = w / d.ratio; else w = h * d.ratio;
      if (d.hx < 0) minX = maxX - w; else maxX = minX + w;
      if (d.hy < 0) minY = maxY - h; else maxY = minY + h;
    }
    const [ox, oy] = rotate((minX + maxX) / 2, (minY + maxY) / 2, s.rotation);
    e.w = Math.round(w);
    if (e.type !== 'text' && e.type !== 'line') e.h = Math.round(h);
    e.x = Math.round(c0[0] + ox - e.w / 2);
    e.y = Math.round(c0[1] + oy - (e.type === 'text' || e.type === 'line' ? s.h : e.h) / 2);
  }

  function create(kind, x, y) {
    const p = scene.palette;
    const size = Math.round(Math.min(scene.width, scene.height) * 0.22);
    const base = { id: newId(), type: kind, x: Math.round(x), y: Math.round(y), w: size, h: size, rotation: 0, opacity: 1 };
    let made;
    if (kind === 'text') {
      made = { ...base, w: Math.round(scene.width * 0.5), text: 'Text', fontSize: Math.round(scene.width * 0.045), fontWeight: 600, font: 'sans', align: 'left', lineHeight: 1.2, fill: p.ink, fillRole: 'ink', name: 'Text' };
    } else if (kind === 'line') {
      made = { ...base, w: size * 1.5, h: 8, stroke: p.ink, strokeRole: 'ink', strokeWidth: Math.max(2, Math.round(scene.width / 270)), name: 'Line' };
    } else {
      made = { ...base, fill: p.accent, fillRole: 'accent', radius: kind === 'rect' ? Math.round(size * 0.08) : 0, name: kind === 'rect' ? 'Rectangle' : 'Ellipse' };
    }
    const [normalized] = normalizeScene({ ...scene, elements: [made] }, assets).elements;
    scene.elements.push(normalized);
    return normalized;
  }
  function setTool(id) { tool = id; stage.dataset.tool = id; update(); }

  // ---- Text editing in place ----
  function startEditing(e, fresh = false) {
    if (e.locked) return;
    selected = e.id;
    begin();
    const scale = currentScale();
    const box = view.getBoundingClientRect(), host = stage.getBoundingClientRect();
    const area = el('textarea', { class: 'design-text-edit', 'aria-label': 'Edit text', spellcheck: 'true' });
    area.value = e.text;
    Object.assign(area.style, {
      left: box.left - host.left + stage.scrollLeft + e.x * scale + 'px', top: box.top - host.top + stage.scrollTop + e.y * scale + 'px',
      width: e.w * scale + 'px', minHeight: e.h * scale + 'px', font: `${e.italic ? 'italic ' : ''}${e.fontWeight} ${e.fontSize * scale}px/${e.lineHeight} ${FONTS[e.font]}`,
      textAlign: e.align, color: e.fill, letterSpacing: e.letterSpacing * scale + 'px', textTransform: e.upper ? 'uppercase' : 'none',
      transform: e.rotation ? `rotate(${e.rotation}deg)` : '',
    });
    const original = e.text;
    editing = { e, area };
    stage.append(area);
    layer.querySelector(`[id="${CSS.escape(e.id)}"]`)?.setAttribute('visibility', 'hidden');
    drawOverlay();
    area.focus();
    if (fresh) area.select();
    const done = cancel => {
      if (!editing) return;
      editing = null;
      if (cancel) e.text = original;
      else e.text = area.value.slice(0, 2000) || 'Text';
      area.remove();
      commit();
      draw();
      renderInspector();
      wrap.focus({ preventScroll: true });
    };
    area.addEventListener('input', () => { e.text = area.value || ' '; e.h = textHeight(e); area.style.minHeight = e.h * scale + 'px'; });
    area.addEventListener('blur', () => done(false));
    area.addEventListener('keydown', ev => {
      ev.stopPropagation();
      if (ev.key === 'Escape') { ev.preventDefault(); done(true); }
      if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); done(false); }
    });
  }

  // ---- Keyboard ----
  // Shortcuts work while focus is in the editor, or nowhere in particular
  // (re-rendering the inspector can drop focus back to the page).
  listen(document, 'keydown', event => {
    if (!wrap.isConnected || !(wrap.contains(event.target) || event.target === document.body)) return;
    if (event.target.closest('input, textarea, select, [contenteditable=true]') || editing) return;
    const e = element(), mod = event.ctrlKey || event.metaKey, key = event.key.toLowerCase();
    if (mod && key === 'z') { event.preventDefault(); event.shiftKey ? redo() : undo(); return; }
    if (mod && key === 'y') { event.preventDefault(); redo(); return; }
    if (mod && key === 's') { event.preventDefault(); if (saveButton && !saveButton.disabled) void save(false).catch(report); return; }
    if (mod && key === 'd' && e) { event.preventDefault(); duplicate(); return; }
    if (!mod && !event.altKey) {
      const toolKey = TOOLS.find(t => t[2].toLowerCase() === key);
      if (toolKey) { setTool(toolKey[0]); return; }
    }
    if (!e) return;
    if (['Delete', 'Backspace'].includes(event.key) && !e.locked) { event.preventDefault(); remove(); return; }
    if (event.key === 'Escape') { selected = null; drawOverlay(); renderInspector(); return; }
    if (event.key === 'Enter' && e.type === 'text') { event.preventDefault(); startEditing(e); return; }
    const step = event.shiftKey ? 10 : 1;
    const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (moves[event.key] && !e.locked) {
      event.preventDefault();
      change(() => { e.x += moves[event.key][0]; e.y += moves[event.key][1]; });
    }
  });
  function remove() { const e = element(); if (!e) return; change(() => { scene.elements = scene.elements.filter(x => x !== e); selected = null; }, 'Deleted. Ctrl+Z restores it.'); }
  function duplicate() {
    const e = element(); if (!e) return;
    change(() => { const copy = { ...clone(e), id: newId(), x: e.x + 24, y: e.y + 24 }; scene.elements.splice(scene.elements.indexOf(e) + 1, 0, copy); selected = copy.id; });
  }
  function reorder(where) {
    const e = element(); if (!e) return;
    change(() => {
      const list = scene.elements, at = list.indexOf(e);
      list.splice(at, 1);
      const to = where === 'front' ? list.length : where === 'back' ? 0 : where === 'up' ? Math.min(list.length, at + 1) : Math.max(0, at - 1);
      list.splice(to, 0, e);
    });
  }

  // ---- Images ----
  async function addImage(file, at) {
    if (!/^image\/(png|jpeg|webp|gif)$/.test(file.type)) throw new Error('Choose a PNG, JPEG, WebP or GIF image.');
    if (file.size > 25 * 1024 * 1024) throw new Error('Choose an image up to 25 MB.');
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = el('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const url = canvas.toDataURL(file.type === 'image/jpeg' ? 'image/jpeg' : 'image/png', 0.9);
    const id = 'img' + newId();
    assets[id] = url;
    const fit = Math.min(scene.width * 0.6 / canvas.width, scene.height * 0.6 / canvas.height, 1 / scale);
    const w = Math.round(canvas.width * fit), h = Math.round(canvas.height * fit);
    const [x, y] = at || [scene.width / 2, scene.height / 2];
    change(() => {
      const [image] = normalizeScene({ ...scene, elements: [{ id: newId(), type: 'image', asset: id, x: Math.round(x - w / 2), y: Math.round(y - h / 2), w, h, name: file.name.slice(0, 60) }] }, assets).elements;
      scene.elements.push(image);
      selected = image.id;
    }, 'Image added.');
  }
  listen(imageInput, 'change', () => { const file = imageInput.files[0]; imageInput.value = ''; if (file) addImage(file).catch(report); });
  listen(stage, 'dragover', e => { if ([...e.dataTransfer.items].some(i => i.kind === 'file')) e.preventDefault(); });
  listen(stage, 'drop', e => {
    const file = [...e.dataTransfer.files].find(f => f.type.startsWith('image/'));
    if (!file) return;
    e.preventDefault();
    addImage(file, point(e)).catch(report);
  });

  // ---- Template picker for a new design ----
  const picker = el('div', { class: 'design-picker', role: 'dialog', 'aria-label': 'Start a design' });
  let pickerPalette = 0;
  function renderPicker() {
    picker.replaceChildren(el('h2', {}, 'Start a design'), el('p', { class: 'muted' }, 'Pick a layout. You can change everything afterwards, and the local model can write its text from a short brief.'));
    const grid = el('div', { class: 'design-picker-grid' });
    for (const [id, template] of Object.entries(TEMPLATES)) {
      const preview = templateScene(id, pickerPalette);
      const card = el('button', { type: 'button', class: 'design-template' });
      const thumb = el('span', { class: 'design-thumb' });
      thumb.innerHTML = sceneSvg(preview, {}, { metadata: false }).replace(/^<\?xml[^>]*>\s*/, '');
      card.append(thumb, el('span', {}, template.label));
      listen(card, 'click', () => {
        change(() => {
          const next = templateScene(id, pickerPalette);
          scene.width = next.width; scene.height = next.height; scene.palette = next.palette;
          scene.background = next.background; scene.backgroundRole = next.backgroundRole; scene.elements = next.elements;
        }, `${template.label} ready. Describe it under “Write the text” to fill it in.`);
        model.pickerDismissed = true;
        zoom = 0;
        draw();
      });
      grid.append(card);
    }
    const swatches = el('div', { class: 'design-palettes', 'aria-label': 'Palette' });
    PALETTES.forEach((palette, n) => swatches.append(paletteButton(palette, n === pickerPalette, () => { pickerPalette = n; renderPicker(); })));
    picker.append(swatches, grid);
  }
  stage.append(picker);
  renderPicker();

  function paletteButton(palette, pressed, action) {
    const b = el('button', { type: 'button', class: 'design-palette', 'aria-pressed': String(pressed), title: palette.name, 'aria-label': palette.name + ' palette' });
    for (const role of ['bg', 'soft', 'accent', 'ink']) b.append(Object.assign(el('i'), { style: `background:${palette[role]}` }));
    listen(b, 'click', action);
    return b;
  }

  // ---- Inspector ----
  function field(label, input) {
    const wrapField = el('label', { class: 'design-field' });
    wrapField.append(el('span', {}, label), input);
    return wrapField;
  }
  function numberInput(value, set, attrs = {}) {
    const input = el('input', { type: 'number', step: attrs.step || '1', value: String(Math.round(value * 100) / 100), ...attrs });
    listen(input, 'focus', () => begin());
    listen(input, 'input', () => { const v = parseFloat(input.value); if (Number.isFinite(v)) { set(v); draw(); } });
    listen(input, 'change', () => { commit(); renderInspector(); });
    return input;
  }
  function colorInput(value, set) {
    const input = el('input', { type: 'color', value });
    listen(input, 'focus', () => begin());
    listen(input, 'input', () => { set(input.value); draw(); });
    listen(input, 'change', () => { commit(); renderInspector(); });
    return input;
  }
  function select(value, choices, set) {
    const input = el('select');
    for (const [v, label] of choices) input.append(el('option', { value: v }, label));
    input.value = String(value);
    listen(input, 'change', () => change(() => set(input.value)));
    return input;
  }
  function roleChips(current, set) {
    const row = el('div', { class: 'design-roles' });
    for (const role of ['bg', 'soft', 'accent', 'ink']) {
      const b = el('button', { type: 'button', class: 'design-role', 'aria-pressed': String(current === role), title: `Use the palette’s ${role} colour`, 'aria-label': `Palette ${role}` });
      b.style.background = scene.palette[role];
      listen(b, 'click', () => change(() => set(role, scene.palette[role])));
      row.append(b);
    }
    return row;
  }
  function section(title) { const s = el('section', { class: 'design-section' }); s.append(el('h3', {}, title)); return s; }

  function renderInspector(quiet = false) {
    if (quiet && document.activeElement && inspector.contains(document.activeElement)) return;
    const e = element();
    inspector.replaceChildren();
    if (!e) return renderCanvasInspector();
    const head = section(e.name || e.type);
    const grid = el('div', { class: 'design-grid' });
    grid.append(
      field('X', numberInput(e.x, v => { e.x = v; })), field('Y', numberInput(e.y, v => { e.y = v; })),
      field('W', numberInput(e.w, v => { e.w = Math.max(1, v); }, { min: '1' })),
      field('H', e.type === 'text' ? Object.assign(el('input', { type: 'number', value: String(Math.round(e.h)), disabled: '' })) : numberInput(e.h, v => { e.h = Math.max(1, v); }, { min: '1' })),
      field('Rotate', numberInput(e.rotation, v => { e.rotation = v; }, { step: '1' })),
      field('Opacity', numberInput(Math.round(e.opacity * 100), v => { e.opacity = Math.min(1, Math.max(0, v / 100)); }, { min: '0', max: '100' })),
    );
    head.append(grid);
    inspector.append(head);
    if (e.type === 'text') inspector.append(textSection(e));
    if (e.type !== 'line' && e.type !== 'image') {
      const fill = section('Fill');
      fill.append(roleChips(e.fillRole, (role, c) => { e.fillRole = role; e.fill = c; }), field('Colour', colorInput(e.fill, v => { e.fill = v; e.fillRole = ''; })));
      inspector.append(fill);
    }
    if (e.type !== 'text') {
      const stroke = section(e.type === 'line' ? 'Line' : 'Outline');
      stroke.append(roleChips(e.strokeRole, (role, c) => { e.strokeRole = role; e.stroke = c; }),
        el('div', { class: 'design-grid' }));
      stroke.lastChild.append(field('Colour', colorInput(e.stroke, v => { e.stroke = v; e.strokeRole = ''; })),
        field('Width', numberInput(e.strokeWidth, v => { e.strokeWidth = Math.max(0, v); }, { min: '0' })));
      if (e.type === 'rect' || e.type === 'image') stroke.lastChild.append(field('Corners', numberInput(e.radius, v => { e.radius = Math.max(0, v); }, { min: '0' })));
      if (e.type === 'image') stroke.lastChild.append(field('Fit', select(e.fit, [['cover', 'Fill'], ['contain', 'Fit']], v => { e.fit = v; })));
      inspector.append(stroke);
    }
    const arrange = section('Arrange');
    const row = el('div', { class: 'design-buttons' });
    button(row, 'Forward', () => reorder('up'));
    button(row, 'Backward', () => reorder('down'));
    button(row, 'To front', () => reorder('front'));
    button(row, 'To back', () => reorder('back'));
    const align = el('div', { class: 'design-buttons' });
    const W = scene.width, H = scene.height;
    button(align, 'Left', () => change(() => { e.x = 0; }), { title: 'Align to the left edge' });
    button(align, 'Center', () => change(() => { e.x = Math.round((W - e.w) / 2); }), { title: 'Center horizontally' });
    button(align, 'Right', () => change(() => { e.x = Math.round(W - e.w); }), { title: 'Align to the right edge' });
    button(align, 'Middle', () => change(() => { e.y = Math.round((H - e.h) / 2); }), { title: 'Center vertically' });
    const actions = el('div', { class: 'design-buttons' });
    button(actions, 'Duplicate', duplicate, { title: 'Duplicate (Ctrl+D)' });
    button(actions, e.locked ? 'Unlock' : 'Lock', () => change(() => { e.locked = !e.locked; }));
    button(actions, 'Delete', remove, { class: 'design-danger', title: 'Delete (Del)' });
    arrange.append(row, align, actions);
    inspector.append(arrange);
  }

  function textSection(e) {
    const s = section('Text');
    const area = el('textarea', { rows: '3', maxlength: '2000', 'aria-label': 'Text content' });
    area.value = e.text;
    listen(area, 'focus', () => begin());
    listen(area, 'input', () => { e.text = area.value || ' '; draw(); });
    listen(area, 'change', () => { commit(); });
    s.append(area);
    const grid = el('div', { class: 'design-grid' });
    grid.append(
      field('Font', select(e.font, [['sans', 'Sans'], ['serif', 'Serif'], ['mono', 'Mono']], v => { e.font = v; })),
      field('Size', numberInput(e.fontSize, v => { e.fontSize = Math.max(4, v); }, { min: '4' })),
      field('Weight', select(e.fontWeight, [[300, 'Light'], [400, 'Regular'], [500, 'Medium'], [600, 'Semibold'], [700, 'Bold'], [800, 'Heavy']], v => { e.fontWeight = Number(v); })),
      field('Align', select(e.align, [['left', 'Left'], ['center', 'Center'], ['right', 'Right']], v => { e.align = v; })),
      field('Line height', numberInput(e.lineHeight, v => { e.lineHeight = Math.min(3, Math.max(0.7, v)); }, { step: '0.05' })),
      field('Spacing', numberInput(e.letterSpacing, v => { e.letterSpacing = v; }, { step: '0.5' })),
      field('Role', select(e.role, [['', 'None'], ...Object.entries(ROLES).map(([k, r]) => [k, r.label[0] + r.label.slice(1).toLowerCase()])], v => { e.role = v; })),
    );
    const toggles = el('div', { class: 'design-buttons' });
    button(toggles, 'Italic', () => change(() => { e.italic = !e.italic; }), { 'aria-pressed': String(e.italic) });
    button(toggles, 'Uppercase', () => change(() => { e.upper = !e.upper; }), { 'aria-pressed': String(e.upper) });
    s.append(grid, toggles);
    if (complete) s.append(rewriteBox(e));
    return s;
  }

  function rewriteBox(e) {
    const box = el('div', { class: 'design-ai' });
    const row = el('div', { class: 'design-buttons' });
    const result = el('div', { class: 'design-ai-result', hidden: '' });
    const run = async (kind, instruction) => {
      const id = ++aiRun;
      result.hidden = false;
      result.replaceChildren(el('p', { class: 'muted' }, 'Working locally…'));
      try {
        const reply = await complete(rewriteMessages(kind, e.text, instruction), { maxTokens: 120, params: QUICK.params });
        if (id !== aiRun || destroyed) return;
        const suggestion = cleanReply(reply, e.text).slice(0, 2000);
        const diff = el('p', { class: 'write-diff' });
        diff.append(...wordDiff(e.text, suggestion).map(p => p.op === '=' ? document.createTextNode(p.text) : el(p.op === '+' ? 'ins' : 'del', {}, p.text)));
        const actions = el('div', { class: 'design-buttons' });
        button(actions, 'Accept', () => change(() => { e.text = suggestion; }, 'Text updated. Ctrl+Z restores it.'), { class: 'pri' });
        button(actions, 'Reject', () => { result.hidden = true; });
        result.replaceChildren(diff, actions);
      } catch (error) {
        if (id === aiRun) result.replaceChildren(el('p', { class: 'bad' }, error instanceof ModelBusy ? 'The local model is busy.' : error.message));
      }
    };
    button(row, 'Shorter', () => run('custom', `Make it shorter, at most ${Math.max(2, Math.ceil(e.text.split(/\s+/).length * 0.6))} words.`));
    button(row, 'Punchier', () => run('custom', 'Make it punchier and more vivid, about the same length.'));
    button(row, 'Fix spelling', () => run('fix'));
    box.append(el('span', { class: 'design-ai-label' }, 'Local AI'), row, result);
    return box;
  }

  function renderCanvasInspector() {
    const canvas = section('Canvas');
    const sizes = el('select', { 'aria-label': 'Canvas size' });
    const current = SIZES.find(s => s.width === scene.width && s.height === scene.height);
    for (const s of SIZES) sizes.append(el('option', { value: s.id }, `${s.label} · ${s.width}×${s.height}`));
    sizes.append(el('option', { value: 'custom' }, `Custom · ${scene.width}×${scene.height}`));
    sizes.value = current?.id || 'custom';
    listen(sizes, 'change', () => {
      const s = SIZES.find(x => x.id === sizes.value);
      if (!s) return;
      change(() => {
        const kx = s.width / scene.width, ky = s.height / scene.height, k = Math.min(kx, ky);
        for (const e of scene.elements) {
          const cx = (e.x + e.w / 2) * kx, cy = (e.y + e.h / 2) * ky;
          e.w = Math.round(e.w * k); e.h = Math.round(e.h * k);
          if (e.type === 'text') e.fontSize = Math.round(e.fontSize * k * 10) / 10;
          e.x = Math.round(cx - e.w / 2); e.y = Math.round(cy - e.h / 2);
        }
        scene.width = s.width; scene.height = s.height;
      }, `Resized to ${s.label}.`);
      zoom = 0;
      layout();
    });
    const grid = el('div', { class: 'design-grid' });
    grid.append(field('Background', colorInput(scene.background, v => { scene.background = v; scene.backgroundRole = ''; })));
    canvas.append(field('Size', sizes), grid);
    const palette = section('Palette');
    const swatches = el('div', { class: 'design-palettes' });
    PALETTES.forEach(p => swatches.append(paletteButton(p, scene.palette.name === p.name, () => change(() => applyPalette(scene, p), `${p.name} palette.`))));
    palette.append(swatches);
    inspector.append(canvas, palette);
    const roles = [...new Set(scene.elements.filter(e => e.type === 'text' && e.role).map(e => e.role))];
    if (complete) {
      const ai = section('Write the text');
      ai.dataset.slideAi = '';
      const brief = el('textarea', { rows: '3', maxlength: '600', placeholder: 'What is it for? e.g. “Bake sale at Oak School, Saturday 10–2, cookies $2”', 'aria-label': 'Design brief' });
      brief.value = model.brief || '';
      listen(brief, 'input', () => { model.brief = brief.value; go.disabled = !brief.value.trim() || !roles.length; });
      const go = el('button', { type: 'button', class: 'pri' }, 'Fill the text');
      go.disabled = !brief.value.trim() || !roles.length;
      const note = el('p', { class: 'muted' }, roles.length
        ? `The local model writes the ${roles.map(r => ROLES[r].label.toLowerCase()).join(', ')}. Only the brief is sent.`
        : 'Give text layers a role (headline, details…) so the local model knows what to write.');
      listen(go, 'click', () => void fill(brief.value.trim(), go, note).catch(report));
      ai.append(brief, go, note);
      inspector.append(ai);
    }
    const layers = section('Layers');
    const list = el('ol', { class: 'design-layers' });
    for (const e of [...scene.elements].reverse()) {
      const item = el('li');
      const b = el('button', { type: 'button' }, (e.name || e.type) + (e.type === 'text' ? ` · ${e.text.slice(0, 24)}` : '') + (e.locked ? ' · locked' : ''));
      listen(b, 'click', () => { selected = e.id; drawOverlay(); renderInspector(); });
      item.append(b);
      list.append(item);
    }
    if (!scene.elements.length) list.append(el('li', { class: 'muted' }, 'Nothing here yet.'));
    layers.append(list);
    inspector.append(layers);
  }

  async function fill(brief, go, note) {
    const { roles, messages } = slotMessages(scene, brief);
    if (!roles.length) return;
    go.disabled = true;
    note.textContent = 'Working locally…';
    try {
      const reply = await complete(messages, { maxTokens: 40 + roles.length * 40, params: QUICK.params });
      const slots = parseSlots(cleanReply(reply), roles);
      if (!Object.keys(slots).length) throw new Error('The local model didn’t follow the format. Try again or rephrase the brief.');
      change(() => {
        for (const e of scene.elements) {
          if (e.type !== 'text' || !slots[e.role]) continue;
          const before = e.h;
          e.text = slots[e.role];
          // Keep the layout: shrink type that would overflow its old space.
          for (let n = 0; n < 12 && textHeight(e) > Math.max(before * 1.25, e.fontSize * e.lineHeight * 1.01); n++) e.fontSize = Math.round(e.fontSize * 0.92 * 10) / 10;
        }
      }, `Filled ${Object.keys(slots).length} text ${Object.keys(slots).length === 1 ? 'layer' : 'layers'}. Ctrl+Z restores the previous text.`);
    } finally {
      if (!destroyed) { go.disabled = false; note.textContent = ''; }
    }
  }

  // ---- Save and export ----
  function svgBytes() { return new TextEncoder().encode(sceneSvg(scene, assets)); }
  async function save(copy) {
    if (busy) return;
    busy = true; update();
    try {
      if (!copy) await beforeSave?.();
      const bytes = svgBytes();
      parseDesign(bytes); // Never write something Work cannot read back.
      if (await onSave(bytes, { copy }) === false) return;
      if (copy) say('SVG downloaded.');
      else { model.dirty = false; say('Saved to the original design.'); }
    } finally {
      busy = false;
      if (!destroyed) update();
    }
  }
  async function render(scale) {
    const svg = sceneSvg(scene, assets, { metadata: false, fontFaces: await embeddedFonts() });
    const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      const canvas = el('canvas');
      canvas.width = Math.round(scene.width * scale);
      canvas.height = Math.round(scene.height * scale);
      canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
      return canvas;
    } finally { URL.revokeObjectURL(url); }
  }
  async function exportImage(kind) {
    if (busy) return;
    busy = true; update();
    say(`Exporting ${kind.toUpperCase()}…`);
    try {
      const scale = Math.min(2, Math.sqrt(32_000_000 / (scene.width * scene.height)));
      const canvas = await render(scale);
      const png = await new Promise((resolve, reject) => canvas.toBlob(b => b ? resolve(b) : reject(new Error('Could not export this design.')), 'image/png'));
      let blob = png;
      if (kind === 'pdf') {
        const { PDFDocument } = globalThis.PDFLib;
        const pdf = await PDFDocument.create();
        const image = await pdf.embedPng(new Uint8Array(await png.arrayBuffer()));
        const page = pdf.addPage([scene.width * 0.75, scene.height * 0.75]);
        page.drawImage(image, { x: 0, y: 0, width: scene.width * 0.75, height: scene.height * 0.75 });
        pdf.setTitle(fileName.replace(/\.design\.svg$/i, ''));
        pdf.setProducer('Flagtune Work');
        blob = new Blob([await pdf.save()], { type: 'application/pdf' });
      }
      const name = fileName.replace(/\.design\.svg$/i, '') + '.' + kind;
      if (globalThis.FlagtuneWork) {
        if (await FlagtuneWork.exportCopy(new Uint8Array(await blob.arrayBuffer()), name, blob.type)) {
          say(`${kind.toUpperCase()} exported.`);
        }
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = el('a', { href: url, download: name });
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      say(`${kind.toUpperCase()} exported.`);
    } finally {
      busy = false;
      if (!destroyed) update();
    }
  }

  const resizeObserver = new ResizeObserver(() => { if (!zoom) layout(); });
  resizeObserver.observe(stage);
  setTool('select');
  draw();
  renderInspector();
  update();
  say(model.dirty ? 'Unsaved changes' : '');
  return {
    destroy() {
      destroyed = true;
      if (editing) editing.area.blur();
      resizeObserver.disconnect();
      abort.abort();
      model.scene = scene;
    },
  };
}

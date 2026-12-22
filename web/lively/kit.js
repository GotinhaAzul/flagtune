"use strict";
/* lively-ui kit: the small helpers that make a UI feel snappy. No dependencies.
   Needs a <div class="toast" id="toast" role="status"></div> in the page for toast(). */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/** Replace an element's HTML only when it changed: no flicker, focus and scroll survive polling. */
function patch(el, html) { if (typeof el === "string") el = $(el); if (el && el._html !== html) { el.innerHTML = html; el._html = html; } return el; }

/** localStorage that never throws (private windows, blocked storage). */
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
                set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };

/** Say what happened, in plain words. Springs up, fades away. */
function toast(text, ms = 2800, action = null) {
  const t = $("#toast"); if (!t) return; t.textContent = text; t.classList.add("on");
  t.style.pointerEvents = action ? "auto" : "";
  if (action) {
    const b = document.createElement("button"); b.textContent = action.label;
    b.onclick = () => { t.classList.remove("on"); t.style.pointerEvents = ""; action.run(); };
    t.append(b);
  }
  clearTimeout(t._h); t._h = setTimeout(() => { t.classList.remove("on"); t.style.pointerEvents = ""; }, ms);
}
/** A tiny buzz on a phone for actions that start something. */
const buzz = () => { try { navigator.vibrate?.(8); } catch {} };
function copy(text) { (navigator.clipboard?.writeText(text) || Promise.reject()).then(() => toast("Copied"), () => prompt("Copy:", text)); }

/** POST that toasts the server's reason on failure, so callers only handle success. */
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.ok === false) toast(j.error || "That didn't work", 6000);
  return j;
}

/** Three square dots, never a spinner. */
const LOADING = `<div class="loading"><span class="dots"><i></i><i></i><i></i></span></div>`;
const phaseHtml = text => `<div class="phase"><span class="dots"><i></i><i></i><i></i></span>${esc(text)}</div>`;
/** An empty state with a little character, so blank screens don't feel dead (needs sprites.js). */
const emptyArt = (text, sprite = "ghost") => `<div class="empty-art">${spriteSvg({ sprite, color: "#7a8296" }, "ps-live")}<span>${esc(text)}</span></div>`;

/** Number children for the .stagger entrance (call after rendering a list/grid). */
const stagger = el => [...(typeof el === "string" ? $(el) : el).children].forEach((c, i) => c.style.setProperty("--i", Math.min(i, 12)));

/** Restart a one-shot CSS animation class (dice roll, pop) on every press. */
function replay(el, cls) { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); }

/** Poll while visible; refresh at once when the tab comes back. Paint from cache first:
      const cached = store.get("status"); if (cached) render(cached);
      every(4000, async () => { const s = await (await fetch("/api/status")).json(); store.set("status", s); render(s); }); */
function every(ms, fn) {
  const tick = () => { if (!document.hidden) fn(); };
  tick(); const h = setInterval(tick, ms);
  document.addEventListener("visibilitychange", tick);
  return () => { clearInterval(h); document.removeEventListener("visibilitychange", tick); };
}

/** A textarea that grows with its content up to `max` px. */
function autosize(ta, max = innerHeight * .4) { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, max) + "px"; }

/** Enter sends on a laptop (fine pointer), Shift+Enter is a newline; on a phone Enter is a newline. */
function sendOnEnter(ta, send) {
  ta.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && matchMedia("(pointer:fine)").matches) { e.preventDefault(); send(); } });
}
/** One-letter shortcut that ignores typing in fields. Show it in the UI as <kbd>N</kbd>. */
function shortcut(key, fn) {
  document.addEventListener("keydown", e => {
    if (e.key !== key || e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input, textarea, select, [contenteditable]")) return;
    e.preventDefault(); fn();
  });
}

/** Paint a 16x16 pixel canvas while a job runs. Pace = elapsed / expected seconds, fast at first,
    holds at ~98% and keeps flipping a pixel per tick so it never looks frozen.
      const p = pxPaint(canvas, { color: "#ff7aa8", expected: 40, bar: $(".pbar") }); ... p.stop(); */
function pxPaint(cv, { color = "#e8925a", expected = 30, bar = null, started = Date.now() / 1000 } = {}) {
  const ctx = cv.getContext("2d"); cv.width = cv.height = 16;
  const pal = [color, mixHex(color, "#ffffff", .4), mixHex(color, "#000000", .3), "#ffcf4a", "#79c9ff", "#6cc070", "#f4f1ea", "#c08cff"];
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--raised").trim() || "#1a1e28";
  ctx.fillRect(0, 0, 16, 16);
  const cells = [...Array(256).keys()].sort(() => Math.random() - .5);
  let done = 0;
  const timer = setInterval(() => {
    const target = Math.min(250, Math.round(256 * Math.min(1, (Date.now() / 1000 - started) / expected) ** .8));
    for (let i = 0, n = Math.max(1, target - done); i < n; i++) {
      const c = done < 250 ? cells[done++] : cells[Math.floor(Math.random() * 256)];
      ctx.fillStyle = pal[Math.floor(Math.random() * pal.length)];
      ctx.fillRect(c % 16, Math.floor(c / 16), 1, 1);
    }
    if (bar) bar.style.width = `${Math.round(100 * done / 256)}%`;
  }, 140);
  return { stop() { clearInterval(timer); if (bar) bar.style.width = "100%"; } };
}

/** Seeded RNG (mulberry32) for pixel scenes that look the same on every redraw. */
function rng(seed) {
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
/** Set up a low-res canvas for pixel art: returns {g, W, H} in art pixels (P screen px each). */
function pxCanvas(cv, P = cv.clientWidth < 520 ? 4 : 6) {
  const W = Math.max(16, Math.ceil(cv.clientWidth / P)), H = Math.max(12, Math.ceil(cv.clientHeight / P));
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  return { g: cv.getContext("2d"), W, H };
}

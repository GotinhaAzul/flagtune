// Designs are ordinary SVG files (".design.svg") that any browser or
// editor can show. Work keeps its editable scene as JSON in the SVG metadata
// and never renders SVG markup from a file: it validates the scene and draws
// it again. Images live once, as data URLs on their <image> elements.

import { tx } from '../app/i18n.js';
export const MAX_DESIGN_BYTES = 30 * 1024 * 1024;
export const DESIGN_MIME = 'image/svg+xml';
const SVG = 'http://www.w3.org/2000/svg';
const META = 'https://flagtune.dev/work/design';
const MAX_ELEMENTS = 400;
const MAX_TEXT = 2000;
const IMAGE_URL = /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$/;
const COLOR = /^#[0-9a-f]{6}$/i;

export const FONTS = {
  sans: '"Geist", "Inter", "Helvetica Neue", Arial, sans-serif',
  serif: 'Georgia, "Times New Roman", serif',
  mono: '"Geist Mono", "SF Mono", Menlo, Consolas, monospace',
};

export const SIZES = [
  { id: 'post', label: tx`Square post`, width: 1080, height: 1080 },
  { id: 'portrait', label: tx`Portrait post`, width: 1080, height: 1350 },
  { id: 'story', label: tx`Story`, width: 1080, height: 1920 },
  { id: 'slide', label: tx`Slide 16:9`, width: 1920, height: 1080 },
  { id: 'a4', label: tx`A4 page`, width: 794, height: 1123 },
];

// Each palette names roles; elements paint with a role, so one click re-themes.
export const PALETTES = [
  { name: 'Violet', bg: '#f6f3ff', ink: '#1d1736', accent: '#7c5cff', soft: '#e4dcff' },
  { name: 'Lime', bg: '#101410', ink: '#f3f7ea', accent: '#c6f24e', soft: '#27301f' },
  { name: 'Coral', bg: '#fff4ef', ink: '#2b1610', accent: '#ff6a4d', soft: '#ffd9cd' },
  { name: 'Ocean', bg: '#0e1b2c', ink: '#eaf2ff', accent: '#4cc3ff', soft: '#1b3352' },
  { name: 'Sand', bg: '#f4ede1', ink: '#2c261c', accent: '#c0843d', soft: '#e6d8bf' },
  { name: 'Mono', bg: '#ffffff', ink: '#111111', accent: '#111111', soft: '#ececec' },
  { name: 'Forest', bg: '#eef3ec', ink: '#14261b', accent: '#2f8f5b', soft: '#d3e5d5' },
  { name: 'Night', bg: '#15121f', ink: '#f4f0ff', accent: '#ff5fa2', soft: '#2a2340' },
];

// Text roles the local model can fill from a brief, with word limits it can keep.
export const ROLES = {
  headline: { label: 'HEADLINE', words: 6, hint: 'a short, catchy headline' },
  subhead: { label: 'SUBHEAD', words: 12, hint: 'one supporting line' },
  body: { label: 'DETAILS', words: 28, hint: 'the key details: what, when, where' },
  cta: { label: 'BUTTON', words: 3, hint: 'a call to action' },
  footer: { label: 'FOOTER', words: 8, hint: 'a small footer line, such as a website or place' },
};

let counter = 0;
export const newId = () => 'e' + Date.now().toString(36) + (counter++).toString(36);

const num = (v, min, max, fallback) => Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : fallback;
const str = (v, max, fallback = '') => typeof v === 'string' ? v.slice(0, max) : fallback;
const pick = (v, options, fallback) => options.includes(v) ? v : fallback;
const color = (v, fallback) => typeof v === 'string' && COLOR.test(v) ? v.toLowerCase() : fallback;

export function normalizeScene(raw, assets = {}) {
  if (!raw || typeof raw !== 'object') throw new Error(tx`This design has no scene Work can read.`);
  const width = Math.round(num(raw.width, 16, 8000, 1080)), height = Math.round(num(raw.height, 16, 8000, 1080));
  const base = PALETTES[0];
  const palette = {
    name: str(raw.palette?.name, 40, tx`Custom`),
    bg: color(raw.palette?.bg, base.bg), ink: color(raw.palette?.ink, base.ink),
    accent: color(raw.palette?.accent, base.accent), soft: color(raw.palette?.soft, base.soft),
  };
  const paint = v => pick(v, ['bg', 'ink', 'accent', 'soft', ''], '');
  const elements = (Array.isArray(raw.elements) ? raw.elements : []).slice(0, MAX_ELEMENTS).map(e => {
    const type = pick(e?.type, ['rect', 'ellipse', 'text', 'image', 'line'], null);
    if (!type) return null;
    const out = {
      id: str(e.id, 40) || newId(), type, name: str(e.name, 60),
      x: num(e.x, -20000, 20000, 0), y: num(e.y, -20000, 20000, 0),
      w: num(e.w, 1, 20000, 100), h: num(e.h, 1, 20000, 100),
      rotation: num(e.rotation, -360, 360, 0), opacity: num(e.opacity, 0, 1, 1), locked: e.locked === true,
      fill: color(e.fill, '#7c5cff'), fillRole: paint(e.fillRole),
      stroke: color(e.stroke, '#1d1736'), strokeRole: paint(e.strokeRole), strokeWidth: num(e.strokeWidth, 0, 400, 0),
      radius: num(e.radius, 0, 10000, 0),
    };
    if (type === 'text') {
      Object.assign(out, {
        text: str(e.text, MAX_TEXT, tx`Text`), fontSize: num(e.fontSize, 4, 1000, 48), fontWeight: num(e.fontWeight, 100, 900, 400),
        font: pick(e.font, Object.keys(FONTS), 'sans'), align: pick(e.align, ['left', 'center', 'right'], 'left'),
        lineHeight: num(e.lineHeight, 0.7, 3, 1.2), letterSpacing: num(e.letterSpacing, -20, 100, 0),
        italic: e.italic === true, upper: e.upper === true, role: pick(e.role, Object.keys(ROLES), ''),
      });
    }
    if (type === 'image') {
      out.asset = str(e.asset, 40);
      out.fit = pick(e.fit, ['cover', 'contain'], 'cover');
      if (!assets[out.asset]) return null;
    }
    return out;
  }).filter(Boolean);
  return { version: 1, width, height, palette, background: color(raw.background, palette.bg), backgroundRole: paint(raw.backgroundRole ?? 'bg'), elements };
}

export function applyPalette(scene, palette) {
  scene.palette = { ...palette };
  if (scene.backgroundRole) scene.background = palette[scene.backgroundRole];
  for (const e of scene.elements) {
    if (e.fillRole) e.fill = palette[e.fillRole];
    if (e.strokeRole) e.stroke = palette[e.strokeRole];
  }
}

// ---- Text layout --------------------------------------------------------------
let measure;
export function fontCss(e, scale = 1) {
  return `${e.italic ? 'italic ' : ''}${e.fontWeight} ${e.fontSize * scale}px ${FONTS[e.font]}`;
}
export function layoutText(e) {
  measure ||= document.createElement('canvas').getContext('2d');
  measure.font = fontCss(e);
  const spacing = e.letterSpacing || 0;
  const width = text => measure.measureText(text).width + spacing * Math.max(0, [...text].length - 1);
  const source = e.upper ? e.text.toUpperCase() : e.text;
  const lines = [];
  for (const paragraph of source.split('\n')) {
    const words = paragraph.split(/(\s+)/).filter(w => w !== '');
    let line = '';
    for (const word of words) {
      const next = line + word;
      if (line && !/^\s+$/.test(word) && width(next.trimEnd()) > e.w) {
        lines.push(line.trimEnd());
        line = word.trimStart();
        // A single word wider than the box breaks by character.
        while (width(line) > e.w && line.length > 1) {
          let cut = line.length - 1;
          while (cut > 1 && width(line.slice(0, cut)) > e.w) cut--;
          lines.push(line.slice(0, cut));
          line = line.slice(cut);
        }
      } else line = next;
    }
    lines.push(line.trimEnd());
  }
  return lines;
}
export function textHeight(e) {
  return Math.max(e.fontSize * e.lineHeight, layoutText(e).length * e.fontSize * e.lineHeight);
}

// ---- SVG ---------------------------------------------------------------------
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const f = n => Math.round(n * 100) / 100;

export function elementSvg(e, assets) {
  const cx = e.x + e.w / 2, cy = e.y + e.h / 2;
  const transform = e.rotation ? ` transform="rotate(${f(e.rotation)} ${f(cx)} ${f(cy)})"` : '';
  const common = `id="${esc(e.id)}"${transform}${e.opacity < 1 ? ` opacity="${f(e.opacity)}"` : ''}`;
  const stroke = e.strokeWidth > 0 ? ` stroke="${e.stroke}" stroke-width="${f(e.strokeWidth)}"` : '';
  if (e.type === 'rect') return `<rect ${common} x="${f(e.x)}" y="${f(e.y)}" width="${f(e.w)}" height="${f(e.h)}" rx="${f(Math.min(e.radius, e.w / 2, e.h / 2))}" fill="${e.fill}"${stroke}/>`;
  if (e.type === 'ellipse') return `<ellipse ${common} cx="${f(cx)}" cy="${f(cy)}" rx="${f(e.w / 2)}" ry="${f(e.h / 2)}" fill="${e.fill}"${stroke}/>`;
  if (e.type === 'line') return `<line ${common} x1="${f(e.x)}" y1="${f(cy)}" x2="${f(e.x + e.w)}" y2="${f(cy)}" stroke="${e.stroke}" stroke-width="${f(Math.max(1, e.strokeWidth || e.h))}" stroke-linecap="round"/>`;
  if (e.type === 'image') {
    const clip = `clip-${esc(e.id)}`;
    return `<g ${common}><clipPath id="${clip}"><rect x="${f(e.x)}" y="${f(e.y)}" width="${f(e.w)}" height="${f(e.h)}" rx="${f(Math.min(e.radius, e.w / 2, e.h / 2))}"/></clipPath>` +
      `<image data-asset="${esc(e.asset)}" x="${f(e.x)}" y="${f(e.y)}" width="${f(e.w)}" height="${f(e.h)}" preserveAspectRatio="${e.fit === 'contain' ? 'xMidYMid meet' : 'xMidYMid slice'}" clip-path="url(#${clip})" href="${assets[e.asset]}"/></g>`;
  }
  const lines = layoutText(e);
  const anchor = { left: 'start', center: 'middle', right: 'end' }[e.align];
  const x = e.align === 'left' ? e.x : e.align === 'center' ? cx : e.x + e.w;
  const lineGap = e.fontSize * e.lineHeight;
  const first = e.y + (lineGap - e.fontSize) / 2 + e.fontSize * 0.8;
  const spans = lines.map((line, n) => `<tspan x="${f(x)}" y="${f(first + n * lineGap)}">${esc(line) || ' '}</tspan>`).join('');
  return `<text ${common} font-family="${esc(FONTS[e.font])}" font-size="${f(e.fontSize)}" font-weight="${e.fontWeight}"${e.italic ? ' font-style="italic"' : ''}${e.letterSpacing ? ` letter-spacing="${f(e.letterSpacing)}"` : ''} text-anchor="${anchor}" fill="${e.fill}" xml:space="preserve">${spans}</text>`;
}

export function sceneSvg(scene, assets, { metadata = true, fontFaces = '' } = {}) {
  const used = {};
  for (const e of scene.elements) if (e.type === 'image') used[e.asset] = true;
  const json = metadata ? JSON.stringify(scene) : '';
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="${SVG}" width="${scene.width}" height="${scene.height}" viewBox="0 0 ${scene.width} ${scene.height}">` +
    (metadata ? `<metadata><ft:design xmlns:ft="${META}" encoding="base64">${btoa(unescape(encodeURIComponent(json)))}</ft:design></metadata>` : '') +
    (fontFaces ? `<style>${fontFaces}</style>` : '') +
    `<rect width="100%" height="100%" fill="${scene.background}"/>` +
    scene.elements.map(e => elementSvg(e, assets)).join('') + '</svg>\n';
}

export function parseDesign(bytes) {
  if (bytes.length > MAX_DESIGN_BYTES) throw new Error(tx`This preview supports designs up to 30 MB.`);
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  const doc = new DOMParser().parseFromString(text, 'image/svg+xml');
  if (doc.getElementsByTagName('parsererror').length || doc.documentElement.localName !== 'svg') throw new Error(tx`This file is not a valid SVG.`);
  const meta = doc.getElementsByTagNameNS(META, 'design')[0];
  if (!meta) throw new Error(tx`This SVG was not made in Work, so it cannot be edited as a design.`);
  let raw;
  try { raw = JSON.parse(decodeURIComponent(escape(atob(meta.textContent.trim())))); }
  catch { throw new Error(tx`The design data in this SVG is damaged.`); }
  const assets = {};
  for (const image of doc.getElementsByTagNameNS(SVG, 'image')) {
    const id = image.getAttribute('data-asset'), href = image.getAttribute('href') || '';
    if (id && IMAGE_URL.test(href) && !assets[id]) assets[id] = href;
  }
  return { scene: normalizeScene(raw, assets), assets };
}

// ---- Templates -------------------------------------------------------------------
function text(role, props) {
  return { id: newId(), type: 'text', role, name: role ? role[0].toUpperCase() + role.slice(1) : tx`Text`, fillRole: 'ink', fontWeight: 400, lineHeight: 1.2, font: 'sans', align: 'left', ...props };
}
function shape(type, props) {
  return { id: newId(), type, name: type === 'ellipse' ? 'Circle' : type === 'line' ? tx`Line` : 'Shape', fillRole: 'accent', ...props };
}

export const TEMPLATES = {
  poster: {
    label: tx`Event poster`, size: 'portrait',
    build: (W, H) => [
      shape('ellipse', { x: W * 0.52, y: -H * 0.08, w: W * 0.62, h: W * 0.62, name: 'Sun' }),
      shape('rect', { x: W * 0.08, y: H * 0.08, w: W * 0.16, h: 14, radius: 7, name: 'Accent bar' }),
      text('headline', { x: W * 0.08, y: H * 0.34, w: W * 0.84, text: tx`Big summer market`, fontSize: W * 0.12, fontWeight: 800, lineHeight: 1.02, letterSpacing: -2 }),
      text('subhead', { x: W * 0.08, y: H * 0.62, w: W * 0.78, text: tx`Local food, music and makers all afternoon`, fontSize: W * 0.042, fontWeight: 500, lineHeight: 1.25 }),
      text('body', { x: W * 0.08, y: H * 0.74, w: W * 0.6, text: tx`Saturday 14 June · 12–6 pm\nRiverside Park`, fontSize: W * 0.032, lineHeight: 1.45 }),
      shape('rect', { x: W * 0.08, y: H * 0.86, w: W * 0.34, h: H * 0.065, radius: H * 0.0325, name: tx`Button` }),
      text('cta', { x: W * 0.08, y: H * 0.86 + H * 0.0325 - W * 0.018, w: W * 0.34, text: tx`Free entry`, fontSize: W * 0.03, fontWeight: 700, align: 'center', fillRole: 'bg' }),
      text('footer', { x: W * 0.5, y: H * 0.875, w: W * 0.42, text: 'riverside.example', fontSize: W * 0.024, align: 'right', font: 'mono' }),
    ],
  },
  post: {
    label: tx`Social post`, size: 'post',
    build: (W, H) => [
      shape('rect', { x: W * 0.06, y: H * 0.06, w: W * 0.88, h: H * 0.88, radius: W * 0.05, fillRole: 'soft', name: 'Card' }),
      shape('ellipse', { x: W * 0.12, y: H * 0.13, w: W * 0.09, h: W * 0.09, name: 'Dot' }),
      text('headline', { x: W * 0.12, y: H * 0.3, w: W * 0.76, text: tx`We just launched something new`, fontSize: W * 0.085, fontWeight: 800, lineHeight: 1.05, letterSpacing: -1.5 }),
      text('body', { x: W * 0.12, y: H * 0.62, w: W * 0.7, text: tx`A faster way to plan your week, made by a tiny team that loves calm software.`, fontSize: W * 0.036, lineHeight: 1.4 }),
      text('footer', { x: W * 0.12, y: H * 0.84, w: W * 0.76, text: '@yourname', fontSize: W * 0.03, font: 'mono', fillRole: 'accent', fontWeight: 600 }),
    ],
  },
  slide: {
    label: tx`Title slide`, size: 'slide',
    build: (W, H) => [
      shape('rect', { x: 0, y: 0, w: W * 0.035, h: H, name: 'Edge' }),
      text('subhead', { x: W * 0.1, y: H * 0.22, w: W * 0.7, text: tx`Quarterly review`, fontSize: H * 0.045, fontWeight: 600, upper: true, letterSpacing: 4, fillRole: 'accent' }),
      text('headline', { x: W * 0.1, y: H * 0.32, w: W * 0.72, text: tx`What we shipped and what comes next`, fontSize: H * 0.1, fontWeight: 800, lineHeight: 1.06, letterSpacing: -2 }),
      text('body', { x: W * 0.1, y: H * 0.66, w: W * 0.55, text: tx`Three wins, two lessons and one plan for the next quarter.`, fontSize: H * 0.04, lineHeight: 1.4 }),
      shape('line', { x: W * 0.1, y: H * 0.86, w: W * 0.8, h: 4, strokeRole: 'soft', strokeWidth: 3, name: 'Rule' }),
      text('footer', { x: W * 0.1, y: H * 0.89, w: W * 0.8, text: tx`Team name · December 2026`, fontSize: H * 0.026, font: 'mono' }),
    ],
  },
  blank: { label: tx`Blank`, size: 'post', build: () => [] },
};

export function templateScene(id, paletteIndex = 0, sizeId) {
  const template = TEMPLATES[id] || TEMPLATES.blank;
  const size = SIZES.find(s => s.id === (sizeId || template.size)) || SIZES[0];
  const palette = PALETTES[paletteIndex % PALETTES.length];
  const scene = normalizeScene({ width: size.width, height: size.height, palette, backgroundRole: 'bg', elements: template.build(size.width, size.height) });
  applyPalette(scene, palette);
  for (const e of scene.elements) {
    for (const k of ['x', 'y', 'w', 'h', 'radius']) e[k] = Math.round(e[k]);
    if (e.type === 'text') { e.fontSize = Math.round(e.fontSize); e.h = textHeight(e); }
  }
  return scene;
}

export function blankDesign() {
  const scene = normalizeScene({ width: 1080, height: 1350, palette: PALETTES[0], backgroundRole: 'bg', elements: [] });
  return new TextEncoder().encode(sceneSvg(scene, {}));
}

// ---- Asking the local model for text ------------------------------------------------
export function slotMessages(scene, brief) {
  const roles = [...new Set(scene.elements.filter(e => e.type === 'text' && e.role).map(e => e.role))];
  const lines = roles.map(r => `${ROLES[r].label}: ${ROLES[r].hint}, at most ${ROLES[r].words} words`);
  return {
    roles,
    messages: [
      { role: 'system', content: 'You write the text for a graphic design from a brief. Reply with exactly one line per label, in this format, and nothing else:\n' + roles.map(r => `${ROLES[r].label}: ...`).join('\n') },
      { role: 'user', content: `Brief: ${brief}\n\nWrite:\n${lines.join('\n')}\n\nRules: use only facts from the brief. Never invent dates, days, times, places, prices, numbers or websites; leave them out if the brief has none. Write in the same language as the brief.` },
    ],
  };
}

export function parseSlots(reply, roles) {
  const out = {};
  const byLabel = Object.fromEntries(roles.map(r => [ROLES[r].label, r]));
  for (const raw of reply.split('\n')) {
    const m = /^\W*([A-Z]+)\W*[:：]\s*(.+)$/i.exec(raw.trim());
    const role = m && byLabel[m[1].toUpperCase()];
    if (!role || out[role]) continue;
    let value = m[2].trim().replace(/^[\s"“'*_]+|[\s"”'*_]+$/g, '').trim();
    const words = value.split(/\s+/);
    if (words.length > ROLES[role].words * 1.6) value = words.slice(0, Math.ceil(ROLES[role].words * 1.3)).join(' ');
    // Small models sometimes describe a gap instead of leaving it out.
    if (/\b(not (provided|specified|given|mentioned)|no (details|information)|n\/a|unknown)\b/i.test(value)) continue;
    if (value) out[role] = value;
  }
  return out;
}

export function designText(scene) {
  return [...scene.elements].filter(e => e.type === 'text' && e.text.trim())
    .sort((a, b) => a.y - b.y || a.x - b.x)
    .map(e => (e.role ? ROLES[e.role].label.toLowerCase() + ': ' : '') + e.text.replace(/\n/g, ' / '))
    .join('\n') || '(No text in this design.)';
}

// DOCX in Work: paragraphs with plain runs are editable; everything else
// (tables, images, fields, links, tracked changes, content controls) is shown
// and written back byte-for-byte as it was. A paragraph you don't touch is
// never rewritten. Text is rendered with textContent only.
import { tx } from '../app/i18n.js';
import { readZip, writeZip } from '/work/zip.js';

export const MAX_DOCX_BYTES = 20 * 1024 * 1024;
export const DOCX_MIME = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
const REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const PKG_REL = 'http://schemas.openxmlformats.org/package/2006/relationships';
const XML_NS = 'http://www.w3.org/XML/1998/namespace';
const STYLE_NAMES = { title: 'title', h1: 'heading 1', h2: 'heading 2', h3: 'heading 3' };
const STYLE_LABELS = { '': tx`Normal text`, title: tx`Title`, h1: tx`Heading 1`, h2: tx`Heading 2`, h3: tx`Heading 3` };
const PARA_PARTS = new Set(['pPr', 'r', 'proofErr', 'bookmarkStart', 'bookmarkEnd', 'permStart', 'permEnd']);
const RUN_PARTS = new Set(['rPr', 't', 'tab', 'br', 'lastRenderedPageBreak', 'noBreakHyphen', 'softHyphen']);
const FORMAT = ['b', 'bCs', 'i', 'iCs', 'u'];
const MAX_BLOCKS = 20000;

const decoder = new TextDecoder();
const kids = (node, name) => [...node.children].filter(c => c.namespaceURI === W && (!name || c.localName === name));
const kid = (node, name) => kids(node, name)[0] || null;
const wattr = (node, name) => node?.getAttributeNS(W, name) ?? node?.getAttribute('w:' + name) ?? null;
const on = node => node && !['0', 'false', 'none'].includes(wattr(node, 'val') ?? 'true');

function parseXml(text, what) {
  const doc = new DOMParser().parseFromString(text, 'application/xml');
  if (doc.getElementsByTagName('parsererror').length) throw new Error(`This document's ${what} is not valid XML.`);
  return doc;
}
const serialize = doc => '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' +
  new XMLSerializer().serializeToString(doc.documentElement);

function relsPath(part) {
  const slash = part.lastIndexOf('/');
  return part.slice(0, slash + 1) + '_rels/' + part.slice(slash + 1) + '.rels';
}
function resolve(base, target) {
  if (target.startsWith('/')) return target.slice(1);
  const parts = base.split('/').slice(0, -1);
  for (const piece of target.split('/')) {
    if (piece === '..') parts.pop();
    else if (piece && piece !== '.') parts.push(piece);
  }
  return parts.join('/');
}

export async function openDocx(bytes) {
  if (bytes.length > MAX_DOCX_BYTES) throw new Error(tx`This preview supports documents up to 20 MB.`);
  const parts = await readZip(bytes);
  const text = name => parts.has(name) ? decoder.decode(parts.get(name)) : null;
  const root = text('_rels/.rels');
  if (!root || !text('[Content_Types].xml')) throw new Error(tx`This file is not a Word document.`);
  const officeRel = [...parseXml(root, 'package').getElementsByTagNameNS(PKG_REL, 'Relationship')]
    .find(r => r.getAttribute('Type')?.endsWith('/officeDocument'));
  const path = officeRel ? resolve('', officeRel.getAttribute('Target')) : 'word/document.xml';
  if (!parts.has(path)) throw new Error(tx`This file is not a Word document.`);
  const xml = parseXml(text(path), 'text');
  const body = xml.getElementsByTagNameNS(W, 'body')[0];
  if (!body) throw new Error(tx`This Word document has no body.`);
  const model = { parts, path, xml, body, dirty: false, draft: null, readOnlyReason: '' };
  model.rels = new Map();
  if (parts.has(relsPath(path))) {
    for (const r of parseXml(text(relsPath(path)), 'relationships').getElementsByTagNameNS(PKG_REL, 'Relationship')) {
      model.rels.set(r.getAttribute('Id'), { type: r.getAttribute('Type'), target: r.getAttribute('Target'), external: r.getAttribute('TargetMode') === 'External' });
    }
  }
  model.styles = readStyles(model);
  model.lists = readNumbering(model);
  model.blocks = kids(body).map(node => classify(node, model));
  if (model.blocks.length > MAX_BLOCKS) throw new Error(tx`This document is too long for Work.`);
  if (xml.getElementsByTagNameNS(W, 'documentProtection').length ||
    (parts.has('word/settings.xml') && /<w:documentProtection\b[^>]*w:enforcement="(1|true|on)"/.test(text('word/settings.xml')))) {
    model.readOnlyReason = tx`This document is protected. You can read it and ask about it, but Work will not save it.`;
  }
  return model;
}

function partFor(model, type) {
  for (const rel of model.rels.values()) if (rel.type.endsWith('/' + type) && !rel.external) return resolve(model.path, rel.target);
  return null;
}

function readStyles(model) {
  const path = partFor(model, 'styles');
  const byKind = {}, kindById = {}, numById = {}, basedOn = {};
  if (path && model.parts.has(path)) {
    const doc = parseXml(decoder.decode(model.parts.get(path)), 'styles');
    for (const style of doc.getElementsByTagNameNS(W, 'style')) {
      if (wattr(style, 'type') !== 'paragraph') continue;
      const name = (wattr(kid(style, 'name'), 'val') || '').toLowerCase();
      const id = wattr(style, 'styleId');
      const kind = Object.keys(STYLE_NAMES).find(k => STYLE_NAMES[k] === name);
      if (kind && id) { byKind[kind] ||= id; kindById[id] = kind; }
      // List styles (such as "List Bullet") carry their numbering in the style.
      const numId = wattr(kid(kid(kid(style, 'pPr') || style, 'numPr') || style, 'numId'), 'val');
      if (id && numId) numById[id] = numId;
      if (id) basedOn[id] = wattr(kid(style, 'basedOn'), 'val');
    }
    const listNum = id => { for (let n = 0; id && n < 10; n++, id = basedOn[id]) if (numById[id]) return numById[id]; return null; };
    return { path, doc, byKind, kindById, listNum };
  }
  return { path: null, doc: null, byKind, kindById, listNum: () => null };
}

function readNumbering(model) {
  const path = partFor(model, 'numbering');
  const kindByNum = {};
  let doc = null;
  if (path && model.parts.has(path)) {
    doc = parseXml(decoder.decode(model.parts.get(path)), 'numbering');
    const formats = {};
    for (const abs of doc.getElementsByTagNameNS(W, 'abstractNum')) {
      const lvl = kids(abs, 'lvl').find(l => wattr(l, 'ilvl') === '0');
      formats[wattr(abs, 'abstractNumId')] = wattr(kid(lvl || abs, 'numFmt'), 'val') === 'bullet' ? 'bullet' : 'number';
    }
    for (const num of doc.getElementsByTagNameNS(W, 'num')) {
      kindByNum[wattr(num, 'numId')] = formats[wattr(kid(num, 'abstractNumId'), 'val')] || 'bullet';
    }
  }
  return { path, doc, kindByNum };
}

function textOf(node) {
  let out = '';
  for (const n of node.getElementsByTagNameNS(W, '*')) {
    if (n.localName === 't' || n.localName === 'delText') out += n.textContent;
    else if (n.localName === 'tab') out += '\t';
    else if (n.localName === 'br' || n.localName === 'cr') out += '\n';
  }
  return out;
}

function classify(node, model) {
  const name = node.localName;
  if (node.namespaceURI !== W) return { type: 'opaque', node, text: '' };
  if (name === 'sectPr') return { type: 'section', node };
  if (name === 'tbl') return { type: 'table', node };
  if (name !== 'p') return { type: 'opaque', node, text: textOf(node).trim() };
  const pPr = kid(node, 'pPr');
  const styleId = wattr(kid(pPr || node, 'pStyle'), 'val');
  const ownNum = wattr(kid(kid(pPr || node, 'numPr') || node, 'numId'), 'val');
  const styleNum = !ownNum && styleId ? model.styles.listNum(styleId) : null;
  const numId = ownNum || styleNum;
  const block = {
    type: 'p', node, pPr, styleList: !!styleNum,
    style: (pPr && styleId && model.styles.kindById[styleId]) || '',
    list: numId && numId !== '0' ? model.lists.kindByNum[numId] || 'bullet' : '',
  };
  const plain = kids(node).every(c => PARA_PARTS.has(c.localName)) && !kid(pPr || node, 'sectPr') &&
    [...node.children].every(c => c.namespaceURI === W) &&
    kids(node, 'r').every(r => [...r.children].every(c => c.namespaceURI === W && RUN_PARTS.has(c.localName) &&
      !(c.localName === 'br' && ['page', 'column'].includes(wattr(c, 'type')))));
  block.locked = !plain;
  const first = kids(node, 'r')[0];
  block.baseRPr = first && kid(first, 'rPr');
  return block;
}

// ---- Rendering -----------------------------------------------------------

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== '' && v != null) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

function runFormat(r) {
  const rPr = kid(r, 'rPr');
  return { b: on(kid(rPr || r, 'b')), i: on(kid(rPr || r, 'i')), u: !!kid(rPr || r, 'u') && wattr(kid(rPr, 'u'), 'val') !== 'none' };
}

function renderRuns(block, target) {
  for (const r of kids(block.node, 'r')) {
    const f = runFormat(r);
    let holder = target;
    for (const [flag, tag] of [['b', 'strong'], ['i', 'em'], ['u', 'u']]) {
      if (f[flag]) { const wrap = el(tag); holder.append(wrap); holder = wrap; }
    }
    for (const c of r.children) {
      if (c.localName === 't') holder.append(c.textContent);
      else if (c.localName === 'tab') holder.append('\t');
      else if (c.localName === 'br') holder.append(el('br'));
      else if (c.localName === 'noBreakHyphen') holder.append('‑');
    }
  }
  if (!target.textContent) target.append(el('br'));
}

function mediaUrl(model, embed, urls) {
  const rel = model.rels.get(embed);
  if (!rel || rel.external) return null;
  const path = resolve(model.path, rel.target);
  const data = model.parts.get(path);
  const ext = path.split('.').pop().toLowerCase();
  const type = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp' }[ext];
  if (!data || !type || data.length > 8 * 1024 * 1024) return null;
  const url = URL.createObjectURL(new Blob([data], { type }));
  urls.push(url);
  return url;
}

function renderBlock(block, index, model, urls) {
  const base = { 'data-i': index };
  if (block.type === 'p' && !block.locked) {
    const p = el('p', { ...base, 'data-style': block.style, 'data-list': block.list });
    renderRuns(block, p);
    return p;
  }
  if (block.type === 'p') {
    const p = el('p', { ...base, class: 'doc-locked', contenteditable: 'false', 'data-style': block.style, 'data-list': block.list,
      title: tx`Work keeps this paragraph exactly as it is (it has links, fields, images or tracked changes).` });
    p.append(textOf(block.node) || '');
    for (const blip of block.node.getElementsByTagNameNS('http://schemas.openxmlformats.org/drawingml/2006/main', 'blip')) {
      const url = mediaUrl(model, blip.getAttributeNS(REL, 'embed'), urls);
      if (url) p.append(el('img', { src: url, alt: tx`Image in the document` }));
    }
    if (!p.textContent && !p.querySelector('img')) p.append(el('span', { class: 'doc-placeholder' }, tx`Object Work keeps as is`));
    return p;
  }
  if (block.type === 'table') {
    const wrap = el('div', { ...base, class: 'doc-table', contenteditable: 'false', title: tx`Tables are kept exactly as they are.` });
    const table = el('table');
    for (const tr of kids(block.node, 'tr').slice(0, 300)) {
      const row = el('tr');
      for (const tc of kids(tr, 'tc').slice(0, 40)) row.append(el('td', {}, textOf(tc).trim()));
      table.append(row);
    }
    wrap.append(table);
    return wrap;
  }
  if (block.type === 'section') return null;
  return el('div', { ...base, class: block.text ? 'doc-opaque' : 'doc-hidden', contenteditable: 'false' }, block.text || '');
}

export function documentText(model, host) {
  const lines = [];
  const from = host ? [...host.children] : model.blocks.map((b, i) => ({ block: b, i }));
  for (const item of from) {
    if (host) {
      if (item.classList.contains('doc-ghost')) continue;
      const style = item.dataset.style, list = item.dataset.list;
      const text = item.classList.contains('doc-table') ? [...item.querySelectorAll('tr')].map(tr => [...tr.children].map(td => td.textContent).join('\t')).join('\n') : visibleText(item);
      lines.push((style === 'title' ? '# ' : style === 'h1' ? '# ' : style === 'h2' ? '## ' : style === 'h3' ? '### ' : list ? '- ' : '') + text);
    } else {
      const b = item.block;
      if (b.type === 'section') continue;
      const text = b.type === 'table' ? kids(b.node, 'tr').map(tr => kids(tr, 'tc').map(tc => textOf(tc).trim()).join('\t')).join('\n') : textOf(b.node);
      lines.push((b.style && b.style !== '' ? '#'.repeat(b.style === 'h2' ? 2 : b.style === 'h3' ? 3 : 1) + ' ' : b.list ? '- ' : '') + text);
    }
  }
  return lines.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

function visibleText(node) {
  let out = '';
  for (const child of node.childNodes) {
    if (child.nodeType === 3) out += child.data;
    else if (child.nodeType === 1 && !child.classList.contains('doc-ghost')) out += child.nodeName === 'BR' ? '\n' : visibleText(child);
  }
  return out.replace(/ /g, ' ');
}

// ---- Writing -------------------------------------------------------------

function wEl(doc, name, attrs = {}) {
  const node = doc.createElementNS(W, 'w:' + name);
  for (const [k, v] of Object.entries(attrs)) node.setAttributeNS(W, 'w:' + k, v);
  return node;
}

function segments(node, format = { b: false, i: false, u: false }, out = []) {
  for (const child of node.childNodes) {
    if (child.nodeType === 3) {
      if (child.data) out.push({ ...format, text: child.data.replace(/ /g, ' ') });
    } else if (child.nodeType === 1) {
      if (child.classList?.contains('doc-ghost')) continue;
      const tag = child.nodeName;
      if (tag === 'BR') { out.push({ ...format, br: true }); continue; }
      const weight = child.style?.fontWeight;
      const next = {
        b: format.b || tag === 'B' || tag === 'STRONG' || weight === 'bold' || Number(weight) >= 600,
        i: format.i || tag === 'I' || tag === 'EM' || child.style?.fontStyle === 'italic',
        u: format.u || tag === 'U' || /underline/.test(child.style?.textDecoration || ''),
      };
      segments(child, next, out);
    }
  }
  return out;
}

// Word rejects properties out of schema order, so insert by position.
const RPR_ORDER = ['rStyle', 'rFonts', 'b', 'bCs', 'i', 'iCs', 'caps', 'smallCaps', 'strike', 'dstrike', 'outline', 'shadow',
  'emboss', 'imprint', 'noProof', 'snapToGrid', 'vanish', 'webHidden', 'color', 'spacing', 'w', 'kern', 'position', 'sz',
  'szCs', 'highlight', 'u', 'effect', 'bdr', 'shd', 'fitText', 'vertAlign', 'rtl', 'cs', 'em', 'lang', 'eastAsianLayout', 'specVanish', 'oMath'];
const PPR_ORDER = ['pStyle', 'keepNext', 'keepLines', 'pageBreakBefore', 'framePr', 'widowControl', 'numPr', 'suppressLineNumbers',
  'pBdr', 'shd', 'tabs', 'suppressAutoHyphens', 'kinsoku', 'wordWrap', 'overflowPunct', 'topLinePunct', 'autoSpaceDE', 'autoSpaceDN',
  'bidi', 'adjustRightInd', 'snapToGrid', 'spacing', 'ind', 'contextualSpacing', 'mirrorIndents', 'suppressOverlap', 'jc',
  'textDirection', 'textAlignment', 'textboxTightWrap', 'outlineLvl', 'divId', 'cnfStyle', 'rPr', 'sectPr', 'pPrChange'];
function ordered(parent, node, order) {
  const rank = n => { const at = n.namespaceURI === W ? order.indexOf(n.localName) : -1; return at < 0 ? Infinity : at; };
  const mine = rank(node);
  parent.insertBefore(node, [...parent.children].find(c => rank(c) > mine) || null);
}

function buildRuns(doc, segs, baseRPr) {
  // A trailing <br> is only the caret placeholder of an empty paragraph.
  while (segs.length && segs.at(-1).br) segs.pop();
  const merged = [];
  for (const s of segs) {
    const last = merged.at(-1);
    if (last && !s.br && !last.br && last.b === s.b && last.i === s.i && last.u === s.u) last.text += s.text;
    else merged.push({ ...s });
  }
  return merged.map(s => {
    const r = wEl(doc, 'r');
    const rPr = baseRPr ? baseRPr.cloneNode(true) : wEl(doc, 'rPr');
    for (const c of [...rPr.children]) if (FORMAT.includes(c.localName)) c.remove();
    if (s.b) ordered(rPr, wEl(doc, 'b'), RPR_ORDER);
    if (s.i) ordered(rPr, wEl(doc, 'i'), RPR_ORDER);
    if (s.u) ordered(rPr, wEl(doc, 'u', { val: 'single' }), RPR_ORDER);
    if (rPr.children.length) r.append(rPr);
    if (s.br) { r.append(wEl(doc, 'br')); return r; }
    s.text.split('\t').forEach((piece, n) => {
      if (n) r.append(wEl(doc, 'tab'));
      if (!piece) return;
      const t = wEl(doc, 't');
      t.setAttributeNS(XML_NS, 'xml:space', 'preserve');
      t.textContent = piece;
      r.append(t);
    });
    return r;
  });
}

function ensureStyle(model, kind) {
  if (model.styles.byKind[kind]) return model.styles.byKind[kind];
  const styles = model.styles;
  if (!styles.doc) return null;
  const id = { title: 'Title', h1: 'Heading1', h2: 'Heading2', h3: 'Heading3' }[kind];
  const size = { title: 56, h1: 36, h2: 30, h3: 26 }[kind];
  const style = wEl(styles.doc, 'style', { type: 'paragraph', styleId: id });
  style.append(wEl(styles.doc, 'name', { val: STYLE_NAMES[kind] }), wEl(styles.doc, 'basedOn', { val: 'Normal' }),
    wEl(styles.doc, 'next', { val: 'Normal' }), wEl(styles.doc, 'qFormat'));
  const pPr = wEl(styles.doc, 'pPr');
  pPr.append(wEl(styles.doc, 'keepNext'), wEl(styles.doc, 'spacing', { before: kind === 'title' ? '0' : '240', after: '120' }));
  if (kind !== 'title') pPr.append(wEl(styles.doc, 'outlineLvl', { val: String(Number(kind[1]) - 1) }));
  const rPr = wEl(styles.doc, 'rPr');
  rPr.append(wEl(styles.doc, 'b'), wEl(styles.doc, 'sz', { val: String(size) }), wEl(styles.doc, 'szCs', { val: String(size) }));
  style.append(pPr, rPr);
  styles.doc.documentElement.append(style);
  styles.byKind[kind] = id;
  styles.kindById[id] = kind;
  styles.changed = true;
  return id;
}

function ensureList(model, kind) {
  const lists = model.lists;
  const found = Object.entries(lists.kindByNum).find(([, k]) => k === kind);
  if (found) return found[0];
  if (!lists.doc) {
    lists.path = resolve(model.path, 'numbering.xml');
    lists.doc = parseXml(`<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:numbering xmlns:w="${W}"/>`, 'numbering');
    lists.created = true;
  }
  const doc = lists.doc, rootEl = doc.documentElement;
  const ids = attr => [...doc.getElementsByTagNameNS(W, attr === 'abstractNumId' ? 'abstractNum' : 'num')].map(n => Number(wattr(n, attr)) || 0);
  const absId = String(Math.max(0, ...ids('abstractNumId')) + 1), numId = String(Math.max(0, ...ids('numId')) + 1);
  const abs = wEl(doc, 'abstractNum', { abstractNumId: absId });
  abs.append(wEl(doc, 'multiLevelType', { val: 'hybridMultilevel' }));
  for (let level = 0; level < 3; level++) {
    const lvl = wEl(doc, 'lvl', { ilvl: String(level) });
    lvl.append(wEl(doc, 'start', { val: '1' }), wEl(doc, 'numFmt', { val: kind === 'bullet' ? 'bullet' : ['decimal', 'lowerLetter', 'lowerRoman'][level] }),
      wEl(doc, 'lvlText', { val: kind === 'bullet' ? ['•', '◦', '▪'][level] : `%${level + 1}.` }), wEl(doc, 'lvlJc', { val: 'left' }));
    const pPr = wEl(doc, 'pPr');
    pPr.append(wEl(doc, 'ind', { left: String(720 * (level + 1)), hanging: '360' }));
    lvl.append(pPr);
    abs.append(lvl);
  }
  const firstNum = kid(rootEl, 'num');
  rootEl.insertBefore(abs, firstNum);
  const num = wEl(doc, 'num', { numId });
  num.append(wEl(doc, 'abstractNumId', { val: absId }));
  rootEl.append(num);
  lists.kindByNum[numId] = kind;
  lists.changed = true;
  return numId;
}

function paragraphProps(model, source, style, list) {
  const doc = model.xml;
  const pPr = source?.pPr ? source.pPr.cloneNode(true) : wEl(doc, 'pPr');
  if (style !== (source?.style || '')) {
    for (const c of kids(pPr, 'pStyle')) c.remove();
    const id = style && ensureStyle(model, style);
    if (id) ordered(pPr, wEl(doc, 'pStyle', { val: id }), PPR_ORDER);
  }
  if (list !== (source?.list || '')) {
    for (const c of kids(pPr, 'numPr')) c.remove();
    // A list that came from the paragraph style ends by leaving that style.
    if (source?.styleList) for (const c of kids(pPr, 'pStyle')) c.remove();
    if (list) {
      const numPr = wEl(doc, 'numPr');
      numPr.append(wEl(doc, 'ilvl', { val: '0' }), wEl(doc, 'numId', { val: ensureList(model, list) }));
      ordered(pPr, numPr, PPR_ORDER);
    }
  }
  return pPr.children.length ? pPr : null;
}

function addPart(model, path, type, contentType) {
  const relPath = relsPath(model.path);
  const rels = model.parts.has(relPath)
    ? parseXml(decoder.decode(model.parts.get(relPath)), 'relationships')
    : parseXml(`<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="${PKG_REL}"/>`, 'relationships');
  const used = new Set([...rels.getElementsByTagNameNS(PKG_REL, 'Relationship')].map(r => r.getAttribute('Id')));
  let n = 1;
  while (used.has('rIdWork' + n)) n++;
  const rel = rels.createElementNS(PKG_REL, 'Relationship');
  rel.setAttribute('Id', 'rIdWork' + n);
  rel.setAttribute('Type', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/' + type);
  rel.setAttribute('Target', path.slice(model.path.lastIndexOf('/') + 1));
  rels.documentElement.append(rel);
  model.parts.set(relPath, new TextEncoder().encode(serialize(rels)));
  model.rels.set('rIdWork' + n, { type: rel.getAttribute('Type'), target: rel.getAttribute('Target'), external: false });
  const types = parseXml(decoder.decode(model.parts.get('[Content_Types].xml')), 'content types');
  const ns = types.documentElement.namespaceURI;
  const override = types.createElementNS(ns, 'Override');
  override.setAttribute('PartName', '/' + path);
  override.setAttribute('ContentType', contentType);
  types.documentElement.append(override);
  model.parts.set('[Content_Types].xml', new TextEncoder().encode(serialize(types)));
}

// Build document.xml from the editor DOM. Untouched paragraphs, tables and
// objects reuse their original XML nodes.
export function serializeDocx(model, host, snapshots) {
  const doc = model.xml;
  const body = model.body;
  const out = [];
  const seen = new Set();
  const elements = [...host.childNodes];
  for (const node of elements) {
    if (node.nodeType === 3) {
      if (!node.data.trim()) continue;
      const p = wEl(doc, 'p');
      for (const r of buildRuns(doc, [{ b: false, i: false, u: false, text: node.data }], null)) p.append(r);
      out.push(p);
      continue;
    }
    if (node.nodeType !== 1 || node.classList.contains('doc-ghost')) continue;
    const index = node.dataset.i === undefined ? -1 : Number(node.dataset.i);
    const block = model.blocks[index];
    const first = block && !seen.has(index);
    if (block) seen.add(index);
    if (block && block.type !== 'p') { if (first) out.push(block.node); continue; }
    if (block?.locked) { if (first) out.push(block.node); continue; }
    if (first && snapshots.get(index) === node.outerHTML) { out.push(block.node); continue; }
    const style = node.dataset.style || (/^H[1-3]$/.test(node.nodeName) ? 'h' + node.nodeName[1] : '');
    const list = node.dataset.list || '';
    const p = wEl(doc, 'p');
    const pPr = paragraphProps(model, block, style, list);
    if (pPr) p.append(pPr);
    for (const r of buildRuns(doc, segments(node), block?.baseRPr)) p.append(r);
    out.push(p);
  }
  const section = model.blocks.find(b => b.type === 'section');
  body.replaceChildren(...out, ...(section ? [section.node] : []));
  if (model.styles.changed) {
    model.parts.set(model.styles.path, new TextEncoder().encode(serialize(model.styles.doc)));
    model.styles.changed = false;
  }
  if (model.lists.changed) {
    if (model.lists.created) {
      addPart(model, model.lists.path, 'numbering', 'application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml');
      model.lists.created = false;
    }
    model.parts.set(model.lists.path, new TextEncoder().encode(serialize(model.lists.doc)));
    model.lists.changed = false;
  }
  model.parts.set(model.path, new TextEncoder().encode(serialize(doc)));
  return writeZip(model.parts);
}

// ---- A new, empty document --------------------------------------------------

export function blankDocx() {
  const ns = `xmlns:w="${W}" xmlns:r="${REL}"`;
  const style = (id, name, size, extra = '') => `<w:style w:type="paragraph" w:styleId="${id}"><w:name w:val="${name}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="${id === 'Title' ? 0 : 240}" w:after="120"/>${extra}</w:pPr><w:rPr><w:b/><w:sz w:val="${size}"/><w:szCs w:val="${size}"/></w:rPr></w:style>`;
  const level = (kind, n) => `<w:lvl w:ilvl="${n}"><w:start w:val="1"/><w:numFmt w:val="${kind === 'bullet' ? 'bullet' : ['decimal', 'lowerLetter', 'lowerRoman'][n]}"/><w:lvlText w:val="${kind === 'bullet' ? ['•', '◦', '▪'][n] : `%${n + 1}.`}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${720 * (n + 1)}" w:hanging="360"/></w:pPr></w:lvl>`;
  const head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';
  return writeZip([
    ['[Content_Types].xml', head + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>'],
    ['_rels/.rels', head + `<Relationships xmlns="${PKG_REL}"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>`],
    ['word/_rels/document.xml.rels', head + `<Relationships xmlns="${PKG_REL}"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>`],
    ['word/document.xml', head + `<w:document ${ns}><w:body><w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr></w:p><w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr></w:body></w:document>`],
    ['word/styles.xml', head + `<w:styles ${ns}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>${style('Title', 'Title', 56)}${style('Heading1', 'heading 1', 36, '<w:outlineLvl w:val="0"/>')}${style('Heading2', 'heading 2', 30, '<w:outlineLvl w:val="1"/>')}${style('Heading3', 'heading 3', 26, '<w:outlineLvl w:val="2"/>')}</w:styles>`],
    ['word/numbering.xml', head + `<w:numbering ${ns}><w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="hybridMultilevel"/>${[0, 1, 2].map(n => level('bullet', n)).join('')}</w:abstractNum><w:abstractNum w:abstractNumId="2"><w:multiLevelType w:val="hybridMultilevel"/>${[0, 1, 2].map(n => level('number', n)).join('')}</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="2"/></w:num></w:numbering>`],
  ]);
}

export { STYLE_LABELS, renderBlock, visibleText };

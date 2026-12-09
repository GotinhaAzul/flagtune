// XLSX uses the packaged, offline ExcelJS browser build. Formula text is never
// executed; formula.js parses and evaluates it within fixed bounds.
import {
  MAX_COLS, MAX_ROWS, FUNCTIONS, address, bounds, calculator, colLabel, existingCell, inside, isFormula, label,
  extractFormula, parseFormula, points, shownFormula, storedFormula,
} from '/work/formula.js';
import { QUICK, cleanReply } from '/work/assist.js';
export const MAX_XLSX_BYTES = 12 * 1024 * 1024;
const MAX_XML_BYTES = 40 * 1024 * 1024;
const MAX_CELLS = 60000;
const MAX_SHEETS = 24;
const VIEW_ROWS = 28;
const VIEW_COLS = 12;
const MAX_CELL_TEXT = 4096;
const TOO_LARGE = 'This workbook is too large for Work (2,000 rows, 128 columns, 24 sheets or 60,000 populated cells).';
const SIMPLE_PART = /^(?:\[Content_Types\]\.xml|_rels\/\.rels|docProps\/(?:app|core)\.xml|xl\/(?:workbook|sharedStrings|styles)\.xml|xl\/_rels\/workbook\.xml\.rels|xl\/theme\/theme\d+\.xml|xl\/worksheets\/sheet\d+\.xml)$/i;
const WORKSHEET = /(?:^|\/)worksheets\/[^/]+\.xml$/i;

const zipError = () => new Error('This file is not a supported XLSX workbook.');

async function readZipPart(bytes, entry) {
  if (entry.method === 0) {
    if (bytes.length !== entry.size) throw zipError();
    return bytes;
  }
  const out = new Uint8Array(entry.size);
  let position = 0;
  function collect(value) {
    if (value.length + position > out.length) throw zipError();
    out.set(value, position);
    position += value.length;
  }
  let reader;
  try {
    reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw')).getReader();
  } catch {
    // The pinned offline fallback also bounds output as it is produced.
    if (!globalThis.pako?.Inflate) throw new Error('This WebView cannot safely open compressed XLSX workbooks.');
    const inflater = new globalThis.pako.Inflate({raw:true,chunkSize:16384});
    inflater.onData = collect;
    if (!inflater.push(bytes,true) || !inflater.ended || inflater.err || position !== entry.size) throw zipError();
    return out;
  }
  try {
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      collect(value);
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  } finally {
    reader.releaseLock();
  }
  if (position !== entry.size) throw zipError();
  return out;
}

// Validate individual streams, not just the ZIP directory's claimed sizes,
// before the same bounded bytes reach the XLSX parser.
async function inspectXlsx(bytes) {
  const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = p => d.getUint16(p, true);
  const u32 = p => d.getUint32(p, true);
  let end = bytes.length - 22;
  for (; end >= Math.max(0, bytes.length - 65557); end--) {
    if (u32(end) === 0x06054b50 && end + 22 + u16(end + 20) === bytes.length) break;
  }
  if (end < 0 || end < bytes.length - 65557 || u16(end + 4) || u16(end + 6) || u16(end + 8) !== u16(end + 10)) throw zipError();
  let offset = u32(end + 16), total = 0, cells = 0, sheets = 0;
  const central = offset, count = u16(end + 10);
  if (!count || count > 350 || offset + u32(end + 12) !== end) throw zipError();
  function inspectExtras(start, length) {
    const limit = start + length;
    for (let p = start; p < limit;) {
      if (p + 4 > limit || [0x0001, 0x7075].includes(u16(p))) throw zipError();
      p += 4 + u16(p + 2);
      if (p > limit) throw zipError();
    }
  }
  const td = new TextDecoder('utf-8', {fatal: true});
  const names = new Set(), intervals = [];
  let readOnlyReason = '';
  const protect = () => {
    readOnlyReason ||= 'This workbook contains features Work cannot safely save. You can view it or download the original.';
  };
  for (let i = 0; i < count; i++) {
    if (offset + 46 > end || u32(offset) !== 0x02014b50) throw zipError();
    const flags = u16(offset + 8), method = u16(offset + 10), compressed = u32(offset + 20), size = u32(offset + 24);
    const nameSize = u16(offset + 28), local = u32(offset + 42);
    const n = offset + 46, centralExtra = u16(offset + 30);
    offset = n + nameSize + centralExtra + u16(offset + 32);
    if (offset > end || flags & ~0x080e || ![0, 8].includes(method) || (total += size) > MAX_XML_BYTES) throw zipError();
    inspectExtras(n + nameSize, centralExtra);
    const name = td.decode(bytes.subarray(n, n + nameSize));
    if (!/^[\x20-\x7e]+$/.test(name) || /[\\:\x00]/.test(name) || name.startsWith('/') ||
      name.split('/').some(p => p === '..' || p === '.') || names.has(name.toLowerCase())) throw zipError();
    names.add(name.toLowerCase());
    if (local + 30 > central || u32(local) !== 0x04034b50 || u16(local + 6) !== flags ||
      u16(local + 8) !== method || u16(local + 26) !== nameSize) throw zipError();
    if (!(flags & 8) && (u32(local + 18) !== compressed || u32(local + 22) !== size)) throw zipError();
    const start = local + 30 + nameSize + u16(local + 28);
    if (start + compressed > central || td.decode(bytes.subarray(local + 30, local + 30 + nameSize)) !== name) throw zipError();
    inspectExtras(local + 30 + nameSize, u16(local + 28));
    intervals.push([local, start + compressed]);
    const data = await readZipPart(bytes.subarray(start, start + compressed), {method, size});
    if (name.endsWith('/')) continue;
    if (!SIMPLE_PART.test(name)) protect();
    if (!/\.(?:xml|rels)$/i.test(name)) continue;
    const xml = td.decode(data);
    if (/<!\s*(?:doctype|entity)/i.test(xml) || xml.includes('\u0000')) throw zipError();
    // Excel and ExcelJS both emit these inert default style names on plain workbooks.
    const features = name.toLowerCase() === 'xl/styles.xml' ? xml.replace(
      /<extLst>\s*<ext uri="\{EB79DEF2-80B8-43e5-95BD-54CBDDF9020C\}" xmlns:x14="http:\/\/schemas\.microsoft\.com\/office\/spreadsheetml\/2009\/9\/main">\s*<x14:slicerStyles defaultSlicerStyle="SlicerStyleLight1"\s*\/>\s*<\/ext>\s*<ext uri="\{9260A510-F301-46a8-8635-F512D64BE5F5\}" xmlns:x15="http:\/\/schemas\.microsoft\.com\/office\/spreadsheetml\/2010\/11\/main">\s*<x15:timelineStyles defaultTimelineStyle="TimeSlicerStyleLight1"\s*\/>\s*<\/ext>\s*<\/extLst>/gi, '') : xml;
    // OpenPyXL emits empty protection/defined-name elements for ordinary workbooks.
    // Only remove structurally empty, attribute-free markers from the guard.
    const meaningful = features.replace(/<(?:definedNames|workbookProtection)\s*\/>/g, '');
    if (/<(?:[\w.-]+:)?(?:extLst|definedNames|workbookProtection|sheetProtection|protectedRanges|conditionalFormatting|dataValidations|filterColumn|customSheetViews|customWorkbookViews|scenarios|cellWatches|controls|oleObjects|picture|drawing|pivotTableParts|tableParts|headerFooter|phoneticPr|rPh|AlternateContent|externalReferences)\b/i.test(meaningful) ||
      /TargetMode\s*=\s*['"]External['"]/i.test(xml)) protect();
    if (!WORKSHEET.test(name)) continue;
    if (++sheets > MAX_SHEETS) throw new Error(TOO_LARGE);
    let rowTags = 0, merges = 0, mergedCells = 0;
    for (const match of xml.matchAll(/<(?:[\w.-]+:)?(c|row|col|dimension|mergeCell)\b[^>]*>/gi)) {
      const [element, kind] = match;
      if (kind === 'c' && ++cells > MAX_CELLS) throw new Error(TOO_LARGE);
      if (kind === 'row' && ++rowTags > MAX_ROWS) throw new Error(TOO_LARGE);
      const ref = /\s(?:r|ref)\s*=\s*['"]([^'"]+)['"]/i.exec(element)?.[1];
      if (ref && kind === 'row' && (!/^\d+$/.test(ref) || Number(ref) > MAX_ROWS)) throw new Error(TOO_LARGE);
      if (ref && kind !== 'row' && !ref.split(':').every(p => inside(address(p)))) throw new Error(TOO_LARGE);
      if (kind === 'mergeCell') {
        const [a,b] = (ref || '').split(':').map(address);
        if (!a || !b) throw zipError();
        const {top,bottom,left,right} = bounds(a,b);
        if (++merges > 128 || (mergedCells += (bottom-top+1)*(right-left+1)) > MAX_CELLS) throw new Error(TOO_LARGE);
      }
      const col = /\s(?:max|min)\s*=\s*['"]([^'"]+)['"]/ig;
      for (const [, value] of element.matchAll(col)) {
        if (!/^\d+$/.test(value) || Number(value) > MAX_COLS) throw new Error(TOO_LARGE);
      }
    }
  }
  intervals.sort((a, b) => a[0] - b[0]);
  if (intervals.some((p, i) => i > 0 && intervals[i - 1][1] > p[0])) throw zipError();
  if (offset !== end || !names.has('[content_types].xml') || !names.has('xl/workbook.xml')) throw zipError();
  return readOnlyReason;
}

function display(value) {
  if (value == null) return '';
  if (value instanceof Date) return Number.isFinite(value.getTime()) ? value.toISOString() : '';
  if (typeof value === 'boolean') return String(value).toUpperCase();
  if (typeof value !== 'object') return String(value);
  if (value.richText) return value.richText.map(r => r.text).join('');
  return String(value.error || value.text || '');
}
function inputValue(value) {
  return isFormula(value) ? '=' + shownFormula(value.formula) : display(value);
}
function enteredValue(raw) {
  if (raw.length > MAX_CELL_TEXT) throw Error('Use 4,096 characters or fewer per cell.');
  if (!raw) return null;
  if (raw.startsWith("'")) return raw.slice(1);
  if (raw.startsWith('=')) {
    const formula = storedFormula(raw.slice(1).trim());
    parseFormula(formula);
    return {formula};
  }
  if (/^(?:true|false)$/i.test(raw)) return /^true$/i.test(raw);
  if (/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(raw) &&
      raw.replace(/^[-+]/, '').split(/[eE]/)[0].replace(/\D/g, '').length <= 15 && Number.isFinite(Number(raw))) return Number(raw);
  return raw;
}

export async function openSpreadsheet(bytes) {
  if (!globalThis.ExcelJS) throw Error('The offline workbook reader is not available.');
  const source = bytes instanceof Uint8Array ? bytes.slice() : new Uint8Array(bytes).slice();
  if (source.byteLength > MAX_XLSX_BYTES) throw Error('Choose an XLSX workbook up to 12 MB.');
  if (source.byteLength < 22) throw zipError();
  let readOnlyReason = await inspectXlsx(source);
  const workbook = new globalThis.ExcelJS.Workbook();
  await workbook.xlsx.load(source);
  if (!workbook.worksheets.some(sheet => sheet.state === 'visible')) throw Error('No visible worksheets.');
  let populated = 0;
  workbook.eachSheet(sheet => {
    if (sheet.rowCount > MAX_ROWS || sheet.columnCount > MAX_COLS) throw Error(TOO_LARGE);
    if (sheet.state !== 'visible' || sheet.hasMerges) readOnlyReason ||= 'Hidden sheets and merged ranges are read-only in Work so the original stays intact.';
    sheet.eachRow(row => row.eachCell(cell => {
      if (++populated > MAX_CELLS) throw Error(TOO_LARGE);
      const value = cell.value;
      if (value?.formula || value?.sharedFormula) {
        try {
          if (!value.formula || value.shareType || value.ref) throw Error();
          parseFormula(value.formula);
        } catch {
          readOnlyReason ||= 'This workbook contains formulas Work cannot safely recalculate. You can view it or download the original.';
        }
      }
    }));
  });
  return {workbook, readOnlyReason, originalBytes: source, populated, dirty: false};
}

export function spreadsheetContext(book, {sheet: selectedSheet, range} = {}) {
  let requested;
  if (range) {
    const refs = range.split(':');
    const a = address(refs[0]), b = refs.length === 2 ? address(refs[1]) : a;
    if (refs.length > 2 || !inside(a) || !inside(b)) return '';
    requested = bounds(a,b);
  }
  const output = [];
  let length = 0;
  for (const sheet of book.workbook.worksheets) {
    if (sheet.state !== 'visible' || (selectedSheet != null && sheet.name !== selectedSheet)) continue;
    const calc = calculator(sheet, !!book.readOnlyReason);
    const heading = 'Sheet: ' + JSON.stringify(sheet.name) + '\n';
    if (length + heading.length > 30000) break;
    output.push(heading);
    length += heading.length;
    for (let row = requested?.top ?? 1; row <= Math.min(requested?.bottom ?? MAX_ROWS, sheet.rowCount) && length < 30000; row++) {
      for (let col = requested?.left ?? 1; col <= Math.min(requested?.right ?? MAX_COLS, sheet.columnCount) && length < 30000; col++) {
        const p = {row, col}, value = existingCell(sheet, p)?.value;
        if (value == null) continue;
        const line = label(p) + ': ' + JSON.stringify(display(calc.cell(p)).slice(0, 2000)) + '\n';
        if (length + line.length > 30000) return output.join('') + '[Remaining cells omitted]';
        output.push(line);
        length += line.length;
      }
    }
  }
  return output.join('').trimEnd();
}

function selectionText(sheet, a, b, calc) {
  const range = bounds(a, b);
  const first = label({row: range.top, col: range.left}), last = label({row: range.bottom, col: range.right});
  const lines = [];
  let length = 0;
  for (const p of points(range)) {
    const value = display(calc.cell(p));
    if (value === '') continue;
    const line = label(p) + ': ' + JSON.stringify(value.slice(0, 1000)) + '\n';
    if (length + line.length > 10000) {
      lines.push('[Remaining cells omitted]');
      break;
    }
    lines.push(line);
    length += line.length;
  }
  return {sheet: sheet.name, range: first === last ? first : first + ':' + last, text: lines.join('').trimEnd()};
}

function element(tag, klass, text) {
  const el = document.createElement(tag);
  if (klass) el.className = klass;
  if (text) el.textContent = text;
  return el;
}
const clipboardField = value => /[\t\r\n"]/.test(value) ? '"' + value.replaceAll('"','""') + '"' : value;
function parseClipboard(data) {
  if (data.length > 512000) throw Error('Paste a smaller range.');
  const rows = [[]];
  let text = '', quoted = false, cells = 1;
  for (let i = 0; i < data.length; i++) {
    const ch = data[i];
    if (quoted) {
      if (ch === '"' && data[i + 1] === '"') text += data[++i];
      else if (ch === '"') quoted = false;
      else text += ch;
    } else if (ch === '"' && !text) quoted = true;
    else if (ch === '\t' || ch === '\r' || ch === '\n') {
      rows.at(-1).push(text);
      text = '';
      if (++cells > MAX_CELLS || rows.at(-1).length > MAX_COLS) throw Error('Paste a smaller range.');
      if (ch !== '\t') {
        if (ch === '\r' && data[i + 1] === '\n') i++;
        if (i + 1 === data.length) return rows;
        rows.push([]);
      }
    } else text += ch;
  }
  if (quoted) throw Error('The pasted text contains an unfinished quoted value.');
  rows.at(-1).push(text);
  return rows;
}

export function mountSpreadsheet(root, options) {
  const {book, beforeSave, onSave, onUndo, onSelection, editableOriginal, complete, fileName = 'workbook.xlsx'} = options;
  const writable = !book.readOnlyReason;
  const sheets = book.workbook.worksheets.filter(s => s.state === 'visible');
  const abort = new AbortController();
  const listens = (node, event, callback) => node.addEventListener(event, callback, {signal: abort.signal});
  let sheet = sheets[0], anchor, cursor, row0, col0, calc, selection, dragged = false;
  let busy = false, undoAvailable = !!options.canUndo, destroyed = false;
  const backups = book.editHistory ||= [];
  const wrap = element('div','work-sheet');
  const toolbar = element('div','work-sheet-toolbar');
  const status = element('div','work-sheet-status', book.readOnlyReason || (book.dirty ? 'Unsaved changes' : ''));
  status.setAttribute('role','status');
  const tabs = element('div','work-sheet-tabs');
  tabs.setAttribute('aria-label','Worksheets');
  const editBar = element('form','work-sheet-formula');
  const nameBox = element('input','work-sheet-address');
  nameBox.setAttribute('aria-label','Cell or range address');
  nameBox.autocomplete = 'off';
  nameBox.spellcheck = false;
  nameBox.maxLength = 25;
  const field = element('input','work-sheet-input');
  field.setAttribute('aria-label','Cell value or formula');
  field.placeholder = 'Value or formula';
  field.autocomplete = 'off';
  field.spellcheck = false;
  field.maxLength = MAX_CELL_TEXT;
  field.readOnly = !writable;
  const nav = element('div','work-sheet-nav');
  const grid = element('div','work-sheet-grid');
  grid.tabIndex = 0;
  grid.setAttribute('role','grid');
  grid.setAttribute('aria-label','Worksheet cells');
  const pageLabel = element('span','work-sheet-window');
  function button(parent, caption, action, ariaLabel) {
    const b = element('button','',caption);
    b.type = 'button';
    if (ariaLabel) b.setAttribute('aria-label',ariaLabel);
    listens(b,'click', () => Promise.resolve().then(action).catch(report));
    parent.append(b);
    return b;
  }
  function report(error) {
    if (!destroyed) status.textContent = error?.message || String(error);
  }
  function say(text = book.readOnlyReason) { status.textContent = text; }
  async function save(copy) {
    if (busy) return;
    busy = true;
    updateButtons();
    try {
      if (!copy) await beforeSave?.();
      let bytes = book.originalBytes;
      if (writable && (book.dirty || !bytes)) {
        for (const ws of book.workbook.worksheets) {
          const results = [];
          const compute = calculator(ws);
          ws.eachRow(row => row.eachCell(cell => {
            if (isFormula(cell.value)) results.push([cell, {...cell.value, result: compute.cell(address(cell.address))}]);
          }));
          if (compute.exhausted()) throw Error('The workbook has too many formula calculations to save safely.');
          for (const [cell, value] of results) cell.value = value;
        }
        book.workbook.calcProperties.fullCalcOnLoad = true;
        bytes = new Uint8Array(await book.workbook.xlsx.writeBuffer());
        if (bytes.length > MAX_XLSX_BYTES) throw Error('The edited workbook exceeds the 12 MB limit.');
        await inspectXlsx(bytes);
      }
      if (copy && onSave) {
        await onSave(bytes,{copy:true});
        say(writable ? 'Workbook downloaded.' : 'Original workbook downloaded without changes.');
      } else if (copy) {
        const url = URL.createObjectURL(new Blob([bytes], {type:'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'}));
        const a = element('a');
        a.href = url;
        a.download = fileName;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 30000);
        say(writable ? 'Workbook downloaded.' : 'Original workbook downloaded without changes.');
      } else {
        await onSave(bytes,{copy:false});
        book.dirty = false;
        book.originalBytes = bytes;
        backups.length = 0;
        say('Saved to the original workbook.');
      }
    } finally {
      busy = false;
      if (!destroyed) updateButtons();
    }
  }
  const saveButton = writable && editableOriginal && onSave && button(toolbar, 'Save', () => save(false));
  const downloadButton = button(toolbar, 'Download', () => save(true));
  const undoButton = writable && button(toolbar, 'Undo', async () => {
    if (busy) return;
    if (backups.length) {
      const frame = backups.pop();
      for (const [cell, value] of frame.cells || []) cell.value = value;
      for (const [cell, font] of frame.fonts || []) cell.font = font;
      book.dirty = frame.dirty;
      book.populated -= frame.delta;
      activate(frame.sheet, frame.anchor, frame.cursor);
      say('Edit undone.');
    } else if (undoAvailable) {
      busy = true;
      updateButtons();
      try { await onUndo?.(); }
      finally { busy = false; if (!destroyed) updateButtons(); }
    }
  });
  const clearButton = writable && button(toolbar, 'Clear', () => clearRange());
  const boldButton = writable && button(toolbar, 'Bold', () => toggleBold(), 'Bold selected cells');
  if (globalThis.navigator?.clipboard?.writeText) {
    button(toolbar, 'Copy', () => navigator.clipboard.writeText(clipboardText()), 'Copy selected values');
  }
  if (writable && globalThis.navigator?.clipboard?.readText) {
    button(toolbar, 'Paste', async () => pasteValues(await navigator.clipboard.readText()), 'Paste clipboard values');
  }
  button(nav, '←', () => page(0,-VIEW_COLS), 'Previous columns');
  button(nav, '→', () => page(0,VIEW_COLS), 'Next columns');
  button(nav, '↑', () => page(-VIEW_ROWS,0), 'Previous rows');
  button(nav, '↓', () => page(VIEW_ROWS,0), 'Next rows');
  nav.append(pageLabel);
  editBar.append(nameBox, field);
  // Describe a formula in words; the local model proposes one, and Work only
  // offers it after its own parser accepts it and shows the result it gives.
  const askBox = element('form','work-sheet-ask');
  askBox.hidden = true;
  const askInput = element('input','');
  askInput.placeholder = 'Describe a formula, e.g. “total of Q1”';
  askInput.setAttribute('aria-label','Describe the formula you want');
  askInput.maxLength = 300;
  const askGo = element('button','pri','Write');
  askGo.type = 'submit';
  const askResult = element('div','work-sheet-ask-result');
  askResult.setAttribute('role','status');
  askBox.append(askInput, askGo, askResult);
  if (writable && complete) {
    const toggle = element('button','work-sheet-ai','fx ✦');
    toggle.type = 'button';
    toggle.title = 'Describe a formula in words';
    toggle.setAttribute('aria-label','Describe a formula in words');
    toggle.setAttribute('aria-expanded','false');
    listens(toggle,'click', () => {
      askBox.hidden = !askBox.hidden;
      toggle.setAttribute('aria-expanded', String(!askBox.hidden));
      if (!askBox.hidden) askInput.focus();
    });
    editBar.append(toggle);
  }
  listens(askBox,'submit', e => { e.preventDefault(); void writeFormula().catch(report); });
  listens(askInput,'keydown', e => { if (e.key === 'Escape') { askBox.hidden = true; grid.focus(); } });
  wrap.append(toolbar, status, tabs, editBar, askBox, nav, grid);
  root.replaceChildren(wrap);

  function updateButtons() {
    if (saveButton) saveButton.disabled = !book.dirty || busy;
    downloadButton.disabled = busy;
    if (undoButton) undoButton.disabled = (!backups.length && !undoAvailable) || busy;
    if (clearButton) clearButton.disabled = busy;
    if (boldButton) boldButton.disabled = busy;
    field.readOnly = !writable || busy;
  }
  function apply(changes) {
    if (!writable || busy) return;
    const changed = [];
    let delta = 0;
    for (const [p, value] of changes) {
      const old = existingCell(sheet,p)?.value ?? null;
      if (old === value || (isFormula(old) && isFormula(value) && old.formula === value.formula)) continue;
      changed.push([p,old,value]);
      delta += Number(value != null) - Number(old != null);
    }
    if (!changed.length) return;
    if (book.populated + delta > MAX_CELLS) throw Error(TOO_LARGE);
    const cells = changed.map(([p,old,value]) => {
      const cell = sheet.getCell(p.row,p.col);
      cell.value = value;
      return [cell,old];
    });
    backups.push({cells, delta, dirty:book.dirty, sheet, anchor, cursor});
    if (backups.length > 30) backups.shift();
    book.populated += delta;
    book.dirty = true;
    recalc();
    say('Unsaved changes');
  }
  function clearRange() {
    const changes = [];
    for (const p of points(bounds(anchor,cursor))) if (existingCell(sheet,p)?.value != null) changes.push([p,null]);
    apply(changes);
    grid.focus({preventScroll:true});
  }
  function toggleBold() {
    if (!writable || busy) return;
    const fonts = [];
    const bold = !existingCell(sheet,cursor)?.font?.bold;
    // Format populated cells only, so multi-row selection doesn't create empty cells.
    for (const p of points(bounds(anchor,cursor))) {
      const cell = existingCell(sheet,p);
      if (!cell || cell.value == null || !!cell.font?.bold === bold) continue;
      fonts.push([cell,cell.font]);
      cell.font = {...cell.font,bold};
    }
    if (!fonts.length) return;
    backups.push({fonts, delta:0, dirty:book.dirty, sheet, anchor, cursor});
    if (backups.length > 30) backups.shift();
    book.dirty = true;
    recalc();
    say('Unsaved changes');
    grid.focus({preventScroll:true});
  }
  function activate(nextSheet, a = {row:1,col:1}, b = a) {
    sheet = nextSheet;
    anchor = a;
    cursor = b;
    row0 = Math.floor((b.row - 1) / VIEW_ROWS) * VIEW_ROWS + 1;
    col0 = Math.floor((b.col - 1) / VIEW_COLS) * VIEW_COLS + 1;
    tabs.querySelectorAll('button').forEach((tab, i) => tab.setAttribute('aria-pressed', String(sheets[i] === sheet)));
    recalc();
  }
  for (const s of sheets) button(tabs,s.name,() => activate(s));
  function recalc() {
    calc = calculator(sheet, !writable);
    render();
    updateButtons();
  }
  function page(r, c) {
    select({row: Math.max(1,Math.min(MAX_ROWS,cursor.row+r)),col:Math.max(1,Math.min(MAX_COLS,cursor.col+c))});
    grid.focus({preventScroll:true});
  }
  function select(point, extend = false, paint = true) {
    if (!inside(point)) return;
    if (!extend) anchor = point;
    cursor = point;
    const nextRow = Math.floor((cursor.row - 1) / VIEW_ROWS) * VIEW_ROWS + 1;
    const nextCol = Math.floor((cursor.col - 1) / VIEW_COLS) * VIEW_COLS + 1;
    if (nextRow !== row0 || nextCol !== col0) {
      row0 = nextRow;
      col0 = nextCol;
      render();
    } else mark(paint);
  }
  function render() {
    const table = element('table','');
    table.setAttribute('role','presentation');
    const rowEnd = Math.min(MAX_ROWS, row0 + VIEW_ROWS - 1), colEnd = Math.min(MAX_COLS, col0 + VIEW_COLS - 1);
    const header = table.createTHead().insertRow();
    header.setAttribute('role','row');
    header.append(element('th','',''));
    for (let col = col0; col <= colEnd; col++) {
      const th = element('th','',colLabel(col));
      th.setAttribute('role','columnheader');
      header.append(th);
    }
    const body = table.createTBody();
    for (let row = row0; row <= rowEnd; row++) {
      const tr = body.insertRow();
      tr.setAttribute('role','row');
      const th = element('th','',String(row));
      th.setAttribute('role','rowheader');
      tr.append(th);
      for (let col = col0; col <= colEnd; col++) {
        const td = tr.insertCell();
        td.setAttribute('role','gridcell');
        const p = {row,col}, value = calc.cell(p), text = display(value);
        td.dataset.cell = label(p);
        td.textContent = text;
        if (existingCell(sheet,p)?.font?.bold) td.classList.add('work-sheet-bold');
        if (typeof value === 'number') td.classList.add('work-sheet-number');
        if (text) td.title = text;
      }
    }
    grid.replaceChildren(table);
    pageLabel.textContent = label({row:row0,col:col0}) + '–' + label({row:rowEnd,col:colEnd});
    mark(true);
  }
  function mark(publish) {
    const range = bounds(anchor,cursor);
    for (const td of grid.querySelectorAll('td[data-cell]')) {
      const p = address(td.dataset.cell);
      const selected = p.row >= range.top && p.row <= range.bottom && p.col >= range.left && p.col <= range.right;
      td.setAttribute('aria-selected',String(selected));
      td.classList.toggle('work-sheet-active',p.row === cursor.row && p.col === cursor.col);
    }
    if (!publish) return;
    selection = selectionText(sheet, anchor, cursor, calc);
    nameBox.value = selection.range;
    field.value = inputValue(existingCell(sheet,cursor)?.value);
    if (boldButton) boldButton.setAttribute('aria-pressed',String(!!existingCell(sheet,cursor)?.font?.bold));
    onSelection?.(selection);
  }
  function updateField(raw) {
    if (raw === inputValue(existingCell(sheet,cursor)?.value)) return true;
    try {
      apply([[cursor,enteredValue(raw)]]);
      return true;
    } catch (error) {
      report(error);
      return false;
    }
  }
  listens(editBar,'submit', e => e.preventDefault());
  listens(nameBox,'keydown', e => {
    if (e.key === 'Escape') {
      nameBox.value = selection.range;
      grid.focus();
    }
    if (e.key !== 'Enter') return;
    e.preventDefault();
    const refs = nameBox.value.trim().split(':');
    const a = address(refs[0]), b = refs.length === 2 ? address(refs[1]) : a;
    if (refs.length > 2 || !inside(a) || !inside(b)) { say('Enter a cell or range, such as B2:D6.'); return; }
    activate(sheet,a,b);
    grid.focus();
  });
  listens(field,'keydown', e => {
    if (e.key === 'Escape') {
      field.value = inputValue(existingCell(sheet,cursor)?.value);
      grid.focus();
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (writable && !updateField(field.value)) return;
      grid.focus();
    }
  });
  listens(field,'change', () => {
    const old = inputValue(existingCell(sheet,cursor)?.value);
    if (writable && field.value !== old && !updateField(field.value)) field.value = old;
  });
  function pointFrom(target) { return address(target.closest?.('td[data-cell]')?.dataset.cell || ''); }
  listens(grid,'pointerdown', e => {
    const p = pointFrom(e.target);
    if (!inside(p) || e.button !== 0) return;
    grid.focus({preventScroll:true});
    dragged = e.pointerType === 'mouse';
    select(p,e.shiftKey);
    if (dragged) e.preventDefault();
  });
  listens(grid,'pointerover', e => {
    const p = pointFrom(e.target);
    if (dragged && (e.buttons & 1) && inside(p)) select(p,true,false);
  });
  listens(window,'pointerup', () => {
    if (dragged) mark(true);
    dragged = false;
  });
  listens(grid,'dblclick', e => {
    if (writable && !busy && pointFrom(e.target)) { field.focus(); field.select(); }
  });
  listens(grid,'keydown', e => {
    if (e.altKey) return;
    if (e.ctrlKey || e.metaKey) {
      if (e.key.toLowerCase() === 'z' && undoButton && !undoButton.disabled) {
        e.preventDefault();
        undoButton.click();
      }
      return;
    }
    const moves = {ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1],PageUp:[-VIEW_ROWS,0],PageDown:[VIEW_ROWS,0]};
    if (Object.hasOwn(moves,e.key)) {
      const [dr,dc] = moves[e.key];
      e.preventDefault();
      select({row:cursor.row+dr,col:cursor.col+dc},e.shiftKey);
    } else if (writable && !busy && (e.key === 'Delete' || e.key === 'Backspace')) {
      e.preventDefault();
      clearRange();
    } else if (writable && !busy && (e.key === 'Enter' || e.key === 'F2')) {
      e.preventDefault();
      field.focus();
      if (e.key === 'Enter') field.select();
    } else if (writable && !busy && e.key.length === 1 && !e.isComposing) {
      e.preventDefault();
      field.focus();
      field.value = e.key;
    }
  });
  function columnSummary() {
    const lines = [];
    const lastRow = Math.min(sheet.rowCount, MAX_ROWS);
    for (let col = 1; col <= Math.min(sheet.columnCount, 26); col++) {
      const head = display(calc.cell({row:1,col})).slice(0, 40);
      const values = [];
      let first = 0, last = 0, numbers = 0;
      for (let row = 2; row <= lastRow; row++) {
        const v = calc.cell({row,col});
        if (v == null || v === '') continue;
        first ||= row; last = row;
        if (typeof v === 'number') numbers++;
        if (values.length < 2) values.push(display(v).slice(0, 24));
      }
      if (!head && !last) continue;
      const kind = !last ? 'empty' : numbers * 2 >= values.length && numbers ? 'numbers' : 'text';
      const L = colLabel(col);
      lines.push(`${L} = ${head ? JSON.stringify(head) : '(no header)'}${last ? `: ${kind} in ${L}${first}:${L}${last}, e.g. ${values.join(', ')}` : ''}`);
    }
    return lines.join('\n');
  }
  async function writeFormula() {
    const task = askInput.value.trim();
    if (!task || busy) return;
    const target = label(cursor);
    askGo.disabled = true;
    askResult.replaceChildren(element('span','muted','Working locally…'));
    try {
      const reply = await complete([
        { role: 'system', content: 'You write one spreadsheet formula. Reply with only the formula, starting with =, and nothing else. Use the column letters given, ranges such as B2:B10, and no sheet names. Available functions: ' + FUNCTIONS.filter(f => !['TRUE','FALSE','PI'].includes(f)).join(', ') +
          '.\n\nExamples:\nColumns: C = "Price": numbers in C2:C9\nTask: total price\n=SUM(C2:C9)\n\nColumns: A = "Name": text in A2:A7; B = "Team": text in B2:B7\nTask: how many are in team Red\n=COUNTIF(B2:B7,"Red")' },
        { role: 'user', content: `Columns: ${columnSummary().split('\n').join('; ') || '(empty sheet)'}\nThe formula goes in ${target}.\nTask: ${task}` },
      ], { maxTokens: 160, params: { ...QUICK.params, temperature: 0.1 } });
      const found = extractFormula(cleanReply(reply));
      if (!found) {
        askResult.replaceChildren(element('span','bad',`The local model didn’t give a formula Work can use${cleanReply(reply) ? ` (“${cleanReply(reply).slice(0, 80)}”)` : ''}. Try rephrasing.`));
        return;
      }
      const formula = storedFormula(found);
      const value = calc.preview(formula);
      const code = element('code','', '=' + shownFormula(formula));
      const result = element('span','work-sheet-ask-value', '→ ' + (display(value) || '(empty)'));
      const use = element('button','pri','Insert in ' + target);
      use.type = 'button';
      listens(use,'click', () => {
        if (updateField('=' + shownFormula(formula))) { askBox.hidden = true; askInput.value = ''; askResult.replaceChildren(); grid.focus(); say('Formula inserted. Undo removes it.'); }
      });
      const cancel = element('button','','Cancel');
      cancel.type = 'button';
      listens(cancel,'click', () => askResult.replaceChildren());
      askResult.replaceChildren(code, result, use, cancel);
    } finally {
      askGo.disabled = false;
    }
  }
  function clipboardText() {
    const area = bounds(anchor,cursor), rows = [];
    let length = 0;
    for (let row = area.top; row <= area.bottom; row++) {
      const cols = [];
      for (let col = area.left; col <= area.right; col++) {
        const value = calc.cell({row,col});
        // Copy values, not executable formula text. Prefix text that could be
        // interpreted as a formula if pasted in a different spreadsheet app.
        const string = display(value);
        const safe = typeof value === 'string' && /^[\s]*['=+\-@]/.test(string) ? "'" + string : string;
        const piece = clipboardField(safe);
        if ((length += piece.length + 1) > 512000) throw Error('Copy a smaller range.');
        cols.push(piece);
      }
      rows.push(cols.join('\t'));
    }
    return rows.join('\n');
  }
  function pasteValues(data) {
    if (!writable || busy) return;
    const rows = parseClipboard(data);
    const changes = [];
    const {top,left} = bounds(anchor,cursor);
    for (const [r, values] of rows.entries()) for (const [c, value] of values.entries()) {
      const p = {row:top+r,col:left+c};
      if (!inside(p)) throw Error('The pasted range does not fit within the workbook limits.');
      // Clipboard data is inert. Users can author formulas in the cell bar.
      changes.push([p, value.startsWith('=') ? enteredValue("'" + value) : enteredValue(value)]);
    }
    apply(changes);
  }
  listens(grid,'copy', e => {
    if (!e.clipboardData) return;
    e.preventDefault();
    try { e.clipboardData.setData('text/plain',clipboardText()); }
    catch (error) { report(error); }
  });
  listens(grid,'paste', e => {
    if (!writable || busy || !e.clipboardData) return;
    e.preventDefault();
    try { pasteValues(e.clipboardData.getData('text/plain')); }
    catch (error) { report(error); }
  });

  activate(sheet);
  return {
    destroy() {
      destroyed = true;
      abort.abort();
      wrap.remove();
    },
    setCanUndo(value) {
      undoAvailable = !!value;
      updateButtons();
    },
    getSelection() { return selection; },
  };
}

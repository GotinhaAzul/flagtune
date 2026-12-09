// A small, bounded spreadsheet formula engine. Formula text is parsed into a
// tree and evaluated here; nothing is ever executed as code. Unknown syntax is
// rejected, which keeps a workbook read-only rather than silently wrong.
export const MAX_ROWS = 2000;
export const MAX_COLS = 128;

export function colLabel(n) {
  let s = '';
  for (; n; n = Math.floor((n - 1) / 26)) s = String.fromCharCode(65 + (n - 1) % 26) + s;
  return s;
}
export function address(s) {
  const m = /^\$?([a-z]{1,3})\$?([1-9]\d{0,6})$/i.exec(s);
  if (!m) return null;
  const col = [...m[1].toUpperCase()].reduce((n, c) => n * 26 + c.charCodeAt(0) - 64, 0);
  return { row: Number(m[2]), col };
}
export const label = ({ row, col }) => colLabel(col) + row;
export const inside = p => p && p.row >= 1 && p.row <= MAX_ROWS && p.col >= 1 && p.col <= MAX_COLS;
export function bounds(a, b) {
  return { top: Math.min(a.row, b.row), bottom: Math.max(a.row, b.row), left: Math.min(a.col, b.col), right: Math.max(a.col, b.col) };
}
export function* points({ top, bottom, left, right }) {
  for (let row = top; row <= bottom; row++) for (let col = left; col <= right; col++) yield { row, col };
}
export function existingCell(sheet, p) { return sheet.findRow(p.row)?.findCell(p.col); }
export function isFormula(value) { return value && typeof value === 'object' && typeof value.formula === 'string'; }
export const excelError = (code = '#VALUE!') => ({ error: code });

// Functions Excel stores with a prefix; Work shows them without it.
const PREFIXED = new Set(['XLOOKUP', 'CONCAT', 'IFS', 'TEXTJOIN', 'MAXIFS', 'MINIFS', 'SWITCH']);
export const FUNCTIONS = ['SUM', 'AVERAGE', 'MIN', 'MAX', 'COUNT', 'COUNTA', 'COUNTBLANK', 'PRODUCT', 'MEDIAN', 'IF', 'IFS', 'IFERROR',
  'AND', 'OR', 'NOT', 'ROUND', 'ROUNDUP', 'ROUNDDOWN', 'ABS', 'SQRT', 'INT', 'MOD', 'POWER', 'CEILING', 'FLOOR', 'SIGN',
  'CONCAT', 'CONCATENATE', 'TEXTJOIN', 'LEN', 'UPPER', 'LOWER', 'PROPER', 'TRIM', 'LEFT', 'RIGHT', 'MID', 'SUBSTITUTE', 'REPT',
  'EXACT', 'VALUE', 'ISBLANK', 'ISNUMBER', 'ISTEXT', 'ISERROR', 'SUMIF', 'COUNTIF', 'AVERAGEIF', 'MAXIFS', 'MINIFS', 'SUMPRODUCT',
  'VLOOKUP', 'HLOOKUP', 'XLOOKUP', 'INDEX', 'MATCH', 'CHOOSE', 'SWITCH', 'PI', 'TRUE', 'FALSE'];
const KNOWN = new Set(FUNCTIONS);

export function storedFormula(text) {
  return text.replace(/(^|[^A-Z0-9_.])([A-Z]+)(?=\s*\()/gi, (all, before, name) =>
    PREFIXED.has(name.toUpperCase()) ? `${before}_xlfn.${name.toUpperCase()}` : all);
}
export function shownFormula(text) { return text.replace(/_xlfn\./gi, ''); }

const parseCache = new Map();
const LEXER = /\s*(?:("(?:[^"]|"")*")|('(?:[^']|'')+'!|[A-Za-z_][\w.]*!)|(\d+(?:\.\d*)?(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)|(\$?[a-z]{1,3}\$?\d+)(?![\w(])|(_xlfn\.[a-z.]+|[a-z][a-z0-9.]*)|(<>|<=|>=|[-+*/^(),:%&=<>;]))/iy;

export function parseFormula(formula) {
  if (parseCache.has(formula)) return parseCache.get(formula);
  if (!formula || formula.length > 1024) throw Error('Use a formula of up to 1,024 characters.');
  const source = formula.trim(), tokens = [];
  LEXER.lastIndex = 0;
  while (LEXER.lastIndex < source.length) {
    const start = LEXER.lastIndex;
    const m = LEXER.exec(source);
    if (!m || tokens.length >= 512) throw Error(`Unsupported formula near “${source.slice(start, start + 12)}”.`);
    if (m[1]) tokens.push({ t: 'str', v: m[1].slice(1, -1).replaceAll('""', '"') });
    else if (m[2]) tokens.push({ t: 'sheet', v: m[2].startsWith("'") ? m[2].slice(1, -2).replaceAll("''", "'") : m[2].slice(0, -1) });
    else if (m[3]) tokens.push({ t: 'num', v: Number(m[3]) });
    else if (m[4]) tokens.push({ t: 'ref', v: m[4].toUpperCase() });
    else if (m[5]) tokens.push({ t: 'name', v: m[5].toUpperCase().replace(/^_XLFN\./, '') });
    else tokens.push({ t: 'op', v: m[6] === ';' ? ',' : m[6] });
  }
  let pos = 0;
  const peek = () => tokens[pos];
  const eat = v => peek()?.t === 'op' && peek().v === v && (pos++, true);
  function reference(sheetName) {
    const tok = tokens[pos];
    if (tok?.t !== 'ref') throw Error('Expected a cell reference.');
    pos++;
    const a = address(tok.v);
    if (!inside(a)) throw Error('Use cells within the workbook limits (2,000 rows, 128 columns).');
    if (eat(':')) {
      if (peek()?.t === 'sheet') pos++;
      const bTok = tokens[pos++];
      const b = bTok?.t === 'ref' && address(bTok.v);
      if (!inside(b)) throw Error('Use a range within the workbook limits.');
      return ['range', a, b, sheetName];
    }
    return ['ref', a, sheetName];
  }
  function atom() {
    const tok = peek();
    if (!tok) throw Error('The formula ends too early.');
    if (eat('(')) {
      const a = compare();
      if (!eat(')')) throw Error('Expected “)”.');
      return a;
    }
    if (tok.t === 'num') { pos++; return ['num', tok.v]; }
    if (tok.t === 'str') { pos++; return ['str', tok.v]; }
    if (tok.t === 'sheet') { pos++; return reference(tok.v); }
    if (tok.t === 'ref') return reference(null);
    if (tok.t === 'name') {
      pos++;
      if ((tok.v === 'TRUE' || tok.v === 'FALSE') && !(peek()?.t === 'op' && peek().v === '(')) return ['bool', tok.v === 'TRUE'];
      if (!KNOWN.has(tok.v)) throw Error(`Work doesn’t support ${tok.v} yet.`);
      if (!eat('(')) throw Error(`Expected “(” after ${tok.v}.`);
      const args = [];
      if (!eat(')')) {
        do { args.push(peek()?.t === 'op' && [',', ')'].includes(peek().v) ? ['blank'] : compare()); } while (eat(','));
        if (!eat(')')) throw Error('Expected “)”.');
      }
      if (args.length > 64) throw Error('Too many arguments.');
      return ['call', tok.v, args];
    }
    throw Error(`Unexpected “${tok.v}”.`);
  }
  function unary() {
    if (eat('+')) return unary();
    if (eat('-')) return ['neg', unary()];
    let a = atom();
    while (eat('%')) a = ['/', a, ['num', 100]];
    return a;
  }
  function power() { let a = unary(); while (eat('^')) a = ['^', a, unary()]; return a; }
  function product() { let a = power(); while (peek()?.t === 'op' && ['*', '/'].includes(peek().v)) a = [tokens[pos++].v, a, power()]; return a; }
  function sum() { let a = product(); while (peek()?.t === 'op' && ['+', '-'].includes(peek().v)) a = [tokens[pos++].v, a, product()]; return a; }
  function concat() { let a = sum(); while (eat('&')) a = ['&', a, sum()]; return a; }
  function compare() {
    let a = concat();
    while (peek()?.t === 'op' && ['=', '<>', '<', '>', '<=', '>='].includes(peek().v)) a = ['cmp', tokens[pos++].v, a, concat()];
    return a;
  }
  const ast = compare();
  if (pos !== tokens.length) throw Error('Unsupported formula.');
  if (parseCache.size >= 2000) parseCache.clear();
  parseCache.set(formula, ast);
  return ast;
}

// ---- Evaluation -------------------------------------------------------------
const isErr = v => v && typeof v === 'object' && 'error' in v;
const isRange = v => v && typeof v === 'object' && Array.isArray(v.grid);
function richText(v) {
  if (v instanceof Date) return v;
  if (v && typeof v === 'object' && !isErr(v)) {
    if (v.richText) return v.richText.map(r => r.text).join('');
    if ('result' in v) return v.result ?? null;
    if ('text' in v) return String(v.text);
    if ('error' in v) return { error: v.error };
    return null;
  }
  return v;
}
function round(x, digits, mode = 'half') {
  const f = 10 ** digits, a = Math.abs(x) * f;
  const r = mode === 'up' ? Math.ceil(a - 1e-9) : mode === 'down' ? Math.floor(a + 1e-9) : Math.round(a + 1e-9);
  return Math.sign(x) * r / f;
}
function text(v) {
  if (v == null) return '';
  if (typeof v === 'boolean') return v ? 'TRUE' : 'FALSE';
  if (typeof v === 'number') return String(Number(v.toPrecision(15)));
  if (v instanceof Date) return v.toISOString().slice(0, 10);
  return String(v);
}
function wildcard(pattern) {
  return new RegExp('^' + pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/~\*/g, '\u0001').replace(/~\?/g, '\u0002')
    .replace(/\*/g, '.*').replace(/\?/g, '.').replace(/\u0001/g, '\\*').replace(/\u0002/g, '\\?') + '$', 'i');
}

export function calculator(sheet, useCache = false) {
  const book = sheet.workbook || sheet._workbook;
  const pending = new Set(), cache = new Map();
  let fuel = 400000;
  const tick = (n = 1) => { if ((fuel -= n) < 0) throw excelError('#NUM!'); };
  const sheetFor = (name, ws = sheet) => {
    if (name == null) return ws;
    const found = book?.worksheets?.find(ws => ws.name.toLowerCase() === name.toLowerCase());
    if (!found) throw excelError('#REF!');
    return found;
  };

  function cell(p, ws = sheet) {
    const k = ws.name + '!' + label(p);
    if (cache.has(k)) return cache.get(k);
    if (pending.has(k) || pending.size >= 120) throw excelError('#REF!');
    const raw = existingCell(ws, p)?.value ?? null;
    if (!isFormula(raw)) return richText(raw);
    if (useCache) return richText(raw.result ?? null);
    pending.add(k);
    let result;
    try {
      result = scalar(evaluate(parseFormula(raw.formula), ws), true);
      if (result == null) result = 0;
    } catch (e) { result = isErr(e) ? e : excelError(); }
    finally { pending.delete(k); }
    cache.set(k, result);
    return result;
  }

  function grid(node, ws) {
    if (node[0] === 'range') {
      const target = sheetFor(node[3], ws);
      const area = bounds(node[1], node[2]);
      tick((area.bottom - area.top + 1) * (area.right - area.left + 1));
      const rows = [];
      for (let row = area.top; row <= area.bottom; row++) {
        const out = [];
        for (let col = area.left; col <= area.right; col++) out.push(cell({ row, col }, target));
        rows.push(out);
      }
      return rows;
    }
    if (node[0] === 'ref') return [[cell(node[1], sheetFor(node[2], ws))]];
    const v = evaluate(node, ws);
    return isRange(v) ? v.grid : [[v]];
  }

  function scalar(v, allowError = false) {
    if (isRange(v)) {
      if (v.grid.length === 1 && v.grid[0].length === 1) v = v.grid[0][0];
      else throw excelError('#VALUE!');
    }
    if (isErr(v) && !allowError) throw v;
    return v;
  }
  function num(v) {
    v = scalar(v);
    if (v == null || v === '') return 0;
    if (typeof v === 'boolean') return Number(v);
    if (v instanceof Date) return v.getTime() / 86400000 + 25569;
    if (typeof v === 'string') {
      const t = v.trim();
      if (/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?%?$/i.test(t)) return t.endsWith('%') ? Number(t.slice(0, -1)) / 100 : Number(t);
      throw excelError();
    }
    if (typeof v !== 'number') throw excelError();
    return v;
  }
  const bool = v => {
    v = scalar(v);
    if (typeof v === 'string') {
      if (/^true$/i.test(v)) return true;
      if (/^false$/i.test(v)) return false;
      throw excelError();
    }
    return Boolean(num(v));
  };
  const finite = n => { if (!Number.isFinite(n)) throw excelError('#NUM!'); return n; };

  function compareValues(a, b) {
    const rank = v => v == null ? -1 : typeof v === 'number' ? 0 : typeof v === 'string' ? 1 : 2;
    if (a == null) a = typeof b === 'string' ? '' : typeof b === 'boolean' ? false : 0;
    if (b == null) b = typeof a === 'string' ? '' : typeof a === 'boolean' ? false : 0;
    if (a instanceof Date) a = num(a);
    if (b instanceof Date) b = num(b);
    if (rank(a) !== rank(b)) return rank(a) - rank(b);
    if (typeof a === 'string') { const x = a.toLowerCase(), y = b.toLowerCase(); return x < y ? -1 : x > y ? 1 : 0; }
    return a < b ? -1 : a > b ? 1 : 0;
  }
  function matcher(criterion) {
    criterion = scalar(criterion);
    if (typeof criterion !== 'string') return v => compareValues(v, criterion) === 0 && v != null;
    const m = /^(<>|<=|>=|=|<|>)?(.*)$/s.exec(criterion);
    const op = m[1] || '=', rest = m[2];
    const asNumber = /^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.test(rest.trim()) ? Number(rest) : null;
    if (asNumber == null && (op === '=' || op === '<>') ) {
      const re = /[*?]/.test(rest) ? wildcard(rest) : null;
      const eq = v => rest === '' ? v == null || v === '' : re ? typeof v === 'string' && re.test(v) : text(v).toLowerCase() === rest.toLowerCase();
      return op === '=' ? eq : v => !eq(v);
    }
    const target = asNumber ?? rest;
    return v => {
      if (asNumber != null && typeof v !== 'number') return op === '<>';
      if (asNumber == null && typeof v !== 'string') return op === '<>';
      const c = compareValues(v, target);
      return op === '=' ? c === 0 : op === '<>' ? c !== 0 : op === '<' ? c < 0 : op === '>' ? c > 0 : op === '<=' ? c <= 0 : c >= 0;
    };
  }

  // Values for aggregates: numbers from ranges, coerced values from arguments.
  function numbers(args, ws, { countErrors = false } = {}) {
    const out = [];
    for (const node of args) {
      if (node[0] === 'range' || node[0] === 'ref') {
        for (const row of grid(node, ws)) for (const v of row) {
          if (isErr(v)) { if (countErrors) continue; throw v; }
          if (typeof v === 'number') out.push(v);
        }
      } else if (node[0] !== 'blank') {
        const v = evaluate(node, ws);
        if (isRange(v)) { for (const row of v.grid) for (const x of row) if (typeof x === 'number') out.push(x); }
        else if (isErr(v)) { if (!countErrors) throw v; }
        else if (countErrors) { if (typeof v === 'number' || typeof v === 'boolean') out.push(Number(v)); }
        else out.push(num(v));
      }
    }
    return out;
  }
  const flat = (node, ws) => grid(node, ws).flat();
  function need(name, args, min, max = min) {
    if (args.length < min || args.length > max) throw excelError('#N/A');
  }

  function lookupIndex(value, list, exact) {
    if (exact) {
      const test = typeof value === 'string' && /[*?]/.test(value) ? matcher(value) : v => compareValues(v, value) === 0 && v != null;
      return list.findIndex(test);
    }
    let found = -1;
    for (let i = 0; i < list.length; i++) {
      if (list[i] == null) continue;
      if (compareValues(list[i], value) <= 0) found = i; else break;
    }
    return found;
  }

  function call(name, args, ws) {
    const v = n => args[n] && args[n][0] !== 'blank' ? evaluate(args[n], ws) : null;
    switch (name) {
      case 'SUM': return finite(numbers(args, ws).reduce((a, b) => a + b, 0));
      case 'PRODUCT': return finite(numbers(args, ws).reduce((a, b) => a * b, 1));
      case 'AVERAGE': { const list = numbers(args, ws); if (!list.length) throw excelError('#DIV/0!'); return list.reduce((a, b) => a + b, 0) / list.length; }
      case 'MIN': { const list = numbers(args, ws); return list.length ? Math.min(...list) : 0; }
      case 'MAX': { const list = numbers(args, ws); return list.length ? Math.max(...list) : 0; }
      case 'MEDIAN': {
        const list = numbers(args, ws).sort((a, b) => a - b);
        if (!list.length) throw excelError('#NUM!');
        const mid = list.length >> 1;
        return list.length % 2 ? list[mid] : (list[mid - 1] + list[mid]) / 2;
      }
      case 'COUNT': return numbers(args, ws, { countErrors: true }).length;
      case 'COUNTA': return args.reduce((n, node) => n + (node[0] === 'range' || node[0] === 'ref' ? flat(node, ws).filter(x => x != null && x !== '').length : 1), 0);
      case 'COUNTBLANK': need(name, args, 1); return flat(args[0], ws).filter(x => x == null || x === '').length;
      case 'IF': need(name, args, 1, 3); return bool(v(0)) ? (args.length > 1 ? v(1) : true) : (args.length > 2 ? v(2) : false);
      case 'IFS': {
        if (args.length < 2 || args.length % 2) throw excelError('#N/A');
        for (let i = 0; i < args.length; i += 2) if (bool(v(i))) return v(i + 1);
        throw excelError('#N/A');
      }
      case 'IFERROR': {
        need(name, args, 2);
        try { const r = scalar(v(0), true); if (isErr(r)) return v(1); return r; }
        catch (e) { if (isErr(e)) return v(1); throw e; }
      }
      case 'ISERROR': {
        need(name, args, 1);
        try { return isErr(scalar(v(0), true)); } catch (e) { if (isErr(e)) return true; throw e; }
      }
      case 'AND': case 'OR': {
        const values = args.flatMap(node => node[0] === 'range' ? flat(node, ws).filter(x => typeof x === 'boolean' || typeof x === 'number') : [scalar(evaluate(node, ws))]).map(bool);
        if (!values.length) throw excelError();
        return name === 'AND' ? values.every(Boolean) : values.some(Boolean);
      }
      case 'NOT': need(name, args, 1); return !bool(v(0));
      case 'TRUE': return true;
      case 'FALSE': return false;
      case 'PI': return Math.PI;
      case 'ROUND': case 'ROUNDUP': case 'ROUNDDOWN': need(name, args, 1, 2);
        return round(num(v(0)), Math.trunc(args.length > 1 ? num(v(1)) : 0), name === 'ROUND' ? 'half' : name === 'ROUNDUP' ? 'up' : 'down');
      case 'ABS': need(name, args, 1); return Math.abs(num(v(0)));
      case 'SIGN': need(name, args, 1); return Math.sign(num(v(0)));
      case 'SQRT': { need(name, args, 1); const x = num(v(0)); if (x < 0) throw excelError('#NUM!'); return Math.sqrt(x); }
      case 'INT': need(name, args, 1); return Math.floor(num(v(0)));
      case 'MOD': { need(name, args, 2); const d = num(v(1)); if (!d) throw excelError('#DIV/0!'); const x = num(v(0)); return x - d * Math.floor(x / d); }
      case 'POWER': need(name, args, 2); return finite(num(v(0)) ** num(v(1)));
      case 'CEILING': case 'FLOOR': {
        need(name, args, 1, 2);
        const x = num(v(0)), s = args.length > 1 ? num(v(1)) : 1;
        if (!s) return 0;
        return (name === 'CEILING' ? Math.ceil(x / s - 1e-12) : Math.floor(x / s + 1e-12)) * s;
      }
      case 'CONCAT': case 'CONCATENATE': return args.map(node => node[0] === 'range' ? flat(node, ws).map(text).join('') : text(scalar(evaluate(node, ws)))).join('');
      case 'TEXTJOIN': {
        if (args.length < 3) throw excelError('#N/A');
        const sep = text(scalar(v(0))), skip = bool(v(1));
        const parts = args.slice(2).flatMap(node => node[0] === 'range' ? flat(node, ws) : [scalar(evaluate(node, ws))]).map(text);
        return parts.filter(p => !skip || p !== '').join(sep);
      }
      case 'LEN': need(name, args, 1); return [...text(scalar(v(0)))].length;
      case 'UPPER': need(name, args, 1); return text(scalar(v(0))).toUpperCase();
      case 'LOWER': need(name, args, 1); return text(scalar(v(0))).toLowerCase();
      case 'PROPER': need(name, args, 1); return text(scalar(v(0))).toLowerCase().replace(/(^|[^\p{L}])(\p{L})/gu, (_, a, b) => a + b.toUpperCase());
      case 'TRIM': need(name, args, 1); return text(scalar(v(0))).trim().replace(/ {2,}/g, ' ');
      case 'LEFT': case 'RIGHT': {
        need(name, args, 1, 2);
        const s = [...text(scalar(v(0)))], n = args.length > 1 ? Math.trunc(num(v(1))) : 1;
        if (n < 0) throw excelError();
        return (name === 'LEFT' ? s.slice(0, n) : s.slice(Math.max(0, s.length - n))).join('');
      }
      case 'MID': {
        need(name, args, 3);
        const s = [...text(scalar(v(0)))], start = Math.trunc(num(v(1))), n = Math.trunc(num(v(2)));
        if (start < 1 || n < 0) throw excelError();
        return s.slice(start - 1, start - 1 + n).join('');
      }
      case 'SUBSTITUTE': {
        need(name, args, 3, 4);
        const s = text(scalar(v(0))), from = text(scalar(v(1))), to = text(scalar(v(2)));
        if (!from) return s;
        if (args.length < 4) return s.split(from).join(to);
        const nth = Math.trunc(num(v(3)));
        let seen = 0;
        return s.replace(new RegExp(from.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g'), m => ++seen === nth ? to : m);
      }
      case 'REPT': { need(name, args, 2); const n = Math.trunc(num(v(1))); if (n < 0 || n > 4096) throw excelError(); return text(scalar(v(0))).repeat(n).slice(0, 32767); }
      case 'EXACT': need(name, args, 2); return text(scalar(v(0))) === text(scalar(v(1)));
      case 'VALUE': need(name, args, 1); return num(v(0));
      case 'ISBLANK': need(name, args, 1); { const x = scalar(v(0), true); return x == null; }
      case 'ISNUMBER': need(name, args, 1); { const x = scalar(v(0), true); return typeof x === 'number'; }
      case 'ISTEXT': need(name, args, 1); { const x = scalar(v(0), true); return typeof x === 'string'; }
      case 'SUMIF': case 'COUNTIF': case 'AVERAGEIF': {
        need(name, args, 2, name === 'COUNTIF' ? 2 : 3);
        const test = matcher(v(1));
        const keys = flat(args[0], ws);
        const values = args.length > 2 ? flat(args[2], ws) : keys;
        let count = 0, total = 0;
        keys.forEach((key, i) => {
          if (!test(key)) return;
          if (name === 'COUNTIF') { count++; return; }
          const x = values[i];
          if (typeof x === 'number') { count++; total += x; }
        });
        if (name === 'COUNTIF') return count;
        if (name === 'SUMIF') return total;
        if (!count) throw excelError('#DIV/0!');
        return total / count;
      }
      case 'MAXIFS': case 'MINIFS': {
        if (args.length < 3 || args.length % 2 === 0) throw excelError('#N/A');
        const values = flat(args[0], ws);
        const tests = [];
        for (let i = 1; i < args.length; i += 2) tests.push([flat(args[i], ws), matcher(v(i + 1))]);
        const hits = values.filter((x, i) => typeof x === 'number' && tests.every(([keys, test]) => test(keys[i])));
        return hits.length ? (name === 'MAXIFS' ? Math.max(...hits) : Math.min(...hits)) : 0;
      }
      case 'SUMPRODUCT': {
        const grids = args.map(node => flat(node, ws));
        if (!grids.length || grids.some(g => g.length !== grids[0].length)) throw excelError();
        let total = 0;
        for (let i = 0; i < grids[0].length; i++) total += grids.reduce((p, g) => p * (typeof g[i] === 'number' ? g[i] : 0), 1);
        return total;
      }
      case 'VLOOKUP': case 'HLOOKUP': {
        need(name, args, 3, 4);
        let table = grid(args[1], ws);
        if (name === 'HLOOKUP') table = table[0].map((_, c) => table.map(row => row[c]));
        const index = Math.trunc(num(v(2)));
        if (index < 1) throw excelError();
        if (index > (table[0]?.length || 0)) throw excelError('#REF!');
        const exact = args.length > 3 && args[3][0] !== 'blank' ? !bool(v(3)) : false;
        const at = lookupIndex(scalar(v(0)), table.map(row => row[0]), exact);
        if (at < 0) throw excelError('#N/A');
        return table[at][index - 1];
      }
      case 'XLOOKUP': {
        need(name, args, 3, 4);
        const keys = flat(args[1], ws), values = flat(args[2], ws);
        if (keys.length !== values.length) throw excelError();
        const at = lookupIndex(scalar(v(0)), keys, true);
        if (at < 0) { if (args.length > 3) return v(3); throw excelError('#N/A'); }
        return values[at];
      }
      case 'MATCH': {
        need(name, args, 2, 3);
        const type = args.length > 2 ? Math.trunc(num(v(2))) : 1;
        const list = flat(args[1], ws);
        const at = type === 0 ? lookupIndex(scalar(v(0)), list, true) : lookupIndex(scalar(v(0)), list, false);
        if (at < 0 || type === -1) throw excelError('#N/A');
        return at + 1;
      }
      case 'INDEX': {
        need(name, args, 2, 3);
        const table = grid(args[0], ws);
        let r = Math.trunc(num(v(1))), c = args.length > 2 ? Math.trunc(num(v(2))) : 1;
        if (table.length === 1 && args.length === 2) { c = r; r = 1; }
        const value = table[r - 1]?.[c - 1];
        if (r < 1 || c < 1 || value === undefined) throw excelError('#REF!');
        return value;
      }
      case 'CHOOSE': { if (args.length < 2) throw excelError('#N/A'); const i = Math.trunc(num(v(0))); if (i < 1 || i >= args.length) throw excelError(); return v(i); }
      case 'SWITCH': {
        if (args.length < 3) throw excelError('#N/A');
        const target = scalar(v(0));
        for (let i = 1; i + 1 < args.length; i += 2) if (compareValues(scalar(v(i)), target) === 0) return v(i + 1);
        if (args.length % 2 === 0) return v(args.length - 1);
        throw excelError('#N/A');
      }
    }
    throw excelError('#NAME?');
  }

  function evaluate(node, ws = sheet) {
    tick();
    const [op] = node;
    switch (op) {
      case 'num': case 'str': case 'bool': return node[1];
      case 'blank': return null;
      case 'ref': return cell(node[1], sheetFor(node[2], ws));
      case 'range': return { grid: grid(node, ws) };
      case 'call': return call(node[1], node[2], ws);
      case 'neg': return lift([evaluate(node[1], ws)], x => -num(x));
      case '&': return lift([evaluate(node[1], ws), evaluate(node[2], ws)], (x, y) => text(scalar(x)) + text(scalar(y)));
      case 'cmp': return lift([evaluate(node[2], ws), evaluate(node[3], ws)], (x, y) => {
        const c = compareValues(scalar(x), scalar(y));
        return { '=': c === 0, '<>': c !== 0, '<': c < 0, '>': c > 0, '<=': c <= 0, '>=': c >= 0 }[node[1]];
      });
    }
    return lift([evaluate(node[1], ws), evaluate(node[2], ws)], (a, b) => {
      const x = num(a), y = num(b);
      if (op === '/' && y === 0) throw excelError('#DIV/0!');
      return finite(op === '+' ? x + y : op === '-' ? x - y : op === '*' ? x * y : op === '/' ? x / y : x ** y);
    });
  }

  // Excel array arithmetic: an operator on ranges works cell by cell, as in
  // SUMPRODUCT((D2:D9="North")*B2:B9). Single values stretch to fit.
  function lift(values, fn) {
    if (!values.some(isRange)) return fn(...values);
    const grids = values.map(v => isRange(v) ? v.grid : [[v]]);
    const rows = Math.max(...grids.map(g => g.length)), cols = Math.max(...grids.map(g => g[0]?.length || 0));
    if (grids.some(g => (g.length !== rows && g.length !== 1) || ((g[0]?.length || 0) !== cols && (g[0]?.length || 0) !== 1))) throw excelError();
    tick(rows * cols);
    const out = [];
    for (let r = 0; r < rows; r++) {
      const row = [];
      for (let c = 0; c < cols; c++) {
        const args = grids.map(g => g[g.length === 1 ? 0 : r][g[0].length === 1 ? 0 : c]);
        try { row.push(args.find(isErr) || fn(...args)); } catch (e) { if (!isErr(e)) throw e; row.push(e); }
      }
      out.push(row);
    }
    return { grid: out };
  }

  // Evaluate a formula that isn't in the sheet yet (for previews).
  function preview(formula) {
    try { return scalar(evaluate(parseFormula(formula)), true); }
    catch (e) { return isErr(e) ? e : excelError(); }
  }
  return { cell: p => cell(p), preview, exhausted: () => fuel < 0 };
}

// Pull the formula out of a chatty reply: the longest piece after "=" that parses.
export function extractFormula(reply) {
  for (const line of reply.split('\n')) {
    const at = line.indexOf('=');
    if (at < 0) continue;
    const body = line.slice(at + 1).replace(/`/g, '');
    const cuts = [body.length];
    for (let i = body.length - 1; i > 0; i--) if (/[\s,;.!?—]/.test(body[i])) cuts.push(i);
    for (const cut of cuts) {
      const candidate = body.slice(0, cut).trim();
      if (!candidate) continue;
      try { parseFormula(candidate); return candidate; } catch { /* try a shorter piece */ }
    }
  }
  return null;
}

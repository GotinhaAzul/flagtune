// Every string on the page has a Brazilian Portuguese entry: node tests/i18n.mjs
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import ptBR from '../web/app/pt-BR.js';

const web = fileURLToPath(new URL('../web/', import.meta.url));
const read = file => readFileSync(web + file, 'utf8');
const has = key => Object.hasOwn(ptBR, key) || Object.hasOwn(ptBR, key.trim());

/** The key of the template that starts at `i`, and where it ends; holes may hold templates of their own. */
function template(src, i) {
  let key = '', holes = 0;
  for (i++; src[i] !== '`'; i++) {
    if (src[i] === '\\') key += { n: '\n' }[src[++i]] ?? src[i];
    else if (src.startsWith('${', i)) { key += `{${holes++}}`; i = hole(src, i + 2); }
    else key += src[i];
  }
  return { key, end: i };
}
function hole(src, i) {
  for (let depth = 1; ; i++) {
    const c = src[i];
    if (c === '`') i = template(src, i).end;
    else if (c === "'" || c === '"') { while (src[++i] !== c) if (src[i] === '\\') i++; }
    else if (c === '{') depth++;
    else if (c === '}' && !--depth) return i;
  }
}

const missing = new Set();
let count = 0;
const need = (key, where) => { count++; if (!has(key)) missing.add(`${where}: ${JSON.stringify(key)}`); };
const scripts = [...readdirSync(web + 'app'), ...readdirSync(web + 'work').map(f => '../work/' + f)].filter(f => f.endsWith('.js') && !/i18n|pt-BR/.test(f)).map(f => 'app/' + f);
for (const file of ['ui.html', ...scripts]) {
  const src = read(file);
  for (const m of src.matchAll(/\btx`/g)) need(template(src, m.index + 2).key, file);
}

// The text written straight into the two pages.
const SAME = new Set(['flag', 'tune', 'Português (Brasil)', '…', '←', '→', '×']);
for (const file of ['ui.html', 'work/index.html']) {
  let body = read(file); body = body.slice(body.indexOf('<body'), body.lastIndexOf('</body>')).replace(/<(script|svg|style)\b[^]*?<\/\1>|<!--[^]*?-->/g, '');
  for (const [, , value] of body.matchAll(/\b(title|aria-label|placeholder|alt)="([^"]+)"/g)) if (!SAME.has(value) && value !== 'flagtune') need(value, file);
  // A sentence with markup in it is one entry.
  for (const [inner] of [...body.matchAll(/<(p|label)\b[^>]*>([^]*?)<\/\1>/g)].map(m => [m[2].trim()])) if (has(inner)) body = body.replace(inner, '');
  for (const [, text] of body.matchAll(/>([^<>]+)</g)) if (/[A-Za-z]{2}/.test(text) && !SAME.has(text.trim())) need(text.trim(), file);
}
assert.deepEqual([...missing], [], 'no Portuguese for these');

for (const [en, pt] of Object.entries(ptBR)) {
  const values = s => [...new Set(s.match(/\{\d\}/g))].sort().join();
  assert.ok(pt.trim(), en);
  assert.ok(values(en).includes(values(pt)), `values differ: ${en}`);
}
assert.ok(count > 800, `only ${count} strings found`);
console.log(`Translations passed: ${count} uses, ${Object.keys(ptBR).length} entries.`);

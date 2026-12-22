// The interface language. English lives in the source and is its own key:
//   tx`Loading ${name}…`   looks up "Loading {0}…"
// A missing translation falls back to English, so a new string never breaks.
import ptBR from './pt-BR.js';

/** Running in the Android app, where "this computer" is a phone. */
export const PHONE_APP = !!globalThis.FlagtuneApp;

const DICTS = { 'pt-BR': ptBR };
const KEY = 'flagtune.language';
/** What the person picked: '' follows the device. */
export const chosenLanguage = () => { if (!globalThis.document) return ''; try { return localStorage.getItem(KEY) || ''; } catch { return ''; } };
export function chooseLanguage(code) {
  try { if (code) localStorage.setItem(KEY, code); else localStorage.removeItem(KEY); } catch {}
  location.reload();
}
export const lang = !globalThis.document ? 'en' : chosenLanguage() || ((navigator.languages?.[0] || navigator.language || 'en').toLowerCase().startsWith('pt') ? 'pt-BR' : 'en');
/** For Intl: dates and numbers written the way the interface language writes them. */
export const locale = lang === 'pt-BR' ? 'pt-BR' : 'en-US';
const dict = DICTS[lang] || null;

const onPhone = text => !PHONE_APP ? text : lang === 'pt-BR'
  ? text.replace(/\bcomputador\b/g, 'celular').replace(/\bnesta máquina\b/g, 'neste celular').replace(/\besta máquina\b/g, 'este celular').replace(/\ba sua máquina\b/g, 'o seu celular').replace(/\b([Ss])ua máquina\b/g, '$1eu celular')
    .replace(/\bplaca de vídeo\b/g, 'GPU')
  : text.replace(/\b(this|your) (?:computer|machine)\b/gi, '$1 phone');
const fill = (text, values) => onPhone(text).replace(/\{(\d+)\}/g, (_, i) => values[i] ?? '');
/** Look a key up; the space around it is layout, not text. */
function find(key) {
  if (Object.hasOwn(dict, key)) return dict[key];
  const bare = key.trim();
  return bare && bare !== key && Object.hasOwn(dict, bare) ? key.replace(bare, () => dict[bare]) : null;
}
export function tx(strings, ...values) {
  const key = strings.reduce((all, s, i) => all + `{${i - 1}}` + s);
  return fill((dict && find(key)) ?? key, values);
}

/** Text made elsewhere (the server's messages): whole sentences, with or without values in them. */
let patterns = null;
export function tr(text) {
  if (typeof text !== 'string' || !text) return text;
  if (!dict) return onPhone(text);
  const known = find(text);
  if (known != null) return onPhone(known);
  // Only sentences: a pattern such as "{0} fits" would match anything.
  patterns ||= Object.keys(dict).filter(k => /\{\d\}/.test(k) && k.replace(/\{\d\}/g, '').length > 12)
    .map(k => [new RegExp('^' + k.replace(/[.*+?^$()|[\]\\]/g, '\\$&').replace(/\{\d\}/g, '([^]+?)') + '$'), dict[k]]);
  for (const [re, to] of patterns) { const m = re.exec(text); if (m) return fill(to, m.slice(1)); }
  return onPhone(text);
}

/** The text already in the page's own HTML. Runs once, before anything else is drawn in it. */
function translatePage() {
  document.documentElement.lang = lang;
  if (!dict && !PHONE_APP) return;
  const say = text => { const to = dict ? find(text) : text; return to == null ? null : onPhone(to); };
  document.title = tr(document.title);
  for (const el of document.querySelectorAll('body *:not(script):not(style):not(svg):not(svg *)')) {
    for (const a of ['title', 'aria-label', 'placeholder', 'alt']) if (el.hasAttribute(a)) el.setAttribute(a, say(el.getAttribute(a)) ?? el.getAttribute(a));
    if (el.closest('[translate=no]')) continue;
    const whole = dict && el.children.length ? say(el.innerHTML.trim()) : null;
    if (whole != null) { el.innerHTML = whole; continue; }
    for (const node of el.childNodes) if (node.nodeType === 3 && node.data.trim()) node.data = say(node.data) ?? node.data;
  }
}
if (globalThis.document) translatePage();

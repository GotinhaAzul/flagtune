// Talking to the local model: one streaming call, shared by Chat and Tools.

import { PHONE_APP, tr, tx } from './i18n.js';

// A phone writes slowly: spend it on the answer, not on a minute of thinking first.
export const STRAIGHT = PHONE_APP ? { chat_template_kwargs: { enable_thinking: false } } : {};

/** Read a text/event-stream body frame by frame; return false from onFrame to stop. */
export async function readSSE(res, onFrame) {
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true }).replace(/\r\n/g, '\n');
    let idx;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
      const f = { id: null, event: 'message', data: '' };
      for (const line of chunk.split('\n')) {
        if (line.startsWith('id:')) f.id = line.slice(3).trim();
        else if (line.startsWith('event:')) f.event = line.slice(6).trim();
        else if (line.startsWith('data:')) f.data += line.slice(5).trim();
      }
      if (f.data && onFrame(f) === false) { reader.cancel().catch(() => {}); return; }
    }
  }
}

function plainError(status, raw) {
  let message = raw, kind = '';
  try { const e = JSON.parse(raw).error; message = e?.message || e || raw; kind = e?.type || ''; } catch {}
  message = String(message).slice(0, 300);
  if (/exceed_context|context size|context length/i.test(kind + message)) return tx`That is more text than this model can take in at once. Shorten it, start a new chat, or use Summarize for long documents.`;
  if (/image input is not supported|mmproj/i.test(message)) return tx`This model cannot see photos.`;
  return message || tx`The model answered with an error (HTTP ${status}).`;
}

/** Some models write their reasoning inside the answer. Split it out, even half-written. */
export function splitThinking(text) {
  const m = /^\s*<think>([\s\S]*?)(?:<\/think>\s*|$)/i.exec(text);
  return m ? { reasoning: m[1].trim(), answer: text.slice(m[0].length) } : { reasoning: '', answer: text };
}

/** Stream one answer. onText(answer, reasoning) gets everything so far, at most once a frame. */
export async function streamChat(body, { signal, onText = () => {} } = {}) {
  const res = await fetch('/api/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal, body: JSON.stringify({ ...STRAIGHT, ...body, stream: true }),
  });
  if (!res.ok || !res.body) throw new Error(plainError(res.status, await res.text().catch(() => '')));
  let raw = '', separate = '', finish = null, pieces = 0, first = 0, failed = '', due = 0;
  const now = () => { const s = splitThinking(raw); return { answer: s.answer, reasoning: (separate + s.reasoning).trim() }; };
  const paint = () => { due = 0; const s = now(); onText(s.answer, s.reasoning); };
  try {
    await readSSE(res, f => {
      if (f.data === '[DONE]') return false;
      let d; try { d = JSON.parse(f.data); } catch { return; }
      if (d.error) { failed = plainError(500, f.data); return false; }
      const choice = d.choices?.[0] || {};
      const text = choice.delta?.content || '', thought = choice.delta?.reasoning_content || '';
      if (choice.finish_reason) finish = choice.finish_reason;
      if (!text && !thought) return;
      if (!pieces++) first = performance.now();
      raw += text; separate += thought;
      // A timer, not a frame callback: a hidden tab still finishes its answer.
      due ||= setTimeout(paint, 40);
    });
  } catch (e) {
    // Hand over what arrived before the stop or the lost connection.
    e.partial = now(); throw e;
  } finally { clearTimeout(due); }
  if (failed) { const e = new Error(failed); e.partial = now(); throw e; }
  const out = now();
  onText(out.answer, out.reasoning);
  const secs = (performance.now() - first) / 1000;
  return { ...out, finish, speed: pieces > 8 && secs > 0 ? pieces / secs : 0 };
}

/** A cautious token estimate that also holds for scripts without spaces. */
export function tokensIn(text) {
  let wide = 0;
  for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) > 0x2e7f) wide++;
  return Math.ceil((text.length - wide) / 3.2 + wide);
}

/** Cut a long text into parts of at most `limit` tokens, at paragraph or sentence ends. */
export function split(text, limit) {
  const max = Math.max(200, Math.floor(limit * 3.2 * Math.min(1, text.length / 3.2 / tokensIn(text) || 1)));
  const parts = [];
  let rest = text.trim();
  while (rest.length > max) {
    const head = rest.slice(0, max);
    const at = [head.lastIndexOf('\n\n'), head.lastIndexOf('\n'), Math.max(head.lastIndexOf('. '), head.lastIndexOf('? '), head.lastIndexOf('! '), head.lastIndexOf('。')) + 1, head.lastIndexOf(' ')]
      .find(i => i > max * .5) || max;
    parts.push(rest.slice(0, at).trim());
    rest = rest.slice(at).trim();
  }
  if (rest) parts.push(rest);
  return parts;
}

// node tests/work_model_queue.mjs — the Work model queue never runs two
// requests at once, lets yours preempt background helpers, and keeps order.
import assert from 'node:assert/strict';
import { createModelQueue, ModelBusy } from '../web/work/model.js';

let inFlight = 0, peak = 0;
const order = [];
globalThis.fetch = async (_url, { body, signal }) => {
  const { messages } = JSON.parse(body);
  const label = messages[0].content;
  inFlight++; peak = Math.max(peak, inFlight);
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(resolve, label.startsWith('slow') ? 200 : 20);
      signal.addEventListener('abort', () => { clearTimeout(timer); reject(new DOMException('Aborted', 'AbortError')); });
    });
    order.push(label);
    return { ok: true, json: async () => ({ choices: [{ message: { content: `<think>x</think>${label}!` } }] }) };
  } finally { inFlight--; }
};
const queue = createModelQueue({ status: async () => ({ ok: true, model: 'm' }) });
const ask = (label, options) => queue.complete([{ role: 'user', content: label }], options);

// A background helper gives way to your request.
const helper = ask('slow helper', { background: true });
await new Promise(r => setTimeout(r, 10));
const mine = ask('mine');
await assert.rejects(helper, ModelBusy);
assert.equal(await mine, 'mine!');
// Background helpers never queue behind other work.
const a = ask('slow a');
await assert.rejects(ask('helper', { background: true }), ModelBusy);
// Your requests run in order, one at a time.
const results = await Promise.all([a, ask('b'), ask('c')]);
assert.deepEqual(results, ['slow a!', 'b!', 'c!']);
assert.deepEqual(order, ['mine', 'slow a', 'b', 'c']);
assert.equal(peak, 1);
assert.ok(queue.idle());
// A failure doesn't jam the queue.
globalThis.fetch = async () => ({ ok: false, json: async () => ({ error: 'boom' }) });
await assert.rejects(ask('x'), /boom/);
globalThis.fetch = async () => ({ ok: true, json: async () => ({ choices: [{ message: { content: 'ok' } }] }) });
assert.equal(await ask('y'), 'ok');
console.log('Work model queue passed: one at a time, ordered, background preempted and never queued.');

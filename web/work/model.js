// One local model serves every Work request, one at a time. What you ask for
// waits its turn; background helpers (autocomplete, quiet suggestions) never
// queue, step aside as soon as you ask for something, and never show errors.
export class ModelBusy extends Error {
  constructor() { super('The local model is busy.'); this.name = 'ModelBusy'; }
}

export function createModelQueue({ status, onChange = () => {} }) {
  let current = null;
  let tail = Promise.resolve();
  let waiting = 0;
  const changed = () => onChange({ busy: !!current, background: current?.background || false, waiting });

  async function request(job, messages, { maxTokens, active, params }) {
    const chosen = active || await status();
    if (!chosen.ok || !chosen.model) throw new Error('Start a model in Flagtune, then return to Work.');
    const signals = [job.controller.signal, AbortSignal.timeout(job.background ? 30000 : 120000)];
    if (job.signal) signals.push(job.signal);
    const android = Boolean(globalThis.FlagtuneWork);
    const res = await fetch('/api/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.any(signals),
      body: JSON.stringify({ ...params, model: chosen.model, stream: android, max_tokens: maxTokens, messages }),
    });
    if (android && res.ok) {
      let answer = '', done = false;
      for (const line of (await res.text()).split('\n')) {
        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6);
        if (data === '[DONE]') { done = true; break; }
        answer += JSON.parse(data).choices?.[0]?.delta?.content || '';
      }
      if (!done || !answer.trim()) throw new Error('The local model response did not finish.');
      return answer.replace(/^\s*<think>[\s\S]*?<\/think>\s*/i, '').trim();
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error?.message || data.error || 'The local model failed.');
    const answer = data.choices?.[0]?.message?.content;
    if (typeof answer !== 'string' || !answer.trim()) throw new Error('The local model returned no text. Try again.');
    // Small reasoning models sometimes leak their scratchpad into content.
    return answer.replace(/^\s*<think>[\s\S]*?<\/think>\s*/i, '').trim();
  }

  function complete(messages, { maxTokens = 640, active, background = false, signal, params = {} } = {}) {
    if (signal?.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
    const job = { background, signal, controller: new AbortController() };
    if (background) {
      if (current || waiting) return Promise.reject(new ModelBusy());
      return run(job, messages, { maxTokens, active, params });
    }
    // Your request preempts a background helper instead of waiting behind it.
    if (current?.background) current.controller.abort();
    waiting++;
    changed();
    const turn = tail.then(() => { waiting--; return run(job, messages, { maxTokens, active, params }); });
    tail = turn.catch(() => {});
    return turn;
  }

  async function run(job, messages, options) {
    // A background job may still be unwinding after being aborted.
    while (current) await current.done;
    let finish;
    job.done = new Promise(resolve => { finish = resolve; });
    current = job;
    changed();
    try {
      return await request(job, messages, options);
    } catch (error) {
      if (job.background && job.controller.signal.aborted) throw new ModelBusy();
      throw error;
    } finally {
      current = null;
      finish();
      changed();
    }
  }

  return { complete, idle: () => !current && !waiting };
}

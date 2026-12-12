/* Android WebView transport. Keep all inference and downloads on the native side. */
(() => {
  'use strict';
  const native = window.FlagtuneNative;
  if (!native) return;
  const assetFetch = window.fetch.bind(window);
  const pending = new Map();
  const sources = new Map();
  const encoder = new TextEncoder();
  let sequence = 0;
  const session = crypto.randomUUID();
  const terminal = new Set(['done', 'error', 'cancelled']);
  const abortError = () => new DOMException('Aborted', 'AbortError');
  function apiPath(value) {
    const url = new URL(value, location.href);
    if (url.origin !== location.origin || url.protocol !== location.protocol || !url.pathname.startsWith('/api/'))
      throw new TypeError('Only the local Android API is available');
    return url.pathname + url.search;
  }
  function finish(p) {
    pending.delete(p.id);
    p.signal?.removeEventListener('abort', p.abort);
  }
  function stream(p, status) {
    p.started = true;
    const body = new ReadableStream({
      start(controller) { p.writer = controller; },
      cancel() { p.abort(); },
    });
    p.resolve(new Response(body, { status, headers: { 'Content-Type': 'text/event-stream; charset=utf-8' } }));
  }
  window.fetch = async (input, init = {}) => {
    const address = typeof input === 'string' || input instanceof URL ? input : input.url;
    const url = new URL(address, location.href);
    if (url.origin === location.origin && !url.search &&
        /^\/(?:work\/vendor\/|work-file\/[a-f0-9-]{36}$)/.test(url.pathname)) return assetFetch(input, init);
    const path = apiPath(address);
    const method = (init.method || input.method || 'GET').toUpperCase();
    const signal = init.signal || input.signal;
    const body = init.body ?? (input instanceof Request && input.body ? await input.text() : '');
    if (signal?.aborted) throw abortError();
    return new Promise((resolve, reject) => {
      const id = session + ":" + (++sequence);
      const p = { id, signal, resolve, reject, chat: path === '/api/chat/completions', started: false };
      p.abort = () => {
        if (!pending.has(id)) return;
        finish(p);
        try { native.abort(id); } finally {
          if (p.started) p.writer.error(abortError());
          else reject(abortError());
        }
      };
      pending.set(id, p);
      signal?.addEventListener('abort', p.abort, { once: true });
      try { native.request(id, path, method, String(body)); }
      catch (e) { finish(p); reject(e); }
    });
  };
  class AndroidEvents extends EventTarget {
    constructor(url) {
      super();
      this.url = apiPath(url);
      if (!/^\/api\/jobs\/[^/?]+\/events$/.test(this.url)) throw new TypeError('Unsupported event stream');
      this.onmessage = this.onerror = this.onopen = null;
      this.readyState = 0;
      this.last = null;
      if (!sources.has(this.url)) sources.set(this.url, new Set());
      sources.get(this.url).add(this);
      this.timer = setTimeout(() => this.poll(), 0);
    }
    emit(name, data) {
      if (this.readyState === 2) return;
      if (name === 'end') { this.dispatchEvent(new Event('end')); this.close(); return; }
      if (name === 'progress' || name === 'message') {
        const payload = JSON.stringify(data);
        if (name === 'progress' && payload === this.last) return;
        this.last = payload;
        const event = new MessageEvent(name, { data: payload });
        this.dispatchEvent(event);
        if (name === 'message') this.onmessage?.(event);
        if (terminal.has(data?.stage)) this.emit('end');
      }
    }
    async poll() {
      if (this.readyState === 2) return;
      try {
        const res = await fetch(this.url.slice(0, -'/events'.length));
        if (!res.ok) throw new Error('Job status is unavailable');
        const data = await res.json();
        if (this.readyState === 2) return;
        if (this.readyState === 0) {
          this.readyState = 1;
          const event = new Event('open'); this.dispatchEvent(event); this.onopen?.(event);
        }
        this.emit('progress', data);
      } catch {
        if (this.readyState !== 2) {
          this.readyState = 0;
          const event = new Event('error');
          this.dispatchEvent(event); this.onerror?.(event);
        }
      } finally {
        if (this.readyState !== 2) this.timer = setTimeout(() => this.poll(), 800);
      }
    }
    close() {
      this.readyState = 2;
      clearTimeout(this.timer);
      const entries = sources.get(this.url);
      entries?.delete(this);
      if (entries?.size === 0) sources.delete(this.url);
    }
  }
  Object.assign(AndroidEvents, { CONNECTING: 0, OPEN: 1, CLOSED: 2 });
  window.EventSource = AndroidEvents;
  window.FlagtuneAndroid = Object.freeze({
    result(id, status, payload) {
      const p = pending.get(String(id));
      if (!p) return;
      const code = Number(status);
      if (p.chat && code >= 200 && code < 300) {
        if (!p.started) stream(p, code);
        return;
      }
      finish(p);
      if (p.started) p.writer.error(new Error(payload?.error || 'Chat failed'));
      else p.resolve(new Response([204, 205, 304].includes(code) ? null : JSON.stringify(payload ?? {}), {
        status: code, headers: { 'Content-Type': 'application/json' },
      }));
    },
    chunk(id, data) {
      const p = pending.get(String(id));
      if (!p || !p.chat) return;
      if (!p.started) stream(p, 200);
      if (data === null) {
        p.writer.enqueue(encoder.encode('data: [DONE]\n\n'));
        p.writer.close();
        finish(p);
      } else {
        p.writer.enqueue(encoder.encode('data: ' + JSON.stringify(data) + '\n\n'));
      }
    },
    event(path, name, data) {
      for (const source of sources.get(path) || []) source.emit(name, data);
      window.dispatchEvent(new CustomEvent('flagtune:state', { detail: { path, name, data } }));
    },
    imported(data) { window.dispatchEvent(new CustomEvent('flagtune:imported', { detail: data })); },
    saved(data) { window.dispatchEvent(new CustomEvent('flagtune:saved', { detail: data })); },
    pickFile() { native.pickFile(); },
  });
  document.addEventListener('click', event => {
    const link = event.target.closest('a[download][href]');
    if (!link) return;
    event.preventDefault();
    let path;
    try { path = apiPath(link.href); } catch { return; }
    if (/^\/api\/models\/[^/?]+(?:\/export\/(?:run\.sh|Modelfile|profile\.json)|\.tar)$/.test(path)) native.save(path);
  });
})();

// Inside the Android app (android/): what a WebView leaves to its shell.
// `FlagtuneApp` is the shell's side; anywhere else this file does nothing.
(() => {
  const app = window.FlagtuneApp;
  if (!app) return;
  document.documentElement.classList.add('phone-app');

  // --- saving: a WebView cannot download what the page made itself
  const made = new Map(), { createObjectURL, revokeObjectURL } = URL;
  URL.createObjectURL = thing => { const url = createObjectURL.call(URL, thing); if (thing instanceof Blob) made.set(url, thing); return url; };
  URL.revokeObjectURL = url => { made.delete(url); revokeObjectURL.call(URL, url); };
  const base64 = blob => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
  async function save(link) {
    const known = made.get(link.href); // before the page revokes it
    let id = '';
    try {
      const blob = known || await fetch(link.href).then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.blob(); });
      const name = link.download || decodeURIComponent(new URL(link.href).pathname.split('/').pop()) || 'file';
      id = app.saveStart(name, blob.type.split(';')[0]);
      const step = 3 << 19; // a multiple of 3, so the pieces join
      for (let at = 0; id && at < blob.size; at += step) if (!app.savePart(id, await base64(blob.slice(at, at + step)))) id = '';
    } catch { if (id) app.saveEnd(id, false); id = ''; }
    app.saveEnd(id, !!id);
  }
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () { if (this.hasAttribute('download')) void save(this); else click.call(this); };
  document.addEventListener('click', e => {
    const link = e.target.closest?.('a[download]');
    if (link && e.isTrusted) { e.preventDefault(); void save(link); }
  }, true);

  // --- reading aloud, with the voices of the phone
  if (!('speechSynthesis' in window)) {
    let current = null;
    window.SpeechSynthesisUtterance = function (text) { this.text = text; this.lang = ''; };
    window.speechSynthesis = {
      getVoices: () => [],
      speak(u) { current = u; app.speak(u.text, u.lang); },
      cancel() { current = null; app.speak('', ''); },
    };
    window.flagtuneSpoken = ok => { const u = current; current = null; (ok ? u?.onend : u?.onerror)?.(); };
  }

  // --- the system bars wear the page's color
  const bars = () => app.bars(document.querySelector('meta[name=theme-color]')?.content || '');
  new MutationObserver(bars).observe(document.head, { subtree: true, attributes: true, attributeFilter: ['content'] });
  bars();
})();

// The Android app on a connected phone or emulator: node tests/android_smoke.mjs
// Needs adb and a debug build installed (android/build.sh debug). It works
// without a model, but checks more with a tuned one: that a killed engine leaves
// no second copy of it in memory. It leaves the app's chats and models alone.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

const APP = 'io.github.gotinhaazul.flagtune';
const adb = (...args) => execFileSync('adb', args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }).trim();
const sleep = ms => new Promise(done => setTimeout(done, ms));
async function until(what, check, ms = 25000) {
  for (const end = Date.now() + ms; ;) {
    let got, why = '';
    try { got = await check(); } catch (e) { why = e.message; }
    if (got) return got;
    if (Date.now() > end) throw new Error(`timed out: ${what} ${why}`);
    await sleep(300);
  }
}
const start = (...extra) => adb('shell', 'am', 'start', '-W', '-n', `${APP}/.MainActivity`, ...extra);

const forwards = [];
const forward = to => { const port = adb('forward', 'tcp:0', to); forwards.push(port); return port; };
let ws, calls = 0;
const waiting = new Map();
/** The page's DevTools: `page('code')` runs it in the WebView. */
async function attach() {
  ws?.close();
  const pid = adb('shell', 'pidof', APP), port = forward(`localabstract:webview_devtools_remote_${pid}`);
  const target = await until('the page', async () => (await (await fetch(`http://localhost:${port}/json`)).json()).find(p => p.type === 'page' && p.url.startsWith('http')));
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
  ws.onmessage = e => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m); waiting.delete(m.id); };
  await until('the app to boot', () => page('return !!window.flagtuneBack && document.querySelector("#topStatus").innerText.length > 1'));
  return target.url;
}
async function page(code) {
  const id = ++calls;
  const got = new Promise(done => waiting.set(id, done));
  ws.send(JSON.stringify({ id, method: 'Runtime.evaluate', params: { expression: `(async () => { ${code} })()`, awaitPromise: true, returnByValue: true, userGesture: true } }));
  const { result } = await got;
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  return result.result.value;
}

const saved = `flagtune smoke ${process.pid}.txt`;
try {
  adb('shell', 'am', 'force-stop', APP);
  start();
  const url = new URL(await until('the WebView', attach));

  // Another app on the phone: the port is open to it, the answers are not.
  const outside = `http://localhost:${forward(`tcp:${url.port}`)}`;
  for (const path of ['/', '/health', '/api/state', '/api/chats', '/v1/models']) {
    assert.equal((await fetch(outside + path)).status, 403, path);
    assert.equal((await fetch(outside + path, { headers: { Cookie: 'flagtune_app=guess' } })).status, 403, path);
  }
  const state = await page('return await (await fetch("/api/state")).json()');
  assert.equal(state.phone_app, true);
  assert.equal(state.llama.ok, true, 'llama.cpp is in the APK');

  // Phone words, nothing that belongs on a computer, nothing off the edge.
  for (const view of ['settings', 'tools', 'models', 'models/add']) {
    const seen = await page(`location.hash = '#/${view}'; await new Promise(r => setTimeout(r, 400));
      return { text: document.body.innerText, wide: document.documentElement.scrollWidth - innerWidth }`);
    assert.doesNotMatch(seen.text, /computer|computador|\ba seu celular|Use in other apps|Usar em outros apps/i, view);
    assert.ok(seen.wide <= 0, `${view} is ${seen.wide}px too wide`);
  }

  // Suggestions while typing cost battery: off until someone turns them on.
  assert.equal(await page(`const key = 'work.autocomplete', kept = localStorage.getItem(key);
    localStorage.removeItem(key);
    try {
      const { mountWrite } = await import('/work/write.js?smoke=' + Date.now()), { blankDocx, openDocx } = await import('/work/docx.js');
      const root = document.createElement('div');
      mountWrite(root, { model: await openDocx(await blankDocx()), complete: async () => '', idle: () => true });
      return root.querySelector('.write-ghost-toggle input').checked;
    } finally { if (kept !== null) localStorage.setItem(key, kept); }`), false);

  // A file the page makes ends up in Downloads, whole.
  await page(`const a = document.createElement('a'), url = URL.createObjectURL(new Blob(['olá '.repeat(500000)], { type: 'text/plain' }));
    a.href = url; a.download = ${JSON.stringify(saved)}; a.click(); URL.revokeObjectURL(url);`);
  await until('the saved file', () => adb('shell', `stat -c %s '/sdcard/Download/${saved}'`) === String(5 * 500000));

  // The same name again, after a file manager removed the first without telling Android.
  adb('shell', `rm '/sdcard/Download/${saved}'`);
  await page(`const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(['again'])); a.download = ${JSON.stringify(saved)}; a.click();`);
  await until('the second file', () => adb('shell', `cat '/sdcard/Download/flagtune smoke ${process.pid}'*`) === 'again');

  // Text shared from another app is a draft, not a message. Back closes the drawer first.
  start('-a', 'android.intent.action.SEND', '-t', 'text/plain', '--es', 'android.intent.extra.TEXT', 'shared-by-smoke');
  await until('the draft', () => page('return document.querySelector("#input").value === "shared-by-smoke"'));
  assert.equal(await page('return document.querySelectorAll(".msg").length'), 0);
  await page('document.querySelector("#sideOpen").click()');
  adb('shell', 'input', 'keyevent', 'BACK');
  await until('the drawer to close', () => page('return !document.body.classList.contains("drawer")'));
  await page('const i = document.querySelector("#input"); i.value = ""; i.dispatchEvent(new Event("input"))');

  // Android may stop the engine by itself; the app brings it back with the page.
  const pids = name => adb('shell', `ps -A -o PID,NAME | grep ${name} || true`).split('\n').filter(Boolean).map(l => l.trim().split(/\s+/)[0]);
  const engine = () => pids('libflagtune')[0];
  const model = state.installed.filter(m => m.tuned && m.complete).sort((a, b) => a.bytes_total - b.bytes_total)[0]?.id;
  if (model) {
    await page(`await fetch('/api/models/${model}/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })`);
    await until('the model', () => page('return (await (await fetch("/api/state")).json()).running.state === "running"'), 90000);
    assert.equal(pids('libllama-server').length, 1);
  }
  await sleep(Math.max(0, 16000 - performance.now()));
  const before = engine();
  adb('shell', 'run-as', APP, 'kill', '-9', before);
  await until('a new engine', () => { const now = engine(); return now && now !== before; });
  await until('the page again', attach);
  assert.equal((await page('return await (await fetch("/api/state")).json()')).phone_app, true);
  assert.deepEqual(pids('libllama-server'), [], 'the old model is still in memory');
  console.log(`Android app passed: secret, phone wording, saving, sharing, back and recovery (${model ? `with ${model} loaded` : 'without a model'}).`);
} finally {
  ws?.close();
  try { adb('shell', `rm -f '/sdcard/Download/flagtune smoke ${process.pid}'*`); } catch {}
  for (const port of forwards) try { adb('forward', '--remove', `tcp:${port}`); } catch {}
}

// The Write editor for DOCX. The page is a contenteditable surface whose
// direct children map to document blocks (see docx.js). The local model
// helps two quiet ways: ghost text after a pause (Tab accepts), and a small
// bar on selected text that proposes a rewrite you accept or reject.
import { PHONE_APP, tr, tx } from '../app/i18n.js';
import { STYLE_LABELS, documentText, openDocx, renderBlock, serializeDocx, visibleText } from '/work/docx.js';
import { QUICK, REWRITES, cleanContinuation, cleanReply, continuationMessages, rewriteMessages, wordDiff } from '/work/assist.js';
import { ModelBusy } from '/work/model.js';

const GHOST_DELAY = 900;
const MAX_REWRITE = 4000;
let autocomplete = !PHONE_APP; // on a phone, only when asked: it costs battery
try { autocomplete = (localStorage.getItem('work.autocomplete') ?? (PHONE_APP ? 'off' : 'on')) !== 'off'; } catch { /* storage may be blocked */ }

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

export function documentContext(model, { scope } = {}) {
  if (model.live) return model.live(scope);
  return documentText(model);
}

export function mountWrite(root, options) {
  const { model, beforeSave, onSave, onUndo, complete, idle, editableOriginal } = options;
  const writable = !model.readOnlyReason;
  const abort = new AbortController();
  const listen = (node, event, fn, opts = {}) => node.addEventListener(event, fn, { ...opts, signal: abort.signal });
  let busy = false, destroyed = false, version = 0, ghostTimer = 0, ghostRequest = null, assistRun = 0;
  let undoAvailable = !!options.canUndo;

  const wrap = el('div', { class: 'work-write' });
  const toolbar = el('div', { class: 'write-toolbar', role: 'toolbar', 'aria-label': tx`Document formatting` });
  const status = el('p', { class: 'write-status', role: 'status' }, model.readOnlyReason || (model.dirty ? tx`Unsaved changes` : ''));
  const scroller = el('div', { class: 'write-scroll' });
  const page = el('div', { class: 'write-page', role: 'textbox', 'aria-multiline': 'true', 'aria-label': tx`Document text`, spellcheck: 'true' });
  scroller.append(page);
  wrap.append(toolbar, status, scroller);

  const button = (label, action, attrs = {}) => {
    const b = el('button', { type: 'button', ...attrs }, label);
    listen(b, 'click', () => Promise.resolve().then(action).catch(report));
    // Keep the text selection when a toolbar button is pressed.
    listen(b, 'mousedown', e => { if (!attrs['data-keep-focus']) e.preventDefault(); });
    toolbar.append(b);
    return b;
  };
  const report = error => { if (!destroyed && !(error instanceof ModelBusy)) say(tr(error?.message || String(error)), true); };
  function say(text, bad = false) { status.textContent = text; status.classList.toggle('bad', bad); }

  const saveButton = writable && editableOriginal ? button(tx`Save`, () => save(false), { title: tx`Save to the original (Ctrl+S)` }) : null;
  const downloadButton = button(tx`Download`, () => save(true));
  const undoSave = writable && editableOriginal ? button(tx`Undo save`, async () => {
    busy = true; update();
    try { await onUndo?.(); } finally { busy = false; if (!destroyed) update(); }
  }) : null;
  let styleSelect, boldButton, italicButton, underlineButton, bulletButton, numberButton, ghostToggle;
  if (writable) {
    toolbar.append(el('span', { class: 'write-sep', 'aria-hidden': 'true' }));
    styleSelect = el('select', { 'aria-label': tx`Paragraph style` });
    for (const [value, label] of Object.entries(STYLE_LABELS)) styleSelect.append(el('option', { value }, label));
    listen(styleSelect, 'change', () => { setBlocks(b => { if (styleSelect.value) b.dataset.style = styleSelect.value; else delete b.dataset.style; }); page.focus(); });
    toolbar.append(styleSelect);
    boldButton = button('B', () => format('bold'), { 'aria-label': tx`Bold`, title: tx`Bold (Ctrl+B)`, class: 'write-b' });
    italicButton = button('I', () => format('italic'), { 'aria-label': tx`Italic`, title: tx`Italic (Ctrl+I)`, class: 'write-i' });
    underlineButton = button('U', () => format('underline'), { 'aria-label': tx`Underline`, title: tx`Underline (Ctrl+U)`, class: 'write-u' });
    bulletButton = button(tx`• List`, () => toggleList('bullet'), { 'aria-label': tx`Bulleted list` });
    numberButton = button(tx`1. List`, () => toggleList('number'), { 'aria-label': tx`Numbered list` });
    toolbar.append(el('span', { class: 'write-sep', 'aria-hidden': 'true' }));
    const label = el('label', { class: 'write-ghost-toggle', title: tx`After a short pause, the local model suggests how the sentence could go on. Press Tab to accept.` });
    ghostToggle = el('input', { type: 'checkbox' });
    ghostToggle.checked = autocomplete;
    label.append(ghostToggle, document.createTextNode(tx` Suggest as I type`));
    listen(ghostToggle, 'change', () => {
      autocomplete = ghostToggle.checked;
      try { localStorage.setItem('work.autocomplete', autocomplete ? 'on' : 'off'); } catch { /* optional */ }
      if (!autocomplete) clearGhost();
    });
    toolbar.append(label);
  }

  // Floating assistant for selected text.
  const assist = el('div', { class: 'write-assist', role: 'dialog', 'aria-label': tx`Rewrite selected text`, hidden: '' });
  const assistBar = el('form', { class: 'write-assist-bar' });
  for (const [kind, { label }] of Object.entries(REWRITES)) {
    const b = el('button', { type: 'button', 'data-kind': kind }, label);
    listen(b, 'mousedown', e => e.preventDefault());
    listen(b, 'click', () => void rewrite(kind));
    assistBar.append(b);
  }
  const ask = el('input', { type: 'text', placeholder: tx`Ask…`, 'aria-label': tx`Instruction for the selected text`, maxlength: '300' });
  const go = el('button', { type: 'submit', class: 'pri', 'aria-label': tx`Rewrite with this instruction` }, '↑');
  assistBar.append(ask, go);
  listen(assistBar, 'submit', e => { e.preventDefault(); if (ask.value.trim()) void rewrite('custom', ask.value.trim()); });
  const card = el('div', { class: 'write-suggestion', hidden: '' });
  const diff = el('p', { class: 'write-diff', 'aria-live': 'polite' });
  const actions = el('div', { class: 'write-suggestion-actions' });
  const accept = el('button', { type: 'button', class: 'pri' }, tx`Accept`);
  const reject = el('button', { type: 'button' }, tx`Reject`);
  const retry = el('button', { type: 'button' }, tx`Try again`);
  actions.append(accept, reject, retry);
  card.append(diff, actions);
  assist.append(assistBar, card);
  for (const b of [accept, reject, retry]) listen(b, 'mousedown', e => e.preventDefault());
  wrap.append(assist);
  root.replaceChildren(wrap);

  // ---- Content ----
  const snapshots = model.snapshots ||= new Map();
  if (model.draft != null) {
    page.innerHTML = model.draft;
  } else {
    model.urls ||= [];
    model.blocks.forEach((block, i) => {
      const node = renderBlock(block, i, model, model.urls);
      if (!node) return;
      page.append(node);
      snapshots.set(i, node.outerHTML);
    });
    if (!page.children.length) page.append(el('p', {}, '')), page.lastChild.append(el('br'));
  }
  page.contentEditable = writable ? 'true' : 'false';
  try { document.execCommand('defaultParagraphSeparator', false, 'p'); document.execCommand('styleWithCSS', false, false); } catch { /* old engines */ }
  model.live = scope => {
    if (scope === 'page') {
      const selected = currentRange();
      const text = selected && !selected.collapsed ? selected.toString() : currentBlock() ? visibleText(currentBlock()) : '';
      if (text.trim()) return text;
    }
    return documentText(model, page);
  };

  function update() {
    if (saveButton) saveButton.disabled = busy || !model.dirty;
    downloadButton.disabled = busy;
    if (undoSave) { undoSave.hidden = !undoAvailable; undoSave.disabled = busy; }
  }
  update();

  function markDirty() {
    version++;
    if (!model.dirty) { model.dirty = true; say(tx`Unsaved changes`); }
    update();
  }

  function currentRange() {
    const selection = getSelection();
    if (!selection.rangeCount) return null;
    const range = selection.getRangeAt(0);
    return page.contains(range.commonAncestorContainer) ? range : null;
  }
  function blockOf(node) {
    while (node && node.parentNode !== page) node = node.parentNode;
    return node?.nodeType === 1 ? node : null;
  }
  function currentBlock() { const r = currentRange(); return r && blockOf(r.startContainer); }
  function selectedBlocks() {
    const range = currentRange();
    if (!range) return [];
    const first = blockOf(range.startContainer), last = blockOf(range.endContainer);
    const out = [];
    for (let b = first; b; b = b.nextElementSibling) { out.push(b); if (b === last) break; }
    return out.filter(b => b.isContentEditable !== false && !b.classList.contains('doc-locked') && b.getAttribute('contenteditable') !== 'false');
  }
  function setBlocks(change) {
    const blocks = selectedBlocks();
    if (!blocks.length) return;
    blocks.forEach(change);
    markDirty();
    syncToolbar();
  }
  function toggleList(kind) {
    const blocks = selectedBlocks();
    const all = blocks.length && blocks.every(b => b.dataset.list === kind);
    setBlocks(b => { if (all) delete b.dataset.list; else b.dataset.list = kind; });
  }
  function format(command) {
    page.focus();
    document.execCommand(command);
    syncToolbar();
  }
  function syncToolbar() {
    if (!writable) return;
    const block = currentBlock();
    styleSelect.value = block?.dataset.style || '';
    const state = cmd => { try { return document.queryCommandState(cmd); } catch { return false; } };
    boldButton.setAttribute('aria-pressed', String(state('bold')));
    italicButton.setAttribute('aria-pressed', String(state('italic')));
    underlineButton.setAttribute('aria-pressed', String(state('underline')));
    bulletButton.setAttribute('aria-pressed', String(block?.dataset.list === 'bullet'));
    numberButton.setAttribute('aria-pressed', String(block?.dataset.list === 'number'));
  }

  // ---- Editing behaviour ----
  listen(page, 'beforeinput', e => {
    clearGhost();
    if (e.inputType === 'insertParagraph') {
      const block = currentBlock();
      // Enter on an empty list item ends the list, as in Word.
      if (block?.dataset.list && !visibleText(block).trim()) {
        e.preventDefault();
        delete block.dataset.list;
        markDirty();
        syncToolbar();
      }
    }
  });
  listen(page, 'input', e => {
    if (e.inputType === 'insertParagraph') {
      const block = currentBlock(), previous = block?.previousElementSibling;
      // The paragraph after a heading is body text.
      if (block && previous?.dataset.style && !visibleText(block).trim()) delete block.dataset.style;
      // A split paragraph must not look like an untouched copy of its source.
    }
    // The browser may wrap new lines in <div>; keep blocks as paragraphs.
    for (const child of [...page.children]) {
      if (child.nodeName === 'DIV' && !child.hasAttribute('data-i') && !child.classList.length) {
        const p = el('p');
        p.append(...child.childNodes);
        child.replaceWith(p);
      }
    }
    markDirty();
    scheduleGhost();
  });
  listen(page, 'paste', e => {
    e.preventDefault();
    const text = e.clipboardData?.getData('text/plain') || '';
    insertPlain(text);
  });
  listen(page, 'drop', e => {
    e.preventDefault();
    const text = e.dataTransfer?.getData('text/plain');
    if (text) insertPlain(text);
  });
  listen(page, 'keydown', e => {
    if (e.key === 'Tab' && ghost) {
      e.preventDefault();
      const text = ghost.dataset.text;
      clearGhost();
      document.execCommand('insertText', false, text);
      return;
    }
    if (e.key === 'Escape') {
      if (ghost) { clearGhost(); e.stopPropagation(); return; }
      if (!assist.hidden) { closeAssist(); e.stopPropagation(); return; }
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      if (saveButton && !saveButton.disabled) void save(false).catch(report);
      return;
    }
    if (ghost && !['Shift', 'Control', 'Alt', 'Meta'].includes(e.key)) clearGhost();
  });
  listen(document, 'selectionchange', () => {
    if (destroyed) return;
    const range = currentRange();
    if (!range) return;
    syncToolbar();
    options.onSelection?.({ text: range.toString() });
    if (ghost && !(range.collapsed && range.endContainer === ghostAnchor?.node && range.endOffset === ghostAnchor?.offset)) clearGhost();
    if (writable) placeAssist();
  });
  listen(scroller, 'scroll', () => placeAssist(true), { passive: true });
  listen(window, 'resize', () => placeAssist(true));

  function insertPlain(text) {
    clearGhost();
    const lines = text.replace(/\r\n?/g, '\n').split('\n');
    lines.forEach((line, n) => {
      if (n) document.execCommand('insertParagraph');
      if (line) document.execCommand('insertText', false, line);
    });
  }

  // ---- Ghost text ----
  let ghost = null, ghostAnchor = null;
  function clearGhost() {
    clearTimeout(ghostTimer);
    ghostRequest?.abort();
    ghostRequest = null;
    if (ghost) { ghost.remove(); ghost = null; ghostAnchor = null; }
  }
  function scheduleGhost() {
    clearTimeout(ghostTimer);
    if (!autocomplete || !writable || !complete) return;
    ghostTimer = setTimeout(() => void suggest(), GHOST_DELAY);
  }
  async function suggest() {
    const range = currentRange();
    if (destroyed || !range || !range.collapsed || document.activeElement !== page || !idle?.()) return;
    const block = blockOf(range.startContainer);
    if (!block || block.classList.contains('doc-locked')) return;
    // Only at the end of a paragraph: text after the caret means you are editing.
    const after = range.cloneRange();
    after.setEndAfter(block.lastChild || block);
    if (after.toString().trim()) return;
    const upto = range.cloneRange();
    upto.setStartBefore(page.firstChild);
    const before = upto.toString().replace(/ /g, ' ').slice(-1200);
    if (visibleText(block).trim().length < 12 || /[.!?]\s*$/.test(before) && visibleText(block).trim().length < 3) return;
    const at = version;
    ghostRequest = new AbortController();
    const title = page.querySelector('[data-style=title]')?.textContent || '';
    let reply;
    try {
      reply = await complete(continuationMessages(before, title.slice(0, 120)), {
        background: true, maxTokens: 28, signal: ghostRequest.signal,
        params: { ...QUICK.params, temperature: 0.2, stop: ['\n'] },
      });
    } catch { return; }
    if (destroyed || at !== version || document.activeElement !== page) return;
    const now = currentRange();
    if (!now || !now.collapsed || now.endContainer !== range.endContainer || now.endOffset !== range.endOffset) return;
    const text = cleanContinuation(reply, before);
    if (!text) return;
    ghost = el('span', { class: 'doc-ghost', contenteditable: 'false', 'data-text': text, 'aria-hidden': 'true' }, text);
    ghostAnchor = { node: now.endContainer, offset: now.endOffset };
    const insert = now.cloneRange();
    insert.insertNode(ghost);
    // Keep the caret before the suggestion.
    const caret = document.createRange();
    caret.setStart(ghostAnchor.node, ghostAnchor.offset);
    caret.collapse(true);
    getSelection().removeAllRanges();
    getSelection().addRange(caret);
  }

  // ---- Selection assistant ----
  let pending = null;
  function placeAssist(onlyMove = false) {
    const range = currentRange();
    const text = range && !range.collapsed ? range.toString().trim() : '';
    if (!card.hidden) { if (onlyMove) position(pending?.range); return; }
    if (!text || text.length < 3 || !complete) { if (!onlyMove) assist.hidden = true; else if (!assist.hidden) position(range); return; }
    if (onlyMove && assist.hidden) return;
    assist.hidden = false;
    position(range);
  }
  function position(range) {
    if (!range || assist.hidden) return;
    const rect = range.getBoundingClientRect(), bounds = scroller.getBoundingClientRect();
    if (rect.bottom < bounds.top || rect.top > bounds.bottom) { assist.style.visibility = 'hidden'; return; }
    assist.style.visibility = '';
    const width = assist.offsetWidth, height = assist.offsetHeight;
    let top = rect.bottom + 8;
    if (top + height > innerHeight - 8) top = Math.max(8, rect.top - height - 8);
    assist.style.top = top + 'px';
    assist.style.left = Math.max(8, Math.min(innerWidth - width - 8, rect.left + rect.width / 2 - width / 2)) + 'px';
  }
  function closeAssist() {
    assistRun++;
    pending = null;
    card.hidden = true;
    assist.hidden = true;
    ask.value = '';
  }
  async function rewrite(kind, instruction = '') {
    const range = pending?.range && !card.hidden ? pending.range : currentRange();
    if (!range || range.collapsed) return;
    const text = range.toString();
    if (text.length > MAX_REWRITE) return showCard(tx`Select up to 4,000 characters.`, true);
    const fragment = range.cloneContents();
    if (fragment.querySelector?.('[contenteditable=false]:not(.doc-ghost), .doc-locked, .doc-table')) {
      return showCard(tx`Select text in ordinary paragraphs. Work keeps tables, links and objects as they are.`, true);
    }
    const run = ++assistRun;
    pending = { range: range.cloneRange(), text, kind, instruction, at: version };
    showCard(tx`Working locally…`);
    try {
      const reply = await complete(rewriteMessages(kind, text, instruction), { maxTokens: Math.min(900, 60 + Math.ceil(text.length / 2)), params: QUICK.params });
      if (run !== assistRun || destroyed) return;
      const suggestion = cleanReply(reply, text);
      if (!suggestion) throw new Error(tx`The local model returned no text. Try again.`);
      pending.suggestion = suggestion;
      diff.replaceChildren(...wordDiff(text, suggestion).map(part =>
        part.op === '=' ? document.createTextNode(part.text) : el(part.op === '+' ? 'ins' : 'del', {}, part.text)));
      if (suggestion === text) diff.prepend(el('strong', {}, tx`No change suggested. `));
      actions.hidden = false;
      accept.disabled = suggestion === text;
      position(pending.range);
    } catch (error) {
      if (run === assistRun) showCard(tr(error.message || String(error)), true);
    }
  }
  function showCard(message, bad = false) {
    assist.hidden = false;
    card.hidden = false;
    diff.textContent = message;
    diff.classList.toggle('bad', bad);
    actions.hidden = bad || message === 'Working locally…';
    if (bad) { actions.hidden = false; accept.disabled = true; }
    position(pending?.range || currentRange());
  }
  listen(accept, 'click', () => {
    if (!pending?.suggestion) return;
    if (pending.at !== version) { showCard(tx`The text changed. Select it again.`, true); return; }
    const selection = getSelection();
    page.focus();
    selection.removeAllRanges();
    selection.addRange(pending.range);
    const paragraphs = pending.suggestion.split(/\n+/);
    // execCommand keeps the change on the browser's undo stack (Ctrl+Z).
    paragraphs.forEach((line, n) => {
      if (n) document.execCommand('insertParagraph');
      document.execCommand('insertText', false, line);
    });
    closeAssist();
    say(tx`Suggestion applied. Ctrl+Z undoes it.`);
  });
  listen(reject, 'click', () => { closeAssist(); page.focus(); });
  listen(retry, 'click', () => { if (pending) void rewrite(pending.kind, pending.instruction); });

  // ---- Saving ----
  async function save(copy) {
    if (busy) return;
    clearGhost();
    busy = true; update();
    try {
      if (!writable || (!model.dirty && model.originalBytes)) {
        await onSave(model.originalBytes, { copy: true });
        say(writable ? tx`Document downloaded.` : tx`Original document downloaded without changes.`);
        return;
      }
      if (!copy) await beforeSave?.();
      const bytes = await serializeDocx(model, page, snapshots);
      if (bytes.length > 20 * 1024 * 1024) throw new Error(tx`The edited document exceeds the 20 MB limit.`);
      await openDocx(bytes); // Never write something Work itself cannot read back.
      await onSave(bytes, { copy });
      if (copy) say(tx`Document downloaded.`);
      else { model.dirty = false; say(tx`Saved to the original document.`); }
    } finally {
      busy = false;
      if (!destroyed) update();
    }
  }

  if (writable && matchMedia('(pointer: fine)').matches) page.focus({ preventScroll: true });
  return {
    destroy() {
      clearGhost();
      closeAssist();
      destroyed = true;
      abort.abort();
      model.draft = model.dirty ? page.innerHTML : null;
      if (!model.dirty) model.live = null;
      else { const text = documentText(model, page); model.live = () => text; }
    },
  };
}

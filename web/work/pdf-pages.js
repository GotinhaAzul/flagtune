import { tr, tx } from '../app/i18n.js';
import { MAX_PDF_BYTES } from './editor.js';

const rotate = angle => ((angle % 360) + 360) % 360;
const originalOrder = pages => Array.from({ length: pages }, (_, i) => ({ source: i + 1, rotation: 0 }));
const isUnchanged = (plan, pages) =>
  plan.length === pages && plan.every(({ source, rotation }, i) => source === i + 1 && rotate(rotation) === 0);

function refuseSignatures(pdf, lib) {
  const { PDFDict, PDFArray, PDFName } = lib;
  const name = PDFName.of;
  const readOnly = tx`Signed, certified or password-protected PDFs are read-only in Work.`;
  if (pdf.isEncrypted || pdf.catalog.has(name('Perms'))) throw new Error(readOnly);
  const acroForm = pdf.catalog.lookupMaybe(name('AcroForm'), PDFDict);
  if (acroForm?.has(name('XFA'))) throw new Error(tx`XFA forms are read-only in Work.`);
  if (acroForm?.has(name('SigFlags'))) {
    const flags = acroForm.lookup(name('SigFlags'));
    if ((flags?.asNumber?.() ?? 0) & 3) throw new Error(readOnly);
  }
  // Enumerate the indirect objects once and inspect any directly nested
  // dictionaries as well; do not follow refs and revisit the whole graph.
  const stack = pdf.context.enumerateIndirectObjects().map(([, object]) => object);
  const seen = new Set();
  while (stack.length) {
    const object = stack.pop();
    if (seen.has(object)) continue;
    seen.add(object);
    if (object instanceof PDFDict) {
      if (object.has(name('ByteRange')) ||
          object.lookup(name('Type')) === name('Sig') ||
          object.lookup(name('FT')) === name('Sig')) throw new Error(readOnly);
      for (const [, value] of object.entries()) stack.push(value);
    } else if (object instanceof PDFArray) {
      for (let i = 0; i < object.size(); i++) stack.push(object.get(i));
    }
  }
}

/**
 * Rewrites the page tree within the original PDF; surviving pages retain their
 * object references, artwork and annotations. Page removal is not redaction.
 * Plan order is the new order; source page numbers are one-based.
 */
export async function editPdfPages(bytes, plan, lib = globalThis.PDFLib) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength > MAX_PDF_BYTES) {
    throw new Error(tx`Work can edit PDFs up to 25 MB.`);
  }
  let pdf;
  try {
    pdf = await lib.PDFDocument.load(bytes, { updateMetadata: false, throwOnInvalidObject: true });
  } catch (error) {
    if ((lib.EncryptedPDFError && error instanceof lib.EncryptedPDFError) ||
        error?.message?.startsWith('Input document to `PDFDocument.load` is encrypted.')) {
      throw new Error(tx`Password-protected PDFs are read-only in Work.`);
    }
    throw error;
  }
  refuseSignatures(pdf, lib);
  const { PDFName, PDFDict } = lib;
  const name = PDFName.of;
  const pages = pdf.getPages();
  const seen = new Set();
  if (!Array.isArray(plan) || !plan.length || Array.from(plan).some(item => {
    const source = item?.source;
    if (!Number.isSafeInteger(source) || source < 1 || source > pages.length ||
        !Number.isSafeInteger(item?.rotation) || item.rotation % 90 !== 0 ||
        seen.has(source)) return true;
    seen.add(source);
    return false;
  })) {
    throw new Error(tx`The page list is invalid. Keep at least one page and use each page only once.`);
  }
  if (isUnchanged(plan, pages.length)) return bytes;

  const removed = plan.length < pages.length;
  const reordered = plan.some(({ source }, i) => i > 0 && source < plan[i - 1].source);
  const special = removed ? ['AcroForm', 'Outlines', 'Names', 'Dests', 'OpenAction', 'Threads'] : [];
  if (((removed || reordered) && ['PageLabels', 'StructTreeRoot'].some(key => pdf.catalog.has(name(key)))) ||
      special.some(key => pdf.catalog.has(name(key)))) {
    throw new Error(tx`This PDF has forms, bookmarks, page labels or other page references that Work cannot safely update.`);
  }

  if (removed) {
    for (const { source } of plan) {
      const annotations = pages[source - 1].node.Annots();
      if (!annotations) continue;
      for (let i = 0; i < annotations.size(); i++) {
        const annot = annotations.lookup(i, PDFDict);
        if (annot.has(name('Dest')) || annot.has(name('A')) || annot.has(name('AA'))) {
          throw new Error(tx`This PDF has links or actions that Work cannot safely update when removing pages.`);
        }
      }
    }
  }

  if (removed || reordered) {
    const parentRef = pdf.catalog.get(name('Pages'));
    const tree = pdf.catalog.Pages();
    const children = [];
    for (const { source } of plan) {
      const page = pages[source - 1];
      // A page may inherit its font resources, boxes and rotation from a
      // nested Pages node. Preserve them before reparenting it to the root.
      for (const attr of ['Resources', 'MediaBox', 'CropBox', 'Rotate']) {
        const key = name(attr);
        const value = page.node.getInheritableAttribute(key);
        if (value !== undefined) page.node.set(key, value);
      }
      page.node.setParent(parentRef);
      children.push(page.ref);
    }
    tree.set(name('Kids'), pdf.context.obj(children));
    tree.set(name('Count'), pdf.context.obj(children.length));
  }

  for (const { source, rotation } of plan) {
    if (rotate(rotation)) {
      const page = pages[source - 1];
      page.setRotation(lib.degrees(rotate(page.getRotation().angle + rotation)));
    }
  }
  const result = await pdf.save({ updateFieldAppearances: false, addDefaultPage: false, useObjectStreams: false });
  if (result.byteLength > MAX_PDF_BYTES) throw new Error(tx`The edited PDF would exceed 25 MB.`);
  return result;
}

export function mountPdfPageEditor(root, { getState, beforeApply, onApply }) {
  if (!root) throw new Error('Missing PDF pages editor container.');
  const doc = root.ownerDocument;
  const make = (tag, className, text) => {
    const el = doc.createElement(tag);
    if (className) el.className = className;
    if (text) el.textContent = text;
    return el;
  };
  const button = (text, handler, style) => {
    const el = make('button', style, text);
    el.type = 'button';
    el.addEventListener('click', handler);
    return el;
  };

  let base, plan = [], selected = -1, busy = false;
  const hasPending = () => !!base && !isUnchanged(plan, base.pages);
  function sameDocument(left, right) {
    return !!left && !!right && left.hash === right.hash && left.pages === right.pages &&
      (left.id == null ? left.bytes === right.bytes : left.id === right.id);
  }

  const help = make('p', 'muted');
  help.setAttribute('role', 'status');
  const issue = make('p', 'pdf-pages-error');
  issue.setAttribute('role', 'alert');
  issue.hidden = true;
  const pageLabel = make('label', 'pdf-pages-select');
  pageLabel.append(make('span', '', tx`Page`));
  const page = make('select');
  pageLabel.append(page);
  page.addEventListener('change', () => {
    selected = page.selectedIndex;
    render();
  });

  function stage(change) {
    if (!plan[selected] || busy) return;
    issue.hidden = true;
    change();
    render();
  }
  const turnLeft = button(tx`Rotate left`, () => stage(() => {
    plan[selected].rotation = rotate(plan[selected].rotation - 90);
  }));
  const turnRight = button(tx`Rotate right`, () => stage(() => {
    plan[selected].rotation = rotate(plan[selected].rotation + 90);
  }));
  function move(delta) {
    stage(() => {
      const target = selected + delta;
      if (target < 0 || target >= plan.length) return;
      [plan[target], plan[selected]] = [plan[selected], plan[target]];
      selected = target;
    });
  }
  const earlier = button(tx`Move earlier`, () => move(-1));
  const later = button(tx`Move later`, () => move(1));
  const remove = button(tx`Remove page`, () => stage(() => {
    if (plan.length < 2) return;
    plan.splice(selected, 1);
    selected = Math.min(selected, plan.length - 1);
  }));
  const reset = button(tx`Discard changes`, () => {
    if (busy) return;
    base = undefined;
    refresh();
  });
  const save = button(tx`Save page changes`, async () => {
    if (!hasPending() || busy) return;
    const start = base;
    const nextPage = selected + 1;
    const draft = plan.map(entry => ({ ...entry }));
    busy = true;
    issue.hidden = true;
    render();
    try {
      if (!sameDocument(start, getState())) throw new Error(tx`This PDF changed. Reopen it before editing its pages.`);
      await beforeApply?.(start);
      const bytes = await editPdfPages(start.bytes, draft);
      if (!sameDocument(start, getState())) throw new Error(tx`This PDF changed. Reopen it before editing its pages.`);
      const saved = await onApply(bytes, { page: nextPage, expectedHash: start.hash, id: start.id });
      if (saved === false) return;
      base = undefined;
    } catch (error) {
      issue.textContent = tr(error?.message ?? String(error));
      issue.hidden = false;
    } finally {
      busy = false;
      refresh({ keepError: true });
    }
  }, 'primary');

  const tools = make('div', 'pdf-pages-actions');
  tools.append(turnLeft, turnRight, earlier, later, remove);
  const decision = make('div', 'pdf-pages-actions');
  decision.append(save, reset);
  const controls = make('div', 'pdf-pages-controls');
  controls.append(pageLabel, tools, decision, help, issue);
  root.append(controls);

  function render() {
    const pending = hasPending();
    const entries = doc.createDocumentFragment();
    plan.forEach(({ source, rotation }, i) => {
      const label = pending
        ? tx`${i + 1}. Original page ${source}${rotation ? ` (+${rotation}°)` : ''}`
        : `${source}`;
      entries.append(make('option', '', label));
    });
    page.replaceChildren(entries);
    page.selectedIndex = selected;
    const unavailable = busy || !base;
    page.disabled = turnLeft.disabled = turnRight.disabled = unavailable;
    earlier.disabled = unavailable || selected <= 0;
    later.disabled = unavailable || selected >= plan.length - 1;
    remove.disabled = unavailable || plan.length <= 1;
    save.disabled = reset.disabled = unavailable || !pending;
    if (busy) {
      help.textContent = tx`Saving page changes…`;
    } else if (pending) {
      const removed = base.pages - plan.length;
      help.textContent = removed
        ? tx`Unsaved changes. ${removed} ${removed === 1 ? tx`page` : tx`pages`} will be removed. This is not redaction.`
        : tx`Unsaved changes. The viewer updates after you save.`;
    } else {
      help.textContent = base ? tx`Changes appear in the viewer after you save.` : tx`Open a PDF to edit its pages.`;
    }
  }

  function refresh({ keepError = false } = {}) {
    if (busy) return;
    const current = getState();
    if (!sameDocument(base, current)) {
      base = current ? { ...current } : undefined;
      plan = base ? originalOrder(base.pages) : [];
      selected = base ? Math.max(0, Math.min((base.page || 1) - 1, plan.length - 1)) : -1;
      if (!keepError) issue.hidden = true;
    } else if (!hasPending() && current.page !== base.page) {
      selected = Math.max(0, Math.min((current.page || 1) - 1, plan.length - 1));
      base = { ...current };
    }
    render();
  }

  refresh();
  return { refresh, hasPending };
}

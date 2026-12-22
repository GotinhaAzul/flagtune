// PDF annotations are built locally; the model can only suggest comment text.

import { tx } from '../app/i18n.js';
export const MAX_PDF_BYTES = 25 * 1024 * 1024;

export async function fileBytes(file) {
  if (file.size > MAX_PDF_BYTES) throw new Error(tx`This preview supports PDFs up to 25 MB.`);
  const data = new Uint8Array(await file.arrayBuffer());
  if (new TextDecoder().decode(data.subarray(0, 5)) !== '%PDF-') throw new Error(tx`Choose a PDF file.`);
  return data;
}

export async function digest(bytes) {
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('');
}

export function annotationRects(quads) {
  if (!quads.length || quads.length > 80 || quads.some(q => q.length !== 8 || !q.every(Number.isFinite))) {
    throw new Error(tx`Select a short passage on one page.`);
  }
  return [
    Math.min(...quads.flatMap(q => q.filter((_, i) => i % 2 === 0))),
    Math.min(...quads.flatMap(q => q.filter((_, i) => i % 2 !== 0))),
    Math.max(...quads.flatMap(q => q.filter((_, i) => i % 2 === 0))),
    Math.max(...quads.flatMap(q => q.filter((_, i) => i % 2 !== 0))),
  ];
}

export async function annotatedPdf(bytes, annotation, lib = globalThis.PDFLib) {
  const { PDFDocument, PDFDict, PDFName, PDFHexString } = lib;
  const pdf = await PDFDocument.load(bytes, { updateMetadata: false, throwOnInvalidObject: true });
  const name = str => PDFName.of(str);
  if (pdf.isEncrypted || pdf.catalog.has(name('Perms'))) {
    throw new Error(tx`Signed, certified or password-protected PDFs are read-only in Work.`);
  }
  const acroForm = pdf.catalog.lookupMaybe(name('AcroForm'), PDFDict);
  if (acroForm?.has(name('XFA'))) throw new Error(tx`XFA forms are read-only in Work.`);
  for (const [, object] of pdf.context.enumerateIndirectObjects()) {
    if (object instanceof PDFDict && (
      object.has(name('ByteRange')) ||
      object.lookupMaybe(name('Type'), PDFName)?.asString() === '/Sig' ||
      object.lookupMaybe(name('FT'), PDFName)?.asString() === '/Sig'
    )) throw new Error(tx`Signed or signature-ready PDFs are read-only in Work.`);
  }
  const page = pdf.getPages()[annotation.page - 1];
  if (!page) throw new Error(tx`The selected page no longer exists.`);
  if (typeof annotation.note !== 'string' || !annotation.note.trim() || annotation.note.length > 4000) {
    throw new Error(tx`Write a comment up to 4,000 characters.`);
  }
  const rect = annotationRects(annotation.quads);
  const ref = pdf.context.register(pdf.context.obj({
    Type: 'Annot',
    Subtype: 'Highlight',
    P: page.ref,
    Rect: rect,
    QuadPoints: annotation.quads.flat(),
    C: [1, .82, .23],
    CA: .45,
    F: 4,
    T: PDFHexString.fromText('Flagtune Work'),
    Contents: PDFHexString.fromText(annotation.note.trim()),
  }));
  page.node.addAnnot(ref);
  const changed = await pdf.save({ updateFieldAppearances: false, addDefaultPage: false, useObjectStreams: false });
  if (changed.byteLength > MAX_PDF_BYTES) throw new Error(tx`The annotated PDF would exceed 25 MB.`);
  return changed;
}

export async function replaceIfUnchanged(handle, expectedHash, bytes, readBytes = fileBytes) {
  async function check() {
    const file = await handle.getFile();
    if (await digest(await readBytes(file)) !== expectedHash) {
      throw new Error(tx`This file changed outside Work. Reopen it before saving or undoing.`);
    }
  }
  await check();
  const writer = await handle.createWritable({ mode: 'exclusive', keepExistingData: false });
  try {
    await writer.write(bytes);
    // Writing is staged until close. Check again before replacing the file;
    // this is not a lock against other applications on the operating system.
    await check();
    await writer.close();
  } catch (err) {
    try { await writer.abort(); } catch { /* The writer may already be closed. */ }
    throw err;
  }
}

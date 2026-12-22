// Reading what someone attaches, entirely on this device: photos are scaled
// down, documents become plain text. The model gets that and nothing else.

import { tx } from './i18n.js';
const MAX_BYTES = 25 * 1024 * 1024;
const PHOTO_SIDE = 1280;
const TEXT = /\.(txt|md|markdown|csv|tsv|json|jsonl|xml|html?|css|js|mjs|ts|tsx|jsx|py|rs|go|java|kt|c|h|cc|cpp|hpp|cs|rb|php|sh|sql|ya?ml|toml|ini|cfg|conf|log|tex|srt|vtt|eml|ics|vcf)$/i;
export const ACCEPT = 'image/*,.pdf,.docx,.txt,.md,.csv,.tsv,.json,.xml,.html,.log,.srt,.eml,.ics,text/*';

const isImage = file => file.type.startsWith('image/') || /\.(png|jpe?g|webp|gif|bmp|avif|heic)$/i.test(file.name);

async function photo(file) {
  let bitmap;
  // createImageBitmap applies the camera's rotation.
  try { bitmap = await createImageBitmap(file); }
  catch { throw new Error(tx`This browser cannot open ${file.name || tx`that photo`}. Try a JPG or PNG.`); }
  const scale = Math.min(1, PHOTO_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const g = canvas.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, canvas.width, canvas.height);
  g.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close?.();
  return { type: 'image', name: file.name || 'photo.jpg', url: canvas.toDataURL('image/jpeg', .85) };
}

async function pdf(file) {
  let lib;
  try { lib = await import('/work/vendor/pdf.mjs'); }
  catch { throw new Error(tx`This build of flagtune cannot read PDFs.`); }
  lib.GlobalWorkerOptions.workerSrc = '/work/vendor/pdf.worker.mjs';
  const task = lib.getDocument({ data: new Uint8Array(await file.arrayBuffer()), isEvalSupported: false,
    cMapUrl: '/work/vendor/cmaps/', cMapPacked: true, standardFontDataUrl: '/work/vendor/standard_fonts/', wasmUrl: '/work/vendor/wasm/' });
  try {
    const doc = await task.promise;
    const pages = [];
    for (let n = 1; n <= doc.numPages; n++) {
      const { items } = await (await doc.getPage(n)).getTextContent();
      const text = items.map(it => (it.str || '') + (it.hasEOL ? '\n' : '')).join('').trim();
      if (text) pages.push(`[Page ${n}]\n${text}`);
    }
    if (!pages.length) throw new Error(tx`${file.name} has no text in it; it is probably a scan. Attach a photo of the page instead.`);
    return pages.join('\n\n');
  } catch (e) {
    if (e?.name === 'PasswordException') throw new Error(tx`${file.name} is protected with a password.`);
    if (e?.name === 'InvalidPDFException') throw new Error(tx`${file.name} is not a readable PDF.`);
    throw e;
  } finally { await task.destroy().catch(() => {}); }
}

async function docx(file) {
  const { readZip } = await import('/work/zip.js');
  const parts = await readZip(new Uint8Array(await file.arrayBuffer()));
  const part = parts.get('word/document.xml');
  if (!part) throw new Error(tx`${file.name} is not a readable document.`);
  const xml = new DOMParser().parseFromString(new TextDecoder().decode(part), 'application/xml');
  const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
  return [...xml.getElementsByTagNameNS(W, 'p')].map(p => [...p.getElementsByTagNameNS(W, '*')]
    .map(n => n.localName === 't' ? n.textContent : n.localName === 'tab' && n.parentNode.localName === 'r' ? '\t' : n.localName === 'br' ? '\n' : '').join(''))
    .join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

/** File -> {type: 'image', name, url} or {type: 'file', name, text}. Throws a sentence to show. */
export async function readAttachment(file) {
  if (file.size > MAX_BYTES) throw new Error(tx`${file.name} is too big (25 MB at most).`);
  if (isImage(file)) return photo(file);
  let text;
  if (/\.pdf$/i.test(file.name) || file.type === 'application/pdf') text = await pdf(file);
  else if (/\.docx$/i.test(file.name)) text = await docx(file);
  else if (TEXT.test(file.name) || file.type.startsWith('text/') || file.type === 'application/json') text = await file.text();
  else throw new Error(tx`flagtune cannot read ${file.name} here. Photos, PDFs, Word (.docx) and text files work.`);
  if (text.includes('\u0000')) throw new Error(tx`${file.name} is not a text file.`);
  if (!text.trim()) throw new Error(tx`${file.name} is empty.`);
  return { type: 'file', name: file.name, text: text.trim() };
}

/** The files in a paste or a drop, if any. */
export const filesFrom = transfer => [...(transfer?.files || [])];

// A small, bounded ZIP reader and writer for Office files. Reading checks
// every size it is told against what it actually inflates; writing stores
// parts compressed when the WebView can, and uncompressed otherwise.

import { tx } from '../app/i18n.js';
const MAX_ENTRIES = 600;
const MAX_TOTAL = 80 * 1024 * 1024;
const bad = () => new Error(tx`This file is not a supported Office document.`);

async function inflate(data, size) {
  const out = new Uint8Array(size);
  let at = 0;
  const take = chunk => {
    if (at + chunk.length > size) throw bad();
    out.set(chunk, at);
    at += chunk.length;
  };
  let reader;
  try {
    reader = new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate-raw')).getReader();
  } catch {
    if (!globalThis.pako?.Inflate) throw new Error(tx`This WebView cannot open compressed Office files.`);
    const inflater = new globalThis.pako.Inflate({ raw: true, chunkSize: 16384 });
    inflater.onData = take;
    if (!inflater.push(data, true) || inflater.err) throw bad();
    if (at !== size) throw bad();
    return out;
  }
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      take(value);
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error.message?.includes('Office') ? error : bad();
  }
  if (at !== size) throw bad();
  return out;
}

export async function readZip(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = p => view.getUint16(p, true), u32 = p => view.getUint32(p, true);
  let end = bytes.length - 22;
  const floor = Math.max(0, bytes.length - 65557);
  while (end >= floor && u32(end) !== 0x06054b50) end--;
  if (end < floor) throw bad();
  const count = u16(end + 10);
  let offset = u32(end + 16), total = 0;
  if (!count || count > MAX_ENTRIES || u16(end + 4) || u16(end + 6) || offset >= end) throw bad();
  const names = new TextDecoder('utf-8', { fatal: true });
  const parts = new Map();
  for (let i = 0; i < count; i++) {
    if (offset + 46 > end || u32(offset) !== 0x02014b50) throw bad();
    const flags = u16(offset + 8), method = u16(offset + 10);
    const compressed = u32(offset + 20), size = u32(offset + 24), local = u32(offset + 42);
    const nameLength = u16(offset + 28);
    const name = names.decode(bytes.subarray(offset + 46, offset + 46 + nameLength));
    offset += 46 + nameLength + u16(offset + 30) + u16(offset + 32);
    if (flags & 1 || ![0, 8].includes(method) || (total += size) > MAX_TOTAL) throw bad();
    if (name.startsWith('/') || name.includes('\\') || name.split('/').includes('..') || parts.has(name)) throw bad();
    if (local + 30 > bytes.length || u32(local) !== 0x04034b50) throw bad();
    const start = local + 30 + u16(local + 26) + u16(local + 28);
    if (start + compressed > bytes.length) throw bad();
    if (name.endsWith('/')) continue;
    const raw = bytes.subarray(start, start + compressed);
    parts.set(name, method === 0 ? (raw.length === size ? raw.slice() : (() => { throw bad(); })()) : await inflate(raw, size));
  }
  return parts;
}

const CRC = new Uint32Array(256).map((_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
function crc32(data) {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) c = CRC[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function deflate(data) {
  try {
    const stream = new Blob([data]).stream().pipeThrough(new CompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  } catch { return null; }
}

// parts: Map or array of [name, Uint8Array|string]; [Content_Types].xml goes first.
export async function writeZip(parts) {
  const encoder = new TextEncoder();
  const list = [...parts].map(([name, data]) => [name, typeof data === 'string' ? encoder.encode(data) : data]);
  list.sort((a, b) => (b[0] === '[Content_Types].xml') - (a[0] === '[Content_Types].xml'));
  const chunks = [], directory = [];
  let offset = 0;
  for (const [name, data] of list) {
    const nameBytes = encoder.encode(name);
    const packed = data.length > 64 ? await deflate(data) : null;
    const method = packed && packed.length < data.length ? 8 : 0;
    const body = method ? packed : data;
    const crc = crc32(data);
    const head = new DataView(new ArrayBuffer(30));
    head.setUint32(0, 0x04034b50, true); head.setUint16(4, 20, true); head.setUint16(6, 0x0800, true);
    head.setUint16(8, method, true); head.setUint16(10, 0, true); head.setUint16(12, 0x21, true);
    head.setUint32(14, crc, true); head.setUint32(18, body.length, true); head.setUint32(22, data.length, true);
    head.setUint16(26, nameBytes.length, true); head.setUint16(28, 0, true);
    const entry = new DataView(new ArrayBuffer(46));
    entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true);
    entry.setUint16(8, 0x0800, true); entry.setUint16(10, method, true); entry.setUint16(14, 0x21, true);
    entry.setUint32(16, crc, true); entry.setUint32(20, body.length, true); entry.setUint32(24, data.length, true);
    entry.setUint16(28, nameBytes.length, true); entry.setUint32(42, offset, true);
    chunks.push(new Uint8Array(head.buffer), nameBytes, body);
    directory.push(new Uint8Array(entry.buffer), nameBytes);
    offset += 30 + nameBytes.length + body.length;
  }
  const size = directory.reduce((n, part) => n + part.length, 0);
  const tail = new DataView(new ArrayBuffer(22));
  tail.setUint32(0, 0x06054b50, true); tail.setUint16(8, list.length, true); tail.setUint16(10, list.length, true);
  tail.setUint32(12, size, true); tail.setUint32(16, offset, true);
  const out = new Uint8Array(offset + size + 22);
  let at = 0;
  for (const part of [...chunks, ...directory, new Uint8Array(tail.buffer)]) { out.set(part, at); at += part.length; }
  return out;
}
